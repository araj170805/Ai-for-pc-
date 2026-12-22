"""Local microphone capture, bounded buffering, and faster-whisper transcription.

Privacy & Safety Guarantees:
- Microphone capture requires explicit activation (``AUDIO_ENABLED=true`` or explicit
  ``allow_activation=True`` from an opt-in CLI command).
- All VAD and Whisper STT run strictly locally; zero audio is uploaded to cloud APIs.
- Raw audio segments are released after transcription and never saved to disk by default.
- Transcripts update ``SharedState.intent_version`` via ``IntentManager`` only after
  noise, hallucination, and duplicate validation; no OS actions are executed here.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import AppSettings, WhisperDevice
from app.core.events import AgentEvent, AsyncEventBus, LoopName, TranscriptEvent
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from app.perception.vad import (
    SpeechSegment,
    SpeechSegmenter,
    VadDecision,
    VoiceActivityDetector,
)

_HALLUCINATION_PHRASES = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks for watching",
        "thanks for watching.",
        "subscribe",
        "you",
        "bye",
        "bye.",
        "...",
    }
)
_PUNCTUATION_ONLY_RE = re.compile(r"^[\W_]+$")


class AudioCaptureError(RuntimeError):
    """Raised when microphone capture initialization, streaming, or cleanup fails."""


class AudioDeviceError(AudioCaptureError):
    """Raised when no input microphone or requested audio device is available."""


class AudioPermissionError(AudioCaptureError):
    """Raised when Windows denies access to the microphone input device."""


class AudioTranscriptionError(RuntimeError):
    """Raised when local faster-whisper initialization or inference fails."""


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Metadata describing an available local audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    is_default: bool = False


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Immutable mono float32 audio block captured from the microphone."""

    frame_id: int
    samples: np.ndarray
    sample_rate: int
    channels: int
    captured_at_ns: int
    captured_at_monotonic: float
    capture_latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """Output returned by local SpeechTranscriber before intent validation."""

    text: str
    language: str | None
    language_probability: float | None
    avg_logprob: float | None
    no_speech_prob: float | None
    transcription_latency_ms: float
    device: str = "cpu"
    compute_type: str = "int8"


@dataclass(frozen=True, slots=True)
class AudioObserverStats:
    """Observed runtime statistics for the local voice perception pipeline."""

    is_active: bool
    blocks_captured: int
    blocks_dropped: int
    segments_detected: int
    segments_discarded_noise: int
    transcripts_accepted: int
    transcripts_rejected: int
    transcripts_duplicate: int
    avg_capture_latency_ms: float
    avg_processing_latency_ms: float
    avg_transcription_latency_ms: float
    effective_block_rate_hz: float


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise AudioCaptureError(
            "The 'sounddevice' package is required for microphone capture. "
            'Install voice dependencies with: pip install -e ".[voice]"'
        ) from exc
    return sd


def list_input_devices(*, sounddevice_module: Any | None = None) -> list[AudioDeviceInfo]:
    """Discover available local microphone input devices via sounddevice."""
    sd = sounddevice_module if sounddevice_module is not None else _import_sounddevice()
    try:
        raw_devices = sd.query_devices()
        default_pair = getattr(sd.default, "device", (None, None))
        default_input = (
            default_pair[0] if isinstance(default_pair, (tuple, list)) and default_pair else None
        )
    except Exception as exc:
        raise AudioDeviceError(
            f"Failed to query audio input devices: {type(exc).__name__}: {exc}"
        ) from exc

    devices: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=max_in,
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                is_default=(idx == default_input),
            )
        )
    return devices


def resolve_input_device(
    device_id: int | str | None,
    *,
    sounddevice_module: Any | None = None,
) -> AudioDeviceInfo:
    """Resolve configured AUDIO_DEVICE_ID or select the system default input device."""
    devices = list_input_devices(sounddevice_module=sounddevice_module)
    if not devices:
        raise AudioDeviceError("No audio input devices (microphones) detected.")

    if device_id is None:
        for dev in devices:
            if dev.is_default:
                return dev
        return devices[0]

    if isinstance(device_id, int):
        for dev in devices:
            if dev.index == device_id:
                return dev
        raise AudioDeviceError(
            f"Configured AUDIO_DEVICE_ID={device_id} not found among input devices."
        )

    needle = device_id.strip().lower()
    for dev in devices:
        if needle in dev.name.lower():
            return dev
    raise AudioDeviceError(f"Configured AUDIO_DEVICE_ID={device_id!r} matched no input device.")


def _normalize_audio_block(indata: np.ndarray, *, expected_channels: int) -> np.ndarray:
    """Validate incoming audio block and downmix multi-channel frames to 1-D mono float32."""
    arr = np.asarray(indata, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Audio block cannot be empty.")
    if arr.ndim == 1:
        if expected_channels != 1:
            raise ValueError(
                f"Expected {expected_channels} channel(s), received 1-D mono audio block."
            )
        return arr.copy()
    if arr.ndim == 2:
        if arr.shape[1] < 1:
            raise ValueError(f"Invalid channel count in audio block shape {arr.shape}.")
        return arr.mean(axis=1, dtype=np.float32)
    raise ValueError(f"Expected 1-D or 2-D audio block, got shape {arr.shape}.")


class AudioFrameBuffer:
    """Thread-safe bounded queue bridging PortAudio callbacks to the asyncio event loop.

    Oldest blocks are evicted when full so memory stays strictly bounded.
    """

    def __init__(self, maxsize: int = 128) -> None:
        if maxsize < 1:
            raise ValueError("AudioFrameBuffer maxsize must be >= 1.")
        self._maxsize = maxsize
        self._buffer: deque[AudioFrame] = deque()
        self._lock = threading.Lock()
        self._dropped_blocks = 0
        self._total_received = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._available: asyncio.Event | None = None

    @property
    def maxsize(self) -> int:
        """Maximum buffered audio blocks before drop-oldest eviction triggers."""
        return self._maxsize

    @property
    def dropped_blocks(self) -> int:
        """Number of oldest audio blocks dropped under queue saturation."""
        with self._lock:
            return self._dropped_blocks

    @property
    def total_received(self) -> int:
        """Total number of audio blocks submitted to the buffer."""
        with self._lock:
            return self._total_received

    def qsize(self) -> int:
        """Current number of queued audio blocks."""
        with self._lock:
            return len(self._buffer)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind an asyncio event loop and readiness event for cross-thread wakeups."""
        with self._lock:
            self._loop = loop
            self._available = asyncio.Event()
            if self._buffer:
                self._available.set()

    def _notify_loop(self) -> None:
        if self._available is not None:
            self._available.set()

    def push_threadsafe(self, frame: AudioFrame) -> bool:
        """Append an AudioFrame safely from a PortAudio callback or worker thread.

        Returns True if an older block was dropped due to buffer saturation.
        """
        evicted = False
        with self._lock:
            if len(self._buffer) >= self._maxsize:
                self._buffer.popleft()
                self._dropped_blocks += 1
                evicted = True
            self._buffer.append(frame)
            self._total_received += 1
            loop = self._loop
            available = self._available

        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._notify_loop)
        elif available is not None:
            available.set()
        return evicted

    def pop_nowait(self) -> AudioFrame | None:
        """Pop the oldest queued AudioFrame, or return None if empty."""
        with self._lock:
            if not self._buffer:
                if self._available is not None:
                    self._available.clear()
                return None
            frame = self._buffer.popleft()
            if not self._buffer and self._available is not None:
                self._available.clear()
            return frame

    async def get(self, *, timeout: float | None = None) -> AudioFrame | None:
        """Wait for the next AudioFrame in arrival order, or return None on timeout."""
        item = self.pop_nowait()
        if item is not None:
            return item

        loop = asyncio.get_running_loop()
        with self._lock:
            if self._loop is None or self._available is None:
                self._loop = loop
                self._available = asyncio.Event()
            available = self._available
            if self._buffer:
                available.set()

        if timeout is None:
            await available.wait()
        else:
            try:
                await asyncio.wait_for(available.wait(), timeout=timeout)
            except TimeoutError:
                return None
        return self.pop_nowait()

    def clear(self) -> None:
        """Discard all queued audio blocks."""
        with self._lock:
            self._buffer.clear()
            if self._available is not None:
                self._available.clear()


def normalize_transcript_text(text: str) -> str:
    """Normalize whitespace and casing for duplicate comparison."""
    return " ".join(text.strip().split()).lower()


def validate_transcript_result(
    result: TranscriptResult,
    *,
    segment_speech_ratio: float = 1.0,
    max_no_speech_prob: float = 0.85,
    min_avg_logprob: float = -1.8,
) -> tuple[bool, str | None]:
    """Reject empty, noise-only, and likely Whisper silence hallucinations."""
    cleaned = " ".join(result.text.strip().split())
    if not cleaned:
        return False, "empty_transcript"

    if _PUNCTUATION_ONLY_RE.match(cleaned):
        return False, "punctuation_only_transcript"

    if result.no_speech_prob is not None and result.no_speech_prob >= max_no_speech_prob:
        return False, "high_no_speech_probability"

    if result.avg_logprob is not None and result.avg_logprob < min_avg_logprob:
        return False, "low_confidence_logprob"

    normalized = cleaned.lower()
    if normalized in _HALLUCINATION_PHRASES and (
        segment_speech_ratio < 0.35
        or (result.no_speech_prob is not None and result.no_speech_prob >= 0.5)
    ):
        return False, "likely_silence_hallucination"

    return True, None


def _detect_cuda_available() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False


def _default_whisper_model_factory(
    model_size: str,
    device: str,
    compute_type: str,
    local_files_only: bool,
) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise AudioTranscriptionError(
            "The 'faster-whisper' package is required for local transcription. "
            'Install voice dependencies with: pip install -e ".[voice]"'
        ) from exc
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        local_files_only=local_files_only,
    )


class SpeechTranscriber:
    """Lazy-loaded local faster-whisper wrapper with non-blocking worker execution."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        model_factory: Callable[[str, str, str, bool], Any] | None = None,
        cuda_detector: Callable[[], bool] | None = None,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory or _default_whisper_model_factory
        self._cuda_detector = cuda_detector or _detect_cuda_available

        self._executor: ThreadPoolExecutor | None = None
        self._model: Any | None = None
        self._active_device: str = "cpu"
        self._active_compute_type: str = "int8"

    @property
    def is_loaded(self) -> bool:
        """Return True once the Whisper model has been lazily loaded."""
        return self._model is not None

    @property
    def active_runtime(self) -> tuple[str, str]:
        """Return resolved ``(device, compute_type)`` used by the loaded model."""
        return self._active_device, self._active_compute_type

    def resolve_runtime(self, *, cuda_available: bool) -> tuple[str, str]:
        """Resolve effective ``(device, compute_type)`` with safe CPU int8 fallback."""
        requested_device = self.settings.whisper_device
        requested_compute = self.settings.whisper_compute_type.value

        if requested_device == WhisperDevice.CPU or (
            requested_device == WhisperDevice.AUTO and not cuda_available
        ):
            compute = "int8" if requested_compute == "auto" else requested_compute
            return "cpu", compute

        compute = "float16" if requested_compute == "auto" else requested_compute
        return "cuda", compute

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="skypilot-whisper",
            )
        return self._executor

    def _ensure_model_on_worker(self) -> Any:
        if self._model is not None:
            return self._model

        cuda_ok = self._cuda_detector()
        device, compute_type = self.resolve_runtime(cuda_available=cuda_ok)
        try:
            self._model = self._model_factory(
                self.settings.whisper_model,
                device,
                compute_type,
                self.settings.whisper_local_files_only,
            )
            self._active_device = device
            self._active_compute_type = compute_type
            return self._model
        except Exception as exc:
            if self.settings.whisper_device == WhisperDevice.AUTO and device == "cuda":
                # Graceful fallback to CPU int8 if CUDA libs (cuBLAS/cuDNN) are missing.
                try:
                    self._model = self._model_factory(
                        self.settings.whisper_model,
                        "cpu",
                        "int8",
                        self.settings.whisper_local_files_only,
                    )
                    self._active_device = "cpu"
                    self._active_compute_type = "int8"
                    return self._model
                except Exception as fallback_exc:
                    raise AudioTranscriptionError(
                        "Failed to initialize Whisper model on CUDA and CPU fallback: "
                        f"{type(fallback_exc).__name__}: {fallback_exc}"
                    ) from fallback_exc
            raise AudioTranscriptionError(
                f"Failed to initialize Whisper model '{self.settings.whisper_model}' "
                f"({device}/{compute_type}): {type(exc).__name__}: {exc}"
            ) from exc

    def _transcribe_on_worker(self, segment: SpeechSegment) -> TranscriptResult:
        if segment.audio.ndim != 1 or segment.audio.size == 0:
            raise AudioTranscriptionError("Cannot transcribe empty or non-1D audio segment.")

        model = self._ensure_model_on_worker()
        start_ns = time.perf_counter_ns()
        try:
            segments_iter, info = model.transcribe(
                segment.audio,
                language=self.settings.whisper_language,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            collected = list(segments_iter)
        except Exception as exc:
            raise AudioTranscriptionError(
                f"Whisper transcription failed: {type(exc).__name__}: {exc}"
            ) from exc
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        text_parts = [str(getattr(item, "text", "")).strip() for item in collected]
        full_text = " ".join(part for part in text_parts if part).strip()

        logprobs = [
            float(item.avg_logprob)
            for item in collected
            if getattr(item, "avg_logprob", None) is not None
        ]
        no_speech_probs = [
            float(item.no_speech_prob)
            for item in collected
            if getattr(item, "no_speech_prob", None) is not None
        ]

        avg_logprob = (sum(logprobs) / len(logprobs)) if logprobs else None
        max_no_speech = max(no_speech_probs) if no_speech_probs else None

        return TranscriptResult(
            text=full_text,
            language=getattr(info, "language", self.settings.whisper_language),
            language_probability=getattr(info, "language_probability", None),
            avg_logprob=avg_logprob,
            no_speech_prob=max_no_speech,
            transcription_latency_ms=elapsed_ms,
            device=self._active_device,
            compute_type=self._active_compute_type,
        )

    async def initialize(self) -> tuple[str, str]:
        """Explicitly warm up and verify the local Whisper model on the worker thread."""
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        await loop.run_in_executor(executor, self._ensure_model_on_worker)
        return self._active_device, self._active_compute_type

    async def transcribe_segment(self, segment: SpeechSegment) -> TranscriptResult:
        """Transcribe a SpeechSegment asynchronously without blocking the event loop."""
        if segment.audio.ndim != 1 or segment.audio.size == 0:
            raise AudioTranscriptionError("Cannot transcribe empty or non-1D audio segment.")
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        return await loop.run_in_executor(executor, lambda: self._transcribe_on_worker(segment))

    async def close(self) -> None:
        """Release the Whisper model reference and shut down the worker thread."""
        self._model = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None


def _default_input_stream_factory(
    *,
    device: int,
    samplerate: int,
    channels: int,
    blocksize: int,
    callback: Callable[[np.ndarray, int, Any, Any], None],
) -> Any:
    sd = _import_sounddevice()
    return sd.InputStream(
        device=device,
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        blocksize=blocksize,
        callback=callback,
    )


class AudioObserver:
    """Explicitly activated local voice perception pipeline (LISTEN loop engine)."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        intent_manager: IntentManager | None = None,
        event_bus: AsyncEventBus | None = None,
        metrics: MetricsCollector | None = None,
        audio_buffer: AudioFrameBuffer | None = None,
        vad: VoiceActivityDetector | None = None,
        transcriber: SpeechTranscriber | None = None,
        stream_factory: Callable[..., Any] | None = None,
        sounddevice_module: Any | None = None,
        allow_activation: bool = False,
    ) -> None:
        self.settings = settings
        self.intent_manager = intent_manager
        self.event_bus = event_bus
        self.metrics = metrics
        self.audio_buffer = (
            audio_buffer
            if audio_buffer is not None
            else AudioFrameBuffer(maxsize=settings.audio_queue_size)
        )
        self.vad = vad if vad is not None else VoiceActivityDetector(settings=settings)
        self.segmenter = SpeechSegmenter(settings=settings, vad=self.vad)
        self.transcriber = (
            transcriber if transcriber is not None else SpeechTranscriber(settings=settings)
        )
        self._stream_factory = stream_factory or _default_input_stream_factory
        self._sounddevice_module = sounddevice_module
        self._allow_activation = allow_activation

        self._stream: Any | None = None
        self._active_device: AudioDeviceInfo | None = None
        self._is_active = False

        self._block_counter = 0
        self._last_callback_ns: int | None = None
        self._last_accepted_normalized: str | None = None
        self._last_accepted_ns: int = 0
        self._duplicate_window_ns = 3_000_000_000

        self._run_started_ns: int | None = None
        self._blocks_captured = 0
        self._segments_detected = 0
        self._transcripts_accepted = 0
        self._transcripts_rejected = 0
        self._transcripts_duplicate = 0
        self._capture_latency_total_ms = 0.0
        self._processing_latency_total_ms = 0.0
        self._transcription_latency_total_ms = 0.0

    @property
    def is_active(self) -> bool:
        """Return True while the microphone stream is explicitly activated and running."""
        return self._is_active

    @property
    def microphone_status(self) -> str:
        """Return clear human-readable microphone state ('active' or 'disabled')."""
        return "active" if self._is_active else "disabled"

    @property
    def active_device(self) -> AudioDeviceInfo | None:
        """Return metadata for the currently selected input microphone."""
        return self._active_device

    async def __aenter__(self) -> AudioObserver:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    def _require_explicit_activation(self) -> None:
        if not self.settings.audio_enabled and not self._allow_activation:
            raise AudioCaptureError(
                "Microphone capture is disabled by default (AUDIO_ENABLED=false). "
                "Enable AUDIO_ENABLED=true or pass explicit activation opt-in."
            )

    def _on_audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """PortAudio non-blocking callback; performs only bounded copy + push."""
        del frames, time_info
        now_ns = time.perf_counter_ns()
        expected_ms = float(self.settings.audio_block_duration_ms)
        if self._last_callback_ns is None:
            capture_latency_ms = 0.0
        else:
            delta_ms = (now_ns - self._last_callback_ns) / 1_000_000.0
            capture_latency_ms = max(0.0, delta_ms - expected_ms)
        self._last_callback_ns = now_ns

        if status and self.metrics is not None:
            self.metrics.increment("audio_stream_status_warnings")

        try:
            mono = _normalize_audio_block(indata, expected_channels=self.settings.audio_channels)
        except ValueError:
            if self.metrics is not None:
                self.metrics.increment("audio_blocks_invalid")
            return

        self._block_counter += 1
        self._blocks_captured += 1
        self._capture_latency_total_ms += capture_latency_ms
        frame = AudioFrame(
            frame_id=self._block_counter,
            samples=mono,
            sample_rate=self.settings.audio_sample_rate,
            channels=1,
            captured_at_ns=now_ns,
            captured_at_monotonic=now_ns / 1_000_000_000.0,
            capture_latency_ms=capture_latency_ms,
        )
        dropped = self.audio_buffer.push_threadsafe(frame)
        if self.metrics is not None:
            self.metrics.increment("audio_blocks_captured")
            if dropped:
                self.metrics.increment("audio_blocks_dropped")

    async def initialize(self) -> AudioDeviceInfo:
        """Open and start the non-blocking microphone stream after explicit opt-in."""
        self._require_explicit_activation()
        if self._is_active and self._active_device is not None:
            return self._active_device

        loop = asyncio.get_running_loop()
        self.audio_buffer.bind_loop(loop)

        if (
            self._stream_factory is _default_input_stream_factory
            or self._sounddevice_module is not None
        ):
            device_info = resolve_input_device(
                self.settings.audio_device_id,
                sounddevice_module=self._sounddevice_module,
            )
        else:
            device_info = AudioDeviceInfo(
                index=0,
                name="Injected Test Microphone",
                max_input_channels=self.settings.audio_channels,
                default_samplerate=float(self.settings.audio_sample_rate),
                is_default=True,
            )

        blocksize = max(
            1,
            round(
                self.settings.audio_sample_rate * (self.settings.audio_block_duration_ms / 1000.0)
            ),
        )
        try:
            stream = self._stream_factory(
                device=device_info.index,
                samplerate=self.settings.audio_sample_rate,
                channels=self.settings.audio_channels,
                blocksize=blocksize,
                callback=self._on_audio_callback,
            )
            stream.start()
        except Exception as exc:
            msg = str(exc)
            lower = msg.lower()
            if any(
                token in lower for token in ("permission", "access denied", "denied", "privacy")
            ):
                raise AudioPermissionError(
                    f"Microphone permission denied on device '{device_info.name}': {msg}"
                ) from exc
            raise AudioCaptureError(
                f"Failed to start microphone stream on '{device_info.name}': "
                f"{type(exc).__name__}: {msg}"
            ) from exc

        self._stream = stream
        self._active_device = device_info
        self._is_active = True
        return device_info

    async def close(self) -> None:
        """Stop microphone stream, clear buffers, and release transcriber resources."""
        stream = self._stream
        self._stream = None
        self._is_active = False
        self._active_device = None
        self._last_callback_ns = None

        if stream is not None:
            try:
                with contextlib.suppress(Exception):
                    stream.stop()
            finally:
                with contextlib.suppress(Exception):
                    stream.close()

        self.audio_buffer.clear()
        self.segmenter.reset()
        await asyncio.shield(self.transcriber.close())

    def _is_duplicate_transcript(self, normalized_text: str, now_ns: int) -> bool:
        if (
            self._last_accepted_normalized is not None
            and normalized_text == self._last_accepted_normalized
            and (now_ns - self._last_accepted_ns) < self._duplicate_window_ns
        ):
            return True

        if self.intent_manager is not None and self.intent_manager._state.active_intent is not None:
            current = normalize_transcript_text(
                self.intent_manager._state.active_intent.instruction
            )
            if normalized_text == current:
                return True
        return False

    async def _handle_segment(
        self,
        segment: SpeechSegment,
        *,
        on_transcript: Callable[[TranscriptEvent], Awaitable[None] | None] | None = None,
    ) -> TranscriptEvent | None:
        self._segments_detected += 1
        if self.metrics is not None:
            self.metrics.increment("speech_segments_detected")

        result = await self.transcriber.transcribe_segment(segment)
        self._transcription_latency_total_ms += result.transcription_latency_ms
        if self.metrics is not None:
            self.metrics.record_latency_ms(
                "audio_transcription",
                result.transcription_latency_ms,
            )

        valid, _reason = validate_transcript_result(
            result,
            segment_speech_ratio=segment.speech_ratio,
        )
        if not valid:
            self._transcripts_rejected += 1
            if self.metrics is not None:
                self.metrics.increment("transcripts_rejected")
            return None

        cleaned = " ".join(result.text.strip().split())
        normalized = normalize_transcript_text(cleaned)
        now_ns = time.perf_counter_ns()
        if self._is_duplicate_transcript(normalized, now_ns):
            self._transcripts_duplicate += 1
            if self.metrics is not None:
                self.metrics.increment("transcripts_duplicate")
            return None

        intent_version = 1
        if self.intent_manager is not None:
            active_intent = await self.intent_manager.submit_instruction(
                cleaned,
                source="voice",
            )
            intent_version = active_intent.version

        self._last_accepted_normalized = normalized
        self._last_accepted_ns = now_ns
        self._transcripts_accepted += 1
        if self.metrics is not None:
            self.metrics.increment("transcripts_accepted")

        event = TranscriptEvent(
            text=cleaned,
            intent_version=intent_version,
            captured_at_monotonic=now_ns / 1_000_000_000.0,
            captured_at_ns=now_ns,
            confidence=result.language_probability,
            is_final=True,
            language=result.language,
            source="voice",
            segment_duration_ms=segment.duration_ms,
            transcription_latency_ms=result.transcription_latency_ms,
        )

        if self.event_bus is not None:
            self.event_bus.publish(
                AgentEvent(
                    loop=LoopName.LISTEN,
                    event_type="instruction_received",
                    payload=event,
                )
            )

        if on_transcript is not None:
            cb_res = on_transcript(event)
            if asyncio.iscoroutine(cb_res):
                await cb_res

        return event

    async def process_frame(
        self,
        frame: AudioFrame,
        *,
        on_transcript: Callable[[TranscriptEvent], Awaitable[None] | None] | None = None,
    ) -> TranscriptEvent | None:
        """Process a single AudioFrame through VAD, segmentation, and local STT if complete."""
        proc_start_ns = time.perf_counter_ns()
        segment = self.segmenter.process_block(
            frame.samples,
            sample_rate=frame.sample_rate,
            timestamp_ns=frame.captured_at_ns,
        )
        proc_ms = (time.perf_counter_ns() - proc_start_ns) / 1_000_000.0
        self._processing_latency_total_ms += proc_ms
        if self.metrics is not None:
            self.metrics.record_latency_ms("audio_vad_segment", proc_ms)

        if segment is None:
            return None
        return await self._handle_segment(segment, on_transcript=on_transcript)

    def _reset_run_metrics(self) -> None:
        self._blocks_captured = 0
        self._segments_detected = 0
        self._transcripts_accepted = 0
        self._transcripts_rejected = 0
        self._transcripts_duplicate = 0
        self._capture_latency_total_ms = 0.0
        self._processing_latency_total_ms = 0.0
        self._transcription_latency_total_ms = 0.0

    async def run(
        self,
        *,
        duration_seconds: float | None = None,
        stop_event: asyncio.Event | None = None,
        on_transcript: Callable[[TranscriptEvent], Awaitable[None] | None] | None = None,
        on_vad: Callable[[VadDecision], None] | None = None,
    ) -> AudioObserverStats:
        """Capture and transcribe spoken instructions until stopped, expired, or cancelled."""
        internal_stop = stop_event if stop_event is not None else asyncio.Event()
        self._reset_run_metrics()
        await self.initialize()

        self._run_started_ns = time.perf_counter_ns()
        end_deadline_ns = (
            self._run_started_ns + int(duration_seconds * 1_000_000_000)
            if duration_seconds is not None
            else None
        )

        try:
            while not internal_stop.is_set():
                if end_deadline_ns is not None and time.perf_counter_ns() >= end_deadline_ns:
                    break

                wait_timeout = 0.05
                if end_deadline_ns is not None:
                    rem_s = max(0.0, (end_deadline_ns - time.perf_counter_ns()) / 1_000_000_000.0)
                    wait_timeout = min(wait_timeout, rem_s)

                frame = await self.audio_buffer.get(timeout=wait_timeout)
                if frame is None:
                    continue

                await self.process_frame(frame, on_transcript=on_transcript)
                if on_vad is not None and self.segmenter.last_decision is not None:
                    on_vad(self.segmenter.last_decision)

            pending_segment = self.segmenter.flush()
            if pending_segment is not None:
                await self._handle_segment(pending_segment, on_transcript=on_transcript)
        finally:
            await self.close()

        return self.get_stats()

    def get_stats(self) -> AudioObserverStats:
        """Return actual observed audio capture, VAD, and STT performance metrics."""
        now_ns = time.perf_counter_ns()
        elapsed_s = (
            max(1e-9, (now_ns - self._run_started_ns) / 1_000_000_000.0)
            if self._run_started_ns is not None
            else 0.0
        )
        blocks = self._blocks_captured
        segments = self._segments_detected
        return AudioObserverStats(
            is_active=self._is_active,
            blocks_captured=blocks,
            blocks_dropped=self.audio_buffer.dropped_blocks,
            segments_detected=segments,
            segments_discarded_noise=self.segmenter.discarded_noise_segments,
            transcripts_accepted=self._transcripts_accepted,
            transcripts_rejected=self._transcripts_rejected,
            transcripts_duplicate=self._transcripts_duplicate,
            avg_capture_latency_ms=(self._capture_latency_total_ms / blocks) if blocks > 0 else 0.0,
            avg_processing_latency_ms=(
                (self._processing_latency_total_ms / blocks) if blocks > 0 else 0.0
            ),
            avg_transcription_latency_ms=(
                (self._transcription_latency_total_ms / segments) if segments > 0 else 0.0
            ),
            effective_block_rate_hz=(blocks / elapsed_s) if elapsed_s > 0.0 else 0.0,
        )


class VoiceListener:
    """Backward-compatible facade over AudioObserver and SpeechTranscriber."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        metrics: MetricsCollector | None = None,
        intent_manager: IntentManager | None = None,
        event_bus: AsyncEventBus | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self.observer = AudioObserver(
            settings=settings,
            intent_manager=intent_manager,
            event_bus=event_bus,
            metrics=metrics,
        )

    def resolve_whisper_runtime(self, *, cuda_available: bool) -> tuple[str, str]:
        """Resolve effective ``(device, compute_type)`` with safe CPU fallback."""
        return self.observer.transcriber.resolve_runtime(cuda_available=cuda_available)

    async def listen_once(self) -> TranscriptEvent:
        """Capture and transcribe one spoken utterance when AUDIO_ENABLED=true."""
        captured: list[TranscriptEvent] = []
        stop_event = asyncio.Event()

        def _capture(event: TranscriptEvent) -> None:
            captured.append(event)
            stop_event.set()

        await self.observer.run(stop_event=stop_event, on_transcript=_capture)
        if not captured:
            raise AudioCaptureError("No valid spoken instruction was captured.")
        return captured[0]

    @staticmethod
    def build_transcript_event(
        *,
        text: str,
        intent_version: int,
        confidence: float | None = None,
    ) -> TranscriptEvent:
        """Create a normalized TranscriptEvent stamped with monotonic time."""
        now_ns = time.perf_counter_ns()
        return TranscriptEvent(
            text=text.strip(),
            intent_version=intent_version,
            captured_at_monotonic=now_ns / 1_000_000_000.0,
            captured_at_ns=now_ns,
            confidence=confidence,
            is_final=True,
        )
