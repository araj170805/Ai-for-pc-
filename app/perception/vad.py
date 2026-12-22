"""Local Voice Activity Detection (VAD) and bounded speech segmentation.

Supports:
- Silero VAD ONNX (bundled with ``faster-whisper`` via ``onnxruntime``, zero PyTorch)
- WebRTC VAD (``webrtcvad-wheels`` C extension fallback)
- Injectable probability callable for deterministic hardware-free unit tests

Raw amplitude thresholding alone is intentionally never used as the production VAD.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import AppSettings, VadBackend


class VadError(RuntimeError):
    """Raised when local VAD initialization or frame evaluation fails."""


@dataclass(frozen=True, slots=True)
class VadDecision:
    """Result of classifying a single audio block for voice activity."""

    is_speech: bool
    probability: float
    backend: str


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """Bounded speech utterance ready for local speech-to-text transcription."""

    segment_id: int
    audio: np.ndarray
    sample_rate: int
    started_at_ns: int
    ended_at_ns: int
    duration_ms: float
    speech_duration_ms: float
    speech_ratio: float


def _float32_to_pcm16(audio: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def _resample_linear_mono(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    target_len = max(1, round(audio.shape[0] * (dst_rate / float(src_rate))))
    src_x = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


class _SileroOnnxRunner:
    """Stateful streaming wrapper around faster-whisper's bundled Silero VAD ONNX model."""

    _WINDOW_SAMPLES = 512
    _CONTEXT_SAMPLES = 64
    _TARGET_RATE = 16000

    def __init__(self) -> None:
        try:
            from faster_whisper.vad import get_vad_model
        except ImportError as exc:
            raise VadError(
                "Silero ONNX VAD requires 'faster-whisper' and 'onnxruntime'. "
                'Install voice dependencies with: pip install -e ".[voice]"'
            ) from exc

        self._model = get_vad_model()
        self._session = self._model.session
        self.reset()

    def reset(self) -> None:
        """Reset LSTM hidden state and context window."""
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._CONTEXT_SAMPLES), dtype=np.float32)
        self._pending = np.zeros((0,), dtype=np.float32)
        self._last_prob = 0.0

    def probability(self, audio: np.ndarray, sample_rate: int) -> float:
        """Run streaming ONNX inference and return max speech probability across windows."""
        mono_16k = _resample_linear_mono(audio, sample_rate, self._TARGET_RATE)
        if mono_16k.size == 0:
            return 0.0

        combined = np.concatenate((self._pending, mono_16k))
        probs: list[float] = []
        offset = 0
        while offset + self._WINDOW_SAMPLES <= combined.shape[0]:
            chunk = combined[offset : offset + self._WINDOW_SAMPLES].reshape(1, -1)
            window_with_ctx = np.concatenate((self._context, chunk), axis=1)
            output, self._h, self._c = self._session.run(
                None,
                {"input": window_with_ctx, "h": self._h, "c": self._c},
            )
            self._context = chunk[:, -self._CONTEXT_SAMPLES :]
            probs.append(float(np.asarray(output).reshape(-1)[0]))
            offset += self._WINDOW_SAMPLES

        self._pending = combined[offset:]
        if probs:
            self._last_prob = max(probs)
        return self._last_prob


class _WebRtcVadRunner:
    """Frame-level wrapper around ``webrtcvad`` supporting 8/16/32/48 kHz PCM16."""

    _SUPPORTED_RATES = (8000, 16000, 32000, 48000)

    def __init__(self, aggressiveness: int = 2) -> None:
        try:
            import webrtcvad
        except ImportError as exc:
            raise VadError(
                "WebRTC VAD requires 'webrtcvad-wheels'. "
                'Install voice dependencies with: pip install -e ".[voice]"'
            ) from exc
        self._vad = webrtcvad.Vad(aggressiveness)
        self._pending_pcm = np.zeros((0,), dtype=np.int16)

    def reset(self) -> None:
        """Clear any buffered remainder samples."""
        self._pending_pcm = np.zeros((0,), dtype=np.int16)

    def probability(self, audio: np.ndarray, sample_rate: int) -> float:
        """Evaluate 20ms PCM16 frames and return fraction classified as speech."""
        target_rate = sample_rate if sample_rate in self._SUPPORTED_RATES else 16000
        mono = _resample_linear_mono(audio, sample_rate, target_rate)
        pcm = _float32_to_pcm16(mono)
        combined = np.concatenate((self._pending_pcm, pcm))

        frame_len = int(target_rate * 20 / 1000)  # 20ms frame
        if combined.shape[0] < frame_len:
            self._pending_pcm = combined
            return 0.0

        speech_frames = 0
        total_frames = 0
        offset = 0
        while offset + frame_len <= combined.shape[0]:
            frame_bytes = combined[offset : offset + frame_len].tobytes()
            if self._vad.is_speech(frame_bytes, target_rate):
                speech_frames += 1
            total_frames += 1
            offset += frame_len

        self._pending_pcm = combined[offset:]
        return (speech_frames / float(total_frames)) if total_frames > 0 else 0.0


class VoiceActivityDetector:
    """Local VAD classifier with Silero ONNX primary and WebRTC fallback."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        prob_fn: Callable[[np.ndarray, int], float] | None = None,
    ) -> None:
        self.settings = settings
        self._prob_fn = prob_fn
        self._runner: Any | None = None
        self._backend_name: str = "custom" if prob_fn is not None else "uninitialized"

    @property
    def backend_name(self) -> str:
        """Return active VAD backend identifier."""
        return self._backend_name

    def _ensure_runner(self) -> None:
        if self._prob_fn is not None or self._runner is not None:
            return

        requested = self.settings.vad_backend
        if requested == VadBackend.SILERO:
            self._runner = _SileroOnnxRunner()
            self._backend_name = "silero"
            return

        if requested == VadBackend.WEBRTC:
            self._runner = _WebRtcVadRunner()
            self._backend_name = "webrtc"
            return

        # AUTO: prefer Silero ONNX, fall back cleanly to WebRTC VAD if unavailable.
        try:
            self._runner = _SileroOnnxRunner()
            self._backend_name = "silero"
        except VadError:
            self._runner = _WebRtcVadRunner()
            self._backend_name = "webrtc"

    def reset(self) -> None:
        """Reset internal VAD streaming state."""
        if self._runner is not None:
            self._runner.reset()

    def detect(self, audio: np.ndarray, *, sample_rate: int) -> VadDecision:
        """Evaluate a mono float32 audio block and classify speech vs non-speech."""
        if audio.ndim != 1:
            raise ValueError(f"Expected 1-D mono audio block, got shape {audio.shape}.")
        if audio.size == 0:
            return VadDecision(is_speech=False, probability=0.0, backend=self._backend_name)

        if not self.settings.vad_enabled:
            return VadDecision(is_speech=True, probability=1.0, backend="disabled")

        if self._prob_fn is not None:
            prob = float(np.clip(self._prob_fn(audio, sample_rate), 0.0, 1.0))
            return VadDecision(
                is_speech=prob >= self.settings.vad_threshold,
                probability=prob,
                backend="custom",
            )

        self._ensure_runner()
        assert self._runner is not None
        prob = float(np.clip(self._runner.probability(audio, sample_rate), 0.0, 1.0))
        return VadDecision(
            is_speech=prob >= self.settings.vad_threshold,
            probability=prob,
            backend=self._backend_name,
        )


class SpeechSegmenter:
    """Stateful VAD state machine producing bounded, pre/post-rolled SpeechSegments."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        vad: VoiceActivityDetector,
    ) -> None:
        self.settings = settings
        self.vad = vad
        self._segment_counter = 0
        self._discarded_noise_segments = 0

        block_ms = max(1, settings.audio_block_duration_ms)
        pre_roll_blocks = max(0, round(settings.vad_pre_roll_ms / float(block_ms)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, pre_roll_blocks))
        self._pre_roll_enabled = pre_roll_blocks > 0

        self._in_speech = False
        self._active_chunks: list[np.ndarray] = []
        self._speech_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._trailing_silence_blocks = 0
        self._total_ms = 0.0
        self._started_at_ns = 0
        self._last_timestamp_ns = 0
        self._last_decision: VadDecision | None = None

    @property
    def last_decision(self) -> VadDecision | None:
        """Return the most recent VadDecision produced during process_block."""
        return self._last_decision

    @property
    def in_speech(self) -> bool:
        """Return True while currently accumulating an active speech utterance."""
        return self._in_speech

    @property
    def discarded_noise_segments(self) -> int:
        """Count candidate segments rejected as shorter than min_speech_duration_ms."""
        return self._discarded_noise_segments

    def reset(self) -> None:
        """Reset active segment state and pre-roll buffer."""
        self._pre_roll.clear()
        self._clear_active()
        self.vad.reset()

    def _clear_active(self) -> None:
        self._in_speech = False
        self._active_chunks.clear()
        self._speech_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._trailing_silence_blocks = 0
        self._total_ms = 0.0
        self._started_at_ns = 0

    def _finalize_segment(
        self, *, ended_at_ns: int, trim_trailing_silence: bool
    ) -> SpeechSegment | None:
        if not self._active_chunks:
            self._clear_active()
            return None

        if self._speech_ms < self.settings.vad_min_speech_duration_ms:
            self._discarded_noise_segments += 1
            self._clear_active()
            return None

        chunks = list(self._active_chunks)
        if trim_trailing_silence and self._trailing_silence_blocks > 0:
            block_ms = self._total_ms / float(len(chunks)) if chunks else 32.0
            keep_post_blocks = max(0, round(self.settings.vad_post_roll_ms / max(1.0, block_ms)))
            drop_blocks = max(0, self._trailing_silence_blocks - keep_post_blocks)
            if drop_blocks > 0 and drop_blocks < len(chunks):
                chunks = chunks[:-drop_blocks]

        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        duration_ms = (audio.shape[0] / float(self.settings.audio_sample_rate)) * 1000.0
        speech_ratio = min(1.0, self._speech_ms / max(1e-6, duration_ms))
        self._segment_counter += 1
        segment = SpeechSegment(
            segment_id=self._segment_counter,
            audio=audio,
            sample_rate=self.settings.audio_sample_rate,
            started_at_ns=self._started_at_ns,
            ended_at_ns=ended_at_ns,
            duration_ms=duration_ms,
            speech_duration_ms=self._speech_ms,
            speech_ratio=speech_ratio,
        )
        self._clear_active()
        return segment

    def process_block(
        self,
        samples: np.ndarray,
        *,
        sample_rate: int,
        timestamp_ns: int,
    ) -> SpeechSegment | None:
        """Feed one audio block through VAD and return a completed SpeechSegment if ready."""
        if sample_rate != self.settings.audio_sample_rate:
            raise ValueError(
                f"Audio sample_rate {sample_rate} does not match configured "
                f"AUDIO_SAMPLE_RATE={self.settings.audio_sample_rate}."
            )
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError(f"Expected non-empty 1-D mono samples, got shape {samples.shape}.")

        block_ms = (samples.shape[0] / float(sample_rate)) * 1000.0
        decision = self.vad.detect(samples, sample_rate=sample_rate)
        self._last_decision = decision
        self._last_timestamp_ns = timestamp_ns

        if not self._in_speech:
            if decision.is_speech:
                self._in_speech = True
                if self._pre_roll_enabled and self._pre_roll:
                    pre_roll_list = list(self._pre_roll)
                    self._active_chunks.extend(pre_roll_list)
                    pre_roll_ms = sum(
                        (c.shape[0] / float(sample_rate)) * 1000.0 for c in pre_roll_list
                    )
                    self._total_ms = pre_roll_ms
                    self._started_at_ns = max(0, timestamp_ns - int(pre_roll_ms * 1_000_000))
                else:
                    self._started_at_ns = timestamp_ns
                self._pre_roll.clear()
                self._active_chunks.append(samples)
                self._speech_ms += block_ms
                self._total_ms += block_ms
            else:
                if self._pre_roll_enabled:
                    self._pre_roll.append(samples)
                return None

            if self._total_ms >= self.settings.vad_max_segment_duration_ms:
                return self._finalize_segment(ended_at_ns=timestamp_ns, trim_trailing_silence=False)
            return None

        # Currently inside an active speech segment
        self._active_chunks.append(samples)
        self._total_ms += block_ms

        if decision.is_speech:
            self._speech_ms += block_ms
            self._trailing_silence_ms = 0.0
            self._trailing_silence_blocks = 0
        else:
            self._trailing_silence_ms += block_ms
            self._trailing_silence_blocks += 1

        if self._total_ms >= self.settings.vad_max_segment_duration_ms:
            return self._finalize_segment(ended_at_ns=timestamp_ns, trim_trailing_silence=False)

        if self._trailing_silence_ms >= self.settings.vad_silence_duration_ms:
            return self._finalize_segment(ended_at_ns=timestamp_ns, trim_trailing_silence=True)

        return None

    def flush(self) -> SpeechSegment | None:
        """Finalize any pending speech segment at end-of-stream."""
        if not self._in_speech:
            return None
        return self._finalize_segment(
            ended_at_ns=self._last_timestamp_ns,
            trim_trailing_silence=True,
        )
