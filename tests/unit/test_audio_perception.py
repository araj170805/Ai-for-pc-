"""Unit tests for audio buffering, device discovery, Whisper STT, and safety guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.core.config import AppSettings, WhisperComputeType, WhisperDevice
from app.core.state import SessionBudgetLimiter, SharedState
from app.intelligence.intent import IntentManager
from app.perception.audio import (
    AudioCaptureError,
    AudioDeviceError,
    AudioFrame,
    AudioFrameBuffer,
    AudioObserver,
    AudioPermissionError,
    AudioTranscriptionError,
    SpeechTranscriber,
    TranscriptResult,
    list_input_devices,
    resolve_input_device,
    validate_transcript_result,
)
from app.perception.vad import SpeechSegment


class _FakeSoundDevice:
    def __init__(self, devices: list[dict[str, Any]], default_in: int = 0) -> None:
        self._devices = devices
        self.default = type("_Default", (), {"device": (default_in, 0)})()

    def query_devices(self) -> list[dict[str, Any]]:
        return self._devices


class _FakeStream:
    def __init__(self, *, start_error: Exception | None = None) -> None:
        self._start_error = start_error
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


@dataclass
class _FakeWhisperSeg:
    text: str
    avg_logprob: float = -0.2
    no_speech_prob: float = 0.05


@dataclass
class _FakeWhisperInfo:
    language: str = "en"
    language_probability: float = 0.96


class _FakeWhisperModel:
    def __init__(self, text: str = "open notepad") -> None:
        self._text = text
        self.calls = 0

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[list[_FakeWhisperSeg], Any]:
        del audio, kwargs
        self.calls += 1
        return [_FakeWhisperSeg(text=self._text)], _FakeWhisperInfo()


@pytest.mark.unit
def test_audio_frame_buffer_saturation_drops_oldest_and_preserves_order() -> None:
    """Verify bounded AudioFrameBuffer drops oldest blocks when saturated."""
    buf = AudioFrameBuffer(maxsize=3)
    for idx in range(1, 6):
        frame = AudioFrame(
            frame_id=idx,
            samples=np.full((512,), float(idx), dtype=np.float32),
            sample_rate=16000,
            channels=1,
            captured_at_ns=idx * 1_000_000,
            captured_at_monotonic=idx / 1000.0,
        )
        buf.push_threadsafe(frame)

    assert buf.total_received == 5
    assert buf.dropped_blocks == 2
    assert buf.qsize() == 3

    popped = [buf.pop_nowait() for _ in range(3)]
    assert [f.frame_id for f in popped if f is not None] == [3, 4, 5]
    assert buf.pop_nowait() is None


@pytest.mark.unit
def test_audio_device_discovery_and_missing_device_errors() -> None:
    """Verify microphone discovery, selection, and missing-device error handling."""
    fake_sd = _FakeSoundDevice(
        devices=[
            {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000},
            {"name": "USB Mic", "max_input_channels": 1, "default_samplerate": 16000},
            {"name": "Array Mic", "max_input_channels": 2, "default_samplerate": 48000},
        ],
        default_in=1,
    )
    devs = list_input_devices(sounddevice_module=fake_sd)
    assert [d.name for d in devs] == ["USB Mic", "Array Mic"]
    assert resolve_input_device(None, sounddevice_module=fake_sd).name == "USB Mic"
    assert resolve_input_device("array", sounddevice_module=fake_sd).index == 2

    with pytest.raises(AudioDeviceError, match="AUDIO_DEVICE_ID=99"):
        resolve_input_device(99, sounddevice_module=fake_sd)

    empty_sd = _FakeSoundDevice(devices=[{"name": "Speakers", "max_input_channels": 0}])
    with pytest.raises(AudioDeviceError, match="No audio input devices"):
        resolve_input_device(None, sounddevice_module=empty_sd)


@pytest.mark.unit
async def test_audio_observer_requires_explicit_activation_and_handles_permission_denied() -> None:
    """Verify microphone stays disabled unless explicitly activated and handles OS denials."""
    settings = AppSettings(_env_file=None, audio_enabled=False)
    observer = AudioObserver(settings=settings)
    assert observer.is_active is False
    assert observer.microphone_status == "disabled"

    with pytest.raises(AudioCaptureError, match="AUDIO_ENABLED=false"):
        await observer.initialize()

    denied_stream = _FakeStream(start_error=RuntimeError("Permission denied by Windows privacy"))
    active_settings = AppSettings(_env_file=None, audio_enabled=True)
    denied_observer = AudioObserver(
        settings=active_settings,
        stream_factory=lambda **kw: denied_stream,
    )
    with pytest.raises(AudioPermissionError, match="Microphone permission denied"):
        await denied_observer.initialize()
    await denied_observer.close()


@pytest.mark.unit
async def test_speech_transcriber_lazy_load_and_cuda_cpu_fallback() -> None:
    """Verify lazy model loading, CUDA-to-CPU fallback, and empty-audio rejection."""
    settings = AppSettings(
        _env_file=None,
        whisper_device=WhisperDevice.AUTO,
        whisper_compute_type=WhisperComputeType.AUTO,
    )
    calls: list[tuple[str, str]] = []
    fake_model = _FakeWhisperModel("click submit")

    def _factory(model_size: str, device: str, compute_type: str, local_only: bool) -> Any:
        del model_size, local_only
        calls.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("cublas64_12.dll not found")
        return fake_model

    transcriber = SpeechTranscriber(
        settings=settings,
        model_factory=_factory,
        cuda_detector=lambda: True,
    )
    assert transcriber.is_loaded is False

    empty_seg = SpeechSegment(
        segment_id=1,
        audio=np.zeros((0,), dtype=np.float32),
        sample_rate=16000,
        started_at_ns=0,
        ended_at_ns=0,
        duration_ms=0.0,
        speech_duration_ms=0.0,
        speech_ratio=0.0,
    )
    with pytest.raises(AudioTranscriptionError, match="empty"):
        await transcriber.transcribe_segment(empty_seg)
    assert transcriber.is_loaded is False

    valid_seg = SpeechSegment(
        segment_id=2,
        audio=np.ones((1600,), dtype=np.float32) * 0.1,
        sample_rate=16000,
        started_at_ns=0,
        ended_at_ns=100_000_000,
        duration_ms=100.0,
        speech_duration_ms=100.0,
        speech_ratio=1.0,
    )
    result = await transcriber.transcribe_segment(valid_seg)
    assert result.text == "click submit"
    assert transcriber.is_loaded is True
    assert transcriber.active_runtime == ("cpu", "int8")
    assert calls == [("cuda", "float16"), ("cpu", "int8")]

    await transcriber.close()
    assert transcriber.is_loaded is False


@pytest.mark.unit
def test_validate_transcript_result_filters_empty_and_hallucinations() -> None:
    """Verify transcript validator rejects silence hallucinations and noise artifacts."""
    empty = TranscriptResult("   ", "en", 0.9, -0.2, 0.1, 10.0)
    assert validate_transcript_result(empty) == (False, "empty_transcript")

    punct = TranscriptResult("...", "en", 0.9, -0.2, 0.1, 10.0)
    assert validate_transcript_result(punct) == (False, "punctuation_only_transcript")

    no_speech = TranscriptResult("hello", "en", 0.9, -0.2, 0.92, 10.0)
    assert validate_transcript_result(no_speech) == (False, "high_no_speech_probability")

    hallucination = TranscriptResult(
        "Thanks for watching.",
        "en",
        0.9,
        -0.5,
        0.65,
        10.0,
    )
    assert validate_transcript_result(hallucination, segment_speech_ratio=0.2) == (
        False,
        "likely_silence_hallucination",
    )

    valid = TranscriptResult("Open browser", "en", 0.95, -0.2, 0.05, 22.0)
    assert validate_transcript_result(valid) == (True, None)


@pytest.mark.unit
async def test_audio_observer_rejects_duplicate_transcripts_and_preserves_intent_version() -> None:
    """Verify duplicate transcripts do not advance SharedState.intent_version."""
    settings = AppSettings(
        _env_file=None,
        audio_enabled=True,
        audio_block_duration_ms=100,
        vad_pre_roll_ms=0,
        vad_min_speech_duration_ms=100,
        vad_silence_duration_ms=100,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    fake_model = _FakeWhisperModel("open notepad")
    transcriber = SpeechTranscriber(
        settings=settings,
        model_factory=lambda *a: fake_model,
        cuda_detector=lambda: False,
    )

    from app.perception.vad import VoiceActivityDetector

    vad = VoiceActivityDetector(
        settings=settings,
        prob_fn=lambda audio, sr: 0.9 if float(np.max(audio)) > 0.3 else 0.0,
    )
    observer = AudioObserver(
        settings=settings,
        intent_manager=intent_mgr,
        vad=vad,
        transcriber=transcriber,
    )

    seg = SpeechSegment(
        segment_id=1,
        audio=np.ones((1600,), dtype=np.float32) * 0.5,
        sample_rate=16000,
        started_at_ns=0,
        ended_at_ns=100_000_000,
        duration_ms=100.0,
        speech_duration_ms=100.0,
        speech_ratio=1.0,
    )
    first = await observer._handle_segment(seg)
    second = await observer._handle_segment(seg)

    assert first is not None and first.intent_version == 1
    assert second is None
    assert state.intent_version == 1
    assert observer.get_stats().transcripts_duplicate == 1
    await transcriber.close()
