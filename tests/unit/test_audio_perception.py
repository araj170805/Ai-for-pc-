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
    classify_audio_diagnostic,
    list_input_devices,
    normalize_segment_for_whisper,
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

    # Also verify runtime fallback if CUDA init succeeds but model.transcribe() fails on CUDA DLL.
    class _CudaFailOnTranscribeModel:
        def transcribe(self, audio: np.ndarray, **kwargs: object) -> tuple[list[Any], Any]:
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

    calls2: list[tuple[str, str]] = []

    def _runtime_fail_factory(
        model_size: str, device: str, compute_type: str, local_only: bool
    ) -> Any:
        del model_size, local_only
        calls2.append((device, compute_type))
        return _CudaFailOnTranscribeModel() if device == "cuda" else fake_model

    rt_transcriber = SpeechTranscriber(
        settings=settings,
        model_factory=_runtime_fail_factory,
        cuda_detector=lambda: True,
    )
    rt_res = await rt_transcriber.transcribe_segment(valid_seg)
    assert rt_res.text == "click submit"
    assert rt_transcriber.active_runtime == ("cpu", "int8")
    assert calls2 == [("cuda", "float16"), ("cpu", "int8")]
    await rt_transcriber.close()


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


@pytest.mark.unit
async def test_audio_observer_skips_stereo_mix_and_resamples_48khz_to_16khz() -> None:
    """Verify physical mic preference over Stereo Mix and 48kHz->16kHz resampling."""
    fake_devices = [
        {
            "name": "Stereo Mix (Realtek HD Audio Stereo input)",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Microphone Array 1 (AMDAfdInstall Wave Microphone - 1)",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]

    class _FakeSD48k:
        default = type("_D", (), {"device": (-1, 0)})()

        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            return fake_devices

        @staticmethod
        def check_input_settings(*, device: int, samplerate: int, channels: int) -> None:
            if samplerate == 16000:
                raise RuntimeError("Invalid sample rate")

    selected = resolve_input_device(None, sounddevice_module=_FakeSD48k)
    assert selected.index == 1
    assert "Microphone Array 1" in selected.name

    opened: dict[str, Any] = {}

    class _FakeStream:
        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    def _stream_factory(**kw: Any) -> _FakeStream:
        opened.update(kw)
        return _FakeStream()

    settings = AppSettings(_env_file=None, audio_sample_rate=16000, audio_block_duration_ms=32)
    obs = AudioObserver(
        settings=settings,
        sounddevice_module=_FakeSD48k,
        stream_factory=_stream_factory,
        allow_activation=True,
    )
    await obs.initialize()
    try:
        assert opened["samplerate"] == 48000
        assert opened["blocksize"] == 1536
        # Inject a 32ms 48kHz block with NaN + amplitude 0.25 -> must yield 512 16kHz samples
        raw_block = np.full((1536, 1), 0.25, dtype=np.float32)
        raw_block[0, 0] = np.nan
        obs._on_audio_callback(raw_block, 1536, None, None)
        frame = await obs.audio_buffer.get(timeout=0.5)
        assert frame is not None
        assert frame.samples.shape == (512,)
        assert frame.sample_rate == 16000
        assert np.all(np.isfinite(frame.samples))
    finally:
        await obs.close()


@pytest.mark.unit
async def test_audio_diagnostic_telemetry_and_classification() -> None:
    """Verify read-only raw/processed RMS, peak, VAD prob, non-finite, clip, and drop stats."""
    settings = AppSettings(
        _env_file=None,
        audio_queue_size=4,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
    )
    from app.perception.vad import VoiceActivityDetector

    vad = VoiceActivityDetector(
        settings=settings,
        prob_fn=lambda audio, sr: 0.35 if float(np.max(np.abs(audio))) > 0.05 else 0.02,
    )
    obs = AudioObserver(
        settings=settings,
        vad=vad,
        stream_factory=lambda **kw: type(
            "_S",
            (),
            {"start": lambda self: None, "stop": lambda self: None, "close": lambda self: None},
        )(),
        allow_activation=True,
    )
    await obs.initialize()
    try:
        # Push 6 blocks into maxsize=4 buffer -> 2 dropped overflows, include NaN + clip
        b1 = np.full((512, 1), 0.2, dtype=np.float32)
        b1[0, 0] = np.nan
        b1[1, 0] = 1.0  # clipped
        b2 = np.full((512, 1), 0.002, dtype=np.float32)
        for block in (b1, b2, b1, b2, b1, b2):
            obs._on_audio_callback(block, 512, None, None)

        while obs.audio_buffer.qsize() > 0:
            frame = await obs.audio_buffer.get(timeout=0.1)
            if frame is not None:
                await obs.process_frame(frame)

        diag = obs.get_diagnostic_summary()
        assert diag.stream_activated_during_run is True
        assert diag.blocks_captured == 6
        assert diag.blocks_dropped == 2
        assert diag.non_finite_samples == 3
        assert diag.clipped_samples == 3
        assert diag.raw_rms_max > 0.1
        assert diag.processed_peak_max > 0.1
        assert diag.max_vad_probability == pytest.approx(0.35)
        assert diag.speech_blocks == 0
        assert diag.non_silent_audio_detected is True
    finally:
        await obs.close()

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.0,
            processed_rms_max=0.0,
            processed_peak_max=0.0,
            max_vad_probability=0.01,
            vad_threshold=0.5,
            speech_blocks=0,
            non_finite_samples=0,
            segments_detected=0,
            segments_discarded_noise=0,
        )[0]
        == "no_signal_or_muted"
    )

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.002,
            processed_rms_max=0.002,
            processed_peak_max=0.005,
            max_vad_probability=0.25,
            vad_threshold=0.5,
            speech_blocks=0,
            non_finite_samples=0,
            segments_detected=0,
            segments_discarded_noise=0,
        )[0]
        == "low_volume_speech"
    )

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.05,
            processed_rms_max=0.05,
            processed_peak_max=0.1,
            max_vad_probability=0.35,
            vad_threshold=0.5,
            speech_blocks=0,
            non_finite_samples=0,
            segments_detected=0,
            segments_discarded_noise=0,
        )[0]
        == "vad_below_threshold"
    )

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.05,
            processed_rms_max=0.0,
            processed_peak_max=0.0,
            max_vad_probability=0.0,
            vad_threshold=0.5,
            speech_blocks=0,
            non_finite_samples=0,
            segments_detected=0,
            segments_discarded_noise=0,
        )[0]
        == "preprocessing_anomaly"
    )

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.05,
            processed_rms_max=0.05,
            processed_peak_max=0.1,
            max_vad_probability=0.9,
            vad_threshold=0.5,
            speech_blocks=4,
            non_finite_samples=0,
            segments_detected=0,
            segments_discarded_noise=1,
        )[0]
        == "segmentation_short_noise_bursts"
    )

    assert (
        classify_audio_diagnostic(
            blocks_captured=10,
            raw_rms_max=0.05,
            processed_rms_max=0.05,
            processed_peak_max=0.1,
            max_vad_probability=0.95,
            vad_threshold=0.5,
            speech_blocks=12,
            non_finite_samples=0,
            segments_detected=1,
            segments_discarded_noise=0,
        )[0]
        == "pipeline_healthy"
    )


@pytest.mark.unit
def test_default_whisper_model_factory_prefers_local_cache_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache-first loader must avoid remote HF Hub calls when cached model already exists."""
    import sys
    import types

    from app.perception.audio import _default_whisper_model_factory

    calls: list[bool] = []

    class _FakeWhisper:
        def __init__(self, model_size: str, **kwargs: Any) -> None:
            del model_size
            calls.append(bool(kwargs.get("local_files_only")))
            if kwargs.get("local_files_only") and not state["cached"]:
                raise FileNotFoundError("not in local cache")

    state = {"cached": True}
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisper),
    )

    _default_whisper_model_factory("base", "cpu", "int8", False)
    assert calls == [True]

    calls.clear()
    state["cached"] = False
    _default_whisper_model_factory("base", "cpu", "int8", False)
    assert calls == [True, False]


@pytest.mark.unit
async def test_listen_diagnostic_handles_first_frame_timeout_init_error_and_cancellation() -> None:
    """Verify --listen-diagnostic bounds waits, skips banner on error, and cleans up stream."""
    import asyncio

    import main as cli_main
    from app.perception.vad import VoiceActivityDetector

    class _TrackedStream:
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

    settings = AppSettings(_env_file=None)

    # 1. First-frame timeout: stream opens, delivers zero blocks, returns 1 and closes cleanly.
    stream_timeout = _TrackedStream()
    obs_timeout = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.0),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: _FakeWhisperModel("noop"),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: stream_timeout,
        allow_activation=True,
    )
    logs_timeout: list[str] = []
    code_timeout = await cli_main._run_listen_diagnostic(
        settings,
        duration_seconds=0.2,
        explicit_opt_in=True,
        observer=obs_timeout,
        first_frame_timeout_seconds=0.1,
        output_fn=logs_timeout.append,
    )
    assert code_timeout == 1
    assert stream_timeout.started and stream_timeout.stopped and stream_timeout.closed
    assert not any("MICROPHONE ACTIVE" in line for line in logs_timeout)
    assert any("START Whisper initialization" in line for line in logs_timeout)
    assert any("DONE  Whisper warmup" in line for line in logs_timeout)

    # 2. Initialization failure: returns 1 cleanly, never prints MICROPHONE ACTIVE.
    stream_fail = _TrackedStream(start_error=RuntimeError("driver error"))
    obs_fail = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.0),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: _FakeWhisperModel("noop"),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: stream_fail,
        allow_activation=True,
    )
    logs_fail: list[str] = []
    code_fail = await cli_main._run_listen_diagnostic(
        settings,
        duration_seconds=0.2,
        explicit_opt_in=True,
        observer=obs_fail,
        output_fn=logs_fail.append,
    )
    assert code_fail == 1
    assert obs_fail.is_active is False
    assert not any("MICROPHONE ACTIVE" in line for line in logs_fail)

    # 3. Task cancellation while waiting for first frame cleans up stream and transcriber.
    stream_cancel = _TrackedStream()
    obs_cancel = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.0),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: _FakeWhisperModel("noop"),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: stream_cancel,
        allow_activation=True,
    )
    logs_cancel: list[str] = []
    task = asyncio.create_task(
        cli_main._run_listen_diagnostic(
            settings,
            duration_seconds=1.0,
            explicit_opt_in=True,
            observer=obs_cancel,
            first_frame_timeout_seconds=2.0,
            output_fn=logs_cancel.append,
        )
    )
    for _ in range(40):
        if stream_cancel.started:
            break
        await asyncio.sleep(0.02)
    assert stream_cancel.started is True
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream_cancel.stopped and stream_cancel.closed
    assert not any("MICROPHONE ACTIVE" in line for line in logs_cancel)


@pytest.mark.unit
async def test_bounded_segment_normalization_and_language_passthrough(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify 0.7-target 20x-capped normalization, immutability, silence/NaN safety, and lang."""
    import logging

    # 1. Quiet speech (peak=0.05) -> amplified 14x to 0.7 without mutating original segment
    quiet = np.array([0.0, 0.025, -0.05, 0.01], dtype=np.float32)
    quiet_copy = quiet.copy()
    norm_quiet, applied_q, gain_q = normalize_segment_for_whisper(quiet)
    assert applied_q is True
    assert gain_q == pytest.approx(14.0)
    assert float(np.max(np.abs(norm_quiet))) == pytest.approx(0.7, abs=1e-5)
    assert np.array_equal(quiet, quiet_copy)

    # 2. Normal-level speech (peak=0.5 > 0.35) -> left unchanged
    normal = np.array([0.1, -0.5, 0.3], dtype=np.float32)
    norm_normal, applied_n, gain_n = normalize_segment_for_whisper(normal)
    assert applied_n is False
    assert gain_n == pytest.approx(1.0)
    assert np.allclose(norm_normal, normal)

    # 3. Silence / sub-threshold noise (peak=0.002 < 0.005) -> not amplified
    silence = np.array([0.0, 0.002, -0.001], dtype=np.float32)
    norm_sil, applied_s, gain_s = normalize_segment_for_whisper(silence)
    assert applied_s is False
    assert gain_s == pytest.approx(1.0)
    assert np.allclose(norm_sil, silence)

    # 4. Non-finite input safely rejected
    bad = np.array([0.01, np.nan, 0.02], dtype=np.float32)
    with pytest.raises(AudioTranscriptionError, match="non-finite"):
        normalize_segment_for_whisper(bad)

    # 5. Maximum gain never exceeds 20x (peak=0.01 * 20 = 0.2, not 0.7)
    very_quiet = np.array([0.0, 0.01, -0.01], dtype=np.float32)
    norm_vq, applied_vq, gain_vq = normalize_segment_for_whisper(very_quiet)
    assert applied_vq is True
    assert gain_vq == pytest.approx(20.0)
    assert float(np.max(np.abs(norm_vq))) == pytest.approx(0.2, abs=1e-5)
    assert float(np.min(norm_vq)) >= -1.0 and float(np.max(norm_vq)) <= 1.0

    # 6 & 7. SpeechTranscriber passes configured language ('en' and 'fr'), keeps original
    # SpeechSegment unchanged, and logs normalization state without logging audio samples.
    captured_calls: list[dict[str, Any]] = []

    class _RecordingWhisperModel:
        def transcribe(self, audio: np.ndarray, **kwargs: object) -> tuple[list[Any], Any]:
            captured_calls.append(
                {
                    "audio": audio.copy(),
                    "language": kwargs.get("language"),
                    "beam_size": kwargs.get("beam_size"),
                    "initial_prompt": kwargs.get("initial_prompt"),
                }
            )
            return [_FakeWhisperSeg("Type Hello from SkyPilot.")], _FakeWhisperInfo(
                language=str(kwargs.get("language") or "en")
            )

    raw_seg_audio = np.full((1600,), 0.025, dtype=np.float32)
    raw_seg_snapshot = raw_seg_audio.copy()
    seg = SpeechSegment(
        segment_id=10,
        audio=raw_seg_audio,
        sample_rate=16000,
        started_at_ns=0,
        ended_at_ns=100_000_000,
        duration_ms=100.0,
        speech_duration_ms=100.0,
        speech_ratio=1.0,
    )

    caplog.set_level(logging.INFO)
    settings_en = AppSettings(_env_file=None, whisper_language="en")
    trans_en = SpeechTranscriber(
        settings=settings_en,
        model_factory=lambda *a: _RecordingWhisperModel(),
        cuda_detector=lambda: False,
    )
    res_en = await trans_en.transcribe_segment(seg)
    assert res_en.text == "Type Hello from SkyPilot."
    assert np.array_equal(seg.audio, raw_seg_snapshot)
    assert captured_calls[-1]["language"] == "en"
    assert float(np.max(np.abs(captured_calls[-1]["audio"]))) == pytest.approx(0.5, abs=1e-5)
    assert "normalized=True, gain=20.00x" in caplog.text
    await trans_en.close()

    # Configurable non-English language must also be preserved.
    settings_fr = AppSettings(_env_file=None, whisper_language="fr")
    trans_fr = SpeechTranscriber(
        settings=settings_fr,
        model_factory=lambda *a: _RecordingWhisperModel(),
        cuda_detector=lambda: False,
    )
    await trans_fr.transcribe_segment(seg)
    assert captured_calls[-1]["language"] == "fr"
    await trans_fr.close()


@pytest.mark.unit
async def test_audio_observer_drains_buffer_and_flushes_pending_speech_on_stop_event() -> None:
    """Stopping capture via stop_event must drain buffered blocks and flush active speech."""
    import asyncio

    settings = AppSettings(
        _env_file=None,
        audio_enabled=True,
        audio_sample_rate=16000,
        audio_block_duration_ms=32,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=250,  # 8 blocks = 256 ms
        vad_silence_duration_ms=600,  # 19 blocks = 608 ms
    )
    from app.perception.vad import VoiceActivityDetector

    speech_block = np.full((512, 1), 0.7, dtype=np.float32)
    short_tail = np.zeros((512, 1), dtype=np.float32)
    # 9 speech blocks (288ms >= 250ms) + 2 silence blocks (64ms < 600ms) -> stays in_speech
    blocks = [speech_block] * 9 + [short_tail] * 2

    class _DeferredStream(_FakeStream):
        def __init__(self, cb: Any) -> None:
            super().__init__()
            self._cb = cb

        def emit_all(self) -> None:
            for b in blocks:
                self._cb(b, b.shape[0], None, None)

    holder: list[_DeferredStream] = []

    def _sf(**kw: Any) -> _DeferredStream:
        st = _DeferredStream(kw["callback"])
        holder.append(st)
        return st

    observer = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.75 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: _FakeWhisperModel("Type Hello from SkyPilot"),
            cuda_detector=lambda: False,
        ),
        stream_factory=_sf,
    )
    stop_ev = asyncio.Event()
    transcripts: list[str] = []

    async def _driver() -> None:
        while not observer.is_active:
            await asyncio.sleep(0.01)
        # Emit all blocks then signal capture stop + wake before 600ms trailing silence arrives
        holder[0].emit_all()
        stop_ev.set()
        observer.audio_buffer.wake()

    driver_task = asyncio.create_task(_driver())
    stats = await observer.run(
        stop_event=stop_ev, on_transcript=lambda e: transcripts.append(e.text)
    )
    await driver_task

    assert stats.blocks_captured == 11
    assert stats.segments_detected == 1
    assert stats.transcripts_accepted == 1
    assert transcripts == ["Type Hello from SkyPilot"]


@pytest.mark.unit
async def test_audio_suppresses_punctuation_duplicates_low_confidence_and_init_errors() -> None:
    """Suppress punctuation-variant duplicates, marginal low-confidence speech, and init fail."""
    from app.perception.vad import VoiceActivityDetector

    settings = AppSettings(_env_file=None, audio_enabled=True, whisper_language="en")
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)

    # 1. Borderline low-confidence transcript & low language confidence rejected
    assert validate_transcript_result(
        TranscriptResult("maybe hello", "en", 0.15, -0.3, 0.1, 10.0)
    ) == (False, "low_language_confidence")
    assert validate_transcript_result(
        TranscriptResult("unclear words", "en", 0.8, -1.4, 0.6, 10.0)
    ) == (False, "low_confidence_borderline_speech")

    # 2. Punctuation-variant duplicate ("Open Notepad" vs "Open Notepad.") suppressed cleanly
    script = iter(["Open Notepad", "Open Notepad.", "Type Hello, from SkyPilot!"])

    class _SeqModel:
        def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[list[_FakeWhisperSeg], Any]:
            del audio, kwargs
            return [_FakeWhisperSeg(text=next(script))], _FakeWhisperInfo()

    obs = AudioObserver(
        settings=settings,
        intent_manager=intent_mgr,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.9),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: _SeqModel(),
            cuda_detector=lambda: False,
        ),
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
    ev1 = await obs._handle_segment(seg)
    ev2 = await obs._handle_segment(seg)
    ev3 = await obs._handle_segment(seg)

    assert ev1 is not None and ev1.intent_version == 1
    assert ev2 is None
    assert ev3 is not None and ev3.intent_version == 2
    assert obs.get_stats().transcripts_duplicate == 1
    await obs.transcriber.close()

    # 3. Whisper initialization failure surfaces AudioTranscriptionError cleanly
    def _broken_factory(*args: Any) -> Any:
        raise OSError("corrupt model weights")

    bad_transcriber = SpeechTranscriber(
        settings=settings,
        model_factory=_broken_factory,
        cuda_detector=lambda: False,
    )
    with pytest.raises(AudioTranscriptionError, match="Failed to initialize Whisper model"):
        await bad_transcriber.initialize()
    await bad_transcriber.close()
