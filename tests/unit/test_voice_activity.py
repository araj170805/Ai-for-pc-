"""Unit tests for VoiceActivityDetector and SpeechSegmenter (Phase 2)."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.config import AppSettings, VadBackend
from app.perception.vad import SpeechSegmenter, VoiceActivityDetector


def _block(value: float, *, samples: int = 512) -> np.ndarray:
    return np.full((samples,), value, dtype=np.float32)


@pytest.mark.unit
def test_vad_detects_silence_and_validates_shape() -> None:
    """Verify real local VAD backends classify pure silence as non-speech."""
    settings_silero = AppSettings(
        _env_file=None,
        vad_backend=VadBackend.SILERO,
        vad_threshold=0.5,
    )
    vad_silero = VoiceActivityDetector(settings=settings_silero)
    silence = np.zeros((512,), dtype=np.float32)
    decision = vad_silero.detect(silence, sample_rate=16000)
    assert decision.is_speech is False
    assert 0.0 <= decision.probability < 0.5
    assert decision.backend == "silero"

    settings_webrtc = AppSettings(
        _env_file=None,
        vad_backend=VadBackend.WEBRTC,
        vad_threshold=0.5,
    )
    vad_webrtc = VoiceActivityDetector(settings=settings_webrtc)
    webrtc_decision = vad_webrtc.detect(np.zeros((320,), dtype=np.float32), sample_rate=16000)
    assert webrtc_decision.is_speech is False
    assert webrtc_decision.backend == "webrtc"

    with pytest.raises(ValueError, match="Expected 1-D mono"):
        vad_silero.detect(np.zeros((512, 2), dtype=np.float32), sample_rate=16000)


@pytest.mark.unit
def test_segmenter_handles_pre_roll_post_roll_and_silence_hysteresis() -> None:
    """Verify pre-roll preservation, pause tolerance, and post-roll trimming."""
    settings = AppSettings(
        _env_file=None,
        audio_sample_rate=16000,
        audio_block_duration_ms=32,  # 512 samples = 32ms per block
        vad_threshold=0.5,
        vad_pre_roll_ms=64,  # 2 blocks
        vad_post_roll_ms=32,  # 1 block
        vad_min_speech_duration_ms=96,  # 3 blocks
        vad_silence_duration_ms=128,  # 4 blocks
        vad_max_segment_duration_ms=5000,
    )
    # Blocks with amplitude >= 0.4 are treated as speech by deterministic test prob_fn
    vad = VoiceActivityDetector(
        settings=settings,
        prob_fn=lambda audio, sr: 0.9 if float(np.max(np.abs(audio))) >= 0.4 else 0.05,
    )
    segmenter = SpeechSegmenter(settings=settings, vad=vad)

    ts = 1_000_000_000
    step_ns = 32_000_000

    # 3 silent pre-roll blocks (marker values 0.01, 0.02, 0.03)
    for marker in (0.01, 0.02, 0.03):
        assert segmenter.process_block(_block(marker), sample_rate=16000, timestamp_ns=ts) is None
        ts += step_ns

    # 2 speech blocks -> pause of 2 blocks (< 4 block silence threshold) -> 2 more speech blocks
    for val in (0.5, 0.5, 0.0, 0.0, 0.6, 0.6):
        assert segmenter.process_block(_block(val), sample_rate=16000, timestamp_ns=ts) is None
        ts += step_ns
    assert segmenter.in_speech is True

    # 4 trailing silence blocks trigger segmentation
    emitted = None
    for _ in range(4):
        emitted = segmenter.process_block(_block(0.0), sample_rate=16000, timestamp_ns=ts)
        ts += step_ns

    assert emitted is not None
    assert segmenter.in_speech is False
    # Expected blocks: 2 pre-roll (0.02, 0.03) + 6 active + 1 post-roll = 9 blocks
    assert emitted.audio.shape[0] == 9 * 512
    assert float(emitted.audio[0]) == pytest.approx(0.02)
    assert emitted.speech_duration_ms >= 96.0


@pytest.mark.unit
def test_segmenter_discards_short_isolated_noise_burst() -> None:
    """Verify isolated noise bursts shorter than min_speech_duration_ms are discarded."""
    settings = AppSettings(
        _env_file=None,
        audio_sample_rate=16000,
        audio_block_duration_ms=32,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=160,  # requires 5 blocks
        vad_silence_duration_ms=100,  # ~3.1 blocks -> 4 blocks ends segment
    )
    vad = VoiceActivityDetector(
        settings=settings,
        prob_fn=lambda audio, sr: 0.95 if float(np.max(audio)) > 0.3 else 0.0,
    )
    segmenter = SpeechSegmenter(settings=settings, vad=vad)

    ts = 1_000_000_000
    # 2 speech blocks (64ms < 160ms) followed by silence
    for val in (0.8, 0.8, 0.0, 0.0, 0.0, 0.0):
        seg = segmenter.process_block(_block(val), sample_rate=16000, timestamp_ns=ts)
        assert seg is None
        ts += 32_000_000

    assert segmenter.discarded_noise_segments == 1
    assert segmenter.in_speech is False


@pytest.mark.unit
def test_segmenter_enforces_max_segment_duration() -> None:
    """Verify continuous speech flushes cleanly at VAD_MAX_SEGMENT_DURATION_MS."""
    settings = AppSettings(
        _env_file=None,
        audio_sample_rate=16000,
        audio_block_duration_ms=100,  # 1600 samples
        vad_threshold=0.5,
        vad_pre_roll_ms=0,
        vad_min_speech_duration_ms=200,
        vad_silence_duration_ms=500,
        vad_max_segment_duration_ms=1000,  # 10 blocks
    )
    vad = VoiceActivityDetector(settings=settings, prob_fn=lambda audio, sr: 0.9)
    segmenter = SpeechSegmenter(settings=settings, vad=vad)

    emitted = None
    ts = 1_000_000_000
    for _ in range(10):
        emitted = segmenter.process_block(
            _block(0.5, samples=1600),
            sample_rate=16000,
            timestamp_ns=ts,
        )
        ts += 100_000_000

    assert emitted is not None
    assert emitted.duration_ms == pytest.approx(1000.0)
    assert segmenter.in_speech is False
