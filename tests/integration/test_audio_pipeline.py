"""Integration tests for the complete Phase 2 local voice perception pipeline."""

from __future__ import annotations

import asyncio
import base64
import io
import subprocess
import sys
import wave
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.core.config import AppSettings, WhisperComputeType, WhisperDevice
from app.core.events import AsyncEventBus, LoopName, TranscriptEvent
from app.core.state import SessionBudgetLimiter, SharedState
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import AudioObserver, SpeechTranscriber, _resample_mono_block
from app.perception.vad import VoiceActivityDetector


class _SimulatedInputStream:
    """Fake sounddevice.InputStream driving deterministic audio callbacks."""

    def __init__(self, *, callback: Callable[..., None], blocks: list[np.ndarray]) -> None:
        self._callback = callback
        self._blocks = blocks
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True
        for block in self._blocks:
            self._callback(block, block.shape[0], None, None)

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True


@dataclass
class _SegmentObj:
    text: str
    avg_logprob: float = -0.15
    no_speech_prob: float = 0.02


@dataclass
class _InfoObj:
    language: str = "en"
    language_probability: float = 0.98


class _ScriptedWhisperModel:
    def __init__(self, script: list[str]) -> None:
        self._iter = iter(script)

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[list[_SegmentObj], _InfoObj]:
        del audio, kwargs
        text = next(self._iter, "")
        return ([_SegmentObj(text=text)] if text else []), _InfoObj()


@pytest.mark.integration
async def test_audio_pipeline_end_to_end_updates_shared_state_and_bus() -> None:
    """Verify capture -> buffer -> VAD -> segmentation -> STT -> SharedState + EventBus."""
    settings = AppSettings(
        _env_file=None,
        audio_enabled=True,
        audio_sample_rate=16000,
        audio_channels=1,
        audio_block_duration_ms=50,  # 800 samples per block
        audio_queue_size=64,
        vad_threshold=0.5,
        vad_pre_roll_ms=50,
        vad_post_roll_ms=50,
        vad_min_speech_duration_ms=150,  # 3 blocks
        vad_silence_duration_ms=100,  # 2 blocks
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_manager = IntentManager(state=state)
    event_bus = AsyncEventBus(maxsize=16)
    metrics = MetricsCollector(enabled=True)

    # Sequence: silence -> speech1 (3 blocks) -> silence (2 blocks) ->
    #           noise burst (1 block) -> silence (2 blocks) ->
    #           speech2 (3 blocks) -> silence (2 blocks)
    silence = np.zeros((800, 1), dtype=np.float32)
    speech = np.full((800, 1), 0.7, dtype=np.float32)
    blocks = [
        silence,
        speech,
        speech,
        speech,
        silence,
        silence,
        speech,  # short 50ms noise burst (< 150ms min_speech_duration_ms)
        silence,
        silence,
        speech,
        speech,
        speech,
        silence,
        silence,
    ]

    stream_holder: list[_SimulatedInputStream] = []

    def _stream_factory(**kwargs: Any) -> _SimulatedInputStream:
        st = _SimulatedInputStream(callback=kwargs["callback"], blocks=blocks)
        stream_holder.append(st)
        return st

    vad = VoiceActivityDetector(
        settings=settings,
        prob_fn=lambda audio, sr: 0.95 if float(np.max(np.abs(audio))) > 0.3 else 0.05,
    )
    transcriber = SpeechTranscriber(
        settings=settings,
        model_factory=lambda *a: _ScriptedWhisperModel(["Open Notepad", "Close Notepad"]),
        cuda_detector=lambda: False,
    )

    received: list[TranscriptEvent] = []
    observer = AudioObserver(
        settings=settings,
        intent_manager=intent_manager,
        event_bus=event_bus,
        metrics=metrics,
        vad=vad,
        transcriber=transcriber,
        stream_factory=_stream_factory,
    )

    stats = await observer.run(duration_seconds=0.12, on_transcript=received.append)

    assert observer.is_active is False
    assert stream_holder[0].closed is True
    assert stats.blocks_captured == len(blocks)
    assert stats.segments_discarded_noise == 1
    assert stats.transcripts_accepted == 2
    assert [ev.text for ev in received] == ["Open Notepad", "Close Notepad"]
    assert [ev.intent_version for ev in received] == [1, 2]
    assert state.intent_version == 2
    assert state.active_intent is not None
    assert state.active_intent.instruction == "Close Notepad"
    assert state.intent_changed_event.is_set() is True

    bus_ev1 = event_bus.get_nowait()
    bus_ev2 = event_bus.get_nowait()
    assert bus_ev1 is not None and bus_ev1.loop == LoopName.LISTEN
    assert bus_ev2 is not None and bus_ev2.event_type == "instruction_received"


@pytest.mark.integration
async def test_audio_observer_cancellation_cleans_up_stream_and_transcriber() -> None:
    """Verify cancelling running AudioObserver stops microphone and frees resources."""
    settings = AppSettings(_env_file=None, audio_enabled=True)
    stream_holder: list[_SimulatedInputStream] = []

    def _stream_factory(**kwargs: Any) -> _SimulatedInputStream:
        st = _SimulatedInputStream(callback=kwargs["callback"], blocks=[])
        stream_holder.append(st)
        return st

    observer = AudioObserver(settings=settings, stream_factory=_stream_factory)
    task = asyncio.create_task(observer.run())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert observer.is_active is False
    assert observer.microphone_status == "disabled"
    assert stream_holder[0].closed is True


def _render_in_memory_tts_16k(phrase: str) -> np.ndarray:
    """Synthesize an in-memory 16 kHz mono float32 speech waveform via Windows SAPI."""
    d, q = "$", "'"
    ps_script = (
        f"Add-Type -AssemblyName System.Speech; "
        f"{d}s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"{d}m = New-Object System.IO.MemoryStream; "
        f"{d}s.SetOutputToWaveStream({d}m); "
        f"{d}s.Rate = -1; "
        f"{d}s.Speak({q}{phrase}{q}); "
        f"{d}s.Dispose(); "
        f"[Convert]::ToBase64String({d}m.ToArray())"
    )
    encoded = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
    b64_wav = subprocess.check_output(
        ["powershell", "-NoProfile", "-EncodedCommand", encoded],
        text=True,
    ).strip()
    wav_bytes = base64.b64decode(b64_wav)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        pcm = wf.readframes(wf.getnframes())
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return _resample_mono_block(arr, src_rate=sr, dst_rate=16000)


@pytest.mark.integration
async def test_offline_synthetic_speech_pipeline_with_cached_whisper() -> None:
    """Verify full LISTEN pipeline on synthetic 48kHz->16kHz speech with cached Whisper base."""
    if sys.platform != "win32":
        pytest.skip("Windows System.Speech fixture requires win32.")

    try:
        from faster_whisper import WhisperModel

        WhisperModel("base", device="cpu", compute_type="int8", local_files_only=True)
    except Exception:
        pytest.skip("Cached faster-whisper 'base' model not present locally; skipping download.")

    try:
        speech_16k = _render_in_memory_tts_16k("Type Hello from SkyPilot.")
    except Exception as exc:
        pytest.skip(f"Windows SAPI speech synthesis unavailable: {exc}")

    peak = float(np.max(np.abs(speech_16k)))
    assert peak > 0.0
    speech_16k = (speech_16k / peak) * 0.7
    utterance_16k = np.concatenate(
        [
            np.zeros(int(0.5 * 16000), dtype=np.float32),
            speech_16k,
            np.zeros(int(0.8 * 16000), dtype=np.float32),
        ]
    )
    # Simulate 48 kHz microphone delivery into AudioObserver (downsampled cleanly to 16 kHz).
    utterance_48k = np.repeat(utterance_16k, 3)
    block_48k = 1536  # 32 ms @ 48 kHz
    blocks = [
        utterance_48k[i : i + block_48k].reshape(-1, 1)
        for i in range(0, len(utterance_48k) - block_48k + 1, block_48k)
    ]

    settings = AppSettings(
        _env_file=None,
        audio_enabled=True,
        audio_sample_rate=16000,
        audio_channels=1,
        audio_block_duration_ms=32,
        whisper_model="base",
        whisper_device=WhisperDevice.CPU,
        whisper_compute_type=WhisperComputeType.INT8,
        whisper_local_files_only=True,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_manager = IntentManager(state=state)
    received: list[TranscriptEvent] = []

    class _Fake48kSoundDevice:
        default = type("_D", (), {"device": (0, 0)})()

        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            return [
                {
                    "name": "Synthetic 48kHz Mic",
                    "max_input_channels": 1,
                    "default_samplerate": 48000.0,
                }
            ]

        @staticmethod
        def check_input_settings(*, device: int, samplerate: int, channels: int) -> None:
            del device, channels
            if samplerate != 48000:
                raise RuntimeError("Invalid sample rate")

    observer = AudioObserver(
        settings=settings,
        intent_manager=intent_manager,
        sounddevice_module=_Fake48kSoundDevice,
        stream_factory=lambda **kw: _SimulatedInputStream(
            callback=kw["callback"],
            blocks=blocks,
        ),
        allow_activation=True,
    )

    stats = await observer.run(duration_seconds=0.35, on_transcript=received.append)
    diag = observer.get_diagnostic_summary()

    assert diag.capture_sample_rate == 48000
    assert diag.process_sample_rate == 16000
    assert diag.non_finite_samples == 0
    assert diag.clipped_samples == 0
    assert stats.segments_detected == 1
    assert stats.transcripts_accepted == 1
    assert len(received) == 1
    assert received[0].intent_version == 1
    assert "hello" in received[0].text.lower()
    assert "skypilot" in received[0].text.lower()
    assert state.active_intent is not None
    assert state.intent_version == 1
