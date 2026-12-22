"""Integration tests for the complete Phase 2 local voice perception pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.core.config import AppSettings
from app.core.events import AsyncEventBus, LoopName, TranscriptEvent
from app.core.state import SessionBudgetLimiter, SharedState
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import AudioObserver, SpeechTranscriber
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
