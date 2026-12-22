"""Integration tests for the complete mocked four-loop SkyPilot AI pipeline."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from app.core.config import AppSettings
from app.core.events import EventType
from app.core.orchestrator import Orchestrator
from app.execution.controller import ExecutionController
from app.intelligence.gemini import GeminiClient
from app.perception.audio import AudioObserver, SpeechTranscriber
from app.perception.screen import ScreenObserver
from app.perception.vad import VoiceActivityDetector


class _ScriptedMSS:
    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]
        self._step = 0

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self._step += 1
        # First frame bright, subsequent frames identical (static) to verify zero flooding
        val = 180 if self._step == 1 else 180
        arr = np.full((monitor["height"], monitor["width"], 4), val, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        return None


class _ScriptedAudioStream:
    def __init__(self, *, callback: Any, blocks: list[np.ndarray]) -> None:
        self._callback = callback
        self._blocks = blocks

    def start(self) -> None:
        for block in self._blocks:
            self._callback(block, block.shape[0], None, None)

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


@dataclass
class _WSeg:
    text: str
    avg_logprob: float = -0.1
    no_speech_prob: float = 0.01


@dataclass
class _WInfo:
    language: str = "en"
    language_probability: float = 0.99


class _MockSDKClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []
        self.aio = type("_Aio", (), {"models": self})()

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return type(
            "_Resp",
            (),
            {
                "text": json.dumps(self._payload),
                "parsed": None,
                "usage_metadata": type(
                    "_U",
                    (),
                    {"prompt_token_count": 100, "candidates_token_count": 20, "total_token_count": 120},
                )(),
            },
        )()


class _MockPyAutoGUI:
    def __init__(self) -> None:
        self.FAILSAFE = True
        self.PAUSE = 0.0
        self.clicks: list[tuple[int | None, int | None]] = []
        self.typed: list[str] = []

    def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        del button
        self.clicks.append((x, y))

    def write(self, message: str) -> None:
        self.typed.append(message)


@pytest.mark.integration
async def test_four_loop_pipeline_end_to_end_with_mocked_engines() -> None:
    """Verify OBSERVE + LISTEN + INFER + EXECUTE run concurrently end-to-end."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyFourLoopPipelineTest1234567890",
        gemini_model="gemini-test",
        ai_min_request_interval_seconds=0.0,
        audio_enabled=True,
        audio_block_duration_ms=50,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=100,
        vad_silence_duration_ms=100,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
        screen_capture_fps=20,
    )

    silence = np.zeros((800, 1), dtype=np.float32)
    speech = np.full((800, 1), 0.7, dtype=np.float32)
    audio_blocks = [speech, speech, silence, silence]

    mock_sdk = _MockSDKClient(
        {
            "status": "ready",
            "explanation": "Click search and type query",
            "commands": [
                {
                    "action": "click",
                    "coordinates": {"x": 320, "y": 180},
                    "reasoning_summary": "Focus input",
                },
                {
                    "action": "type",
                    "text": "hello",
                    "reasoning_summary": "Type greeting",
                },
            ],
        }
    )
    mock_gui = _MockPyAutoGUI()

    orchestrator = Orchestrator(settings=settings)
    orchestrator.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orchestrator.metrics,
        frame_buffer=orchestrator.frame_buffer,
        mss_factory=_ScriptedMSS,
    )
    orchestrator.audio_observer = AudioObserver(
        settings=settings,
        intent_manager=orchestrator.intent_manager,
        event_bus=orchestrator.event_bus,
        metrics=orchestrator.metrics,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.95 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM",
                (),
                {"transcribe": lambda self, audio, **kw: ([_WSeg("type hello")], _WInfo())},
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _ScriptedAudioStream(
            callback=kw["callback"],
            blocks=audio_blocks,
        ),
    )
    orchestrator.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orchestrator.budget_limiter,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        client_factory=lambda *a: mock_sdk,
    )
    orchestrator.execution_controller = ExecutionController(
        settings=settings,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        backend_factory=lambda: mock_gui,
    )
    orchestrator.mouse_executor = orchestrator.execution_controller.mouse_executor
    orchestrator.keyboard_executor = orchestrator.execution_controller.keyboard_executor

    await orchestrator.run(duration_seconds=0.35)

    # Screen frames observed, static frames filtered -> Gemini called only once!
    assert len(mock_sdk.calls) == 1
    assert mock_gui.clicks == [(320, 180)]
    assert mock_gui.typed == ["hello"]
    assert orchestrator.state.intent_version == 1
    assert orchestrator.metrics.get_counter("actions_executed") == 2

    events: list[str] = []
    while True:
        ev = orchestrator.event_bus.get_nowait()
        if ev is None:
            break
        events.append(ev.event_type)

    assert EventType.SCREEN_FRAME_UPDATED.value in events
    assert EventType.SPEECH_TRANSCRIBED.value in events
    assert EventType.INFERENCE_REQUESTED.value in events
    assert EventType.COMMAND_BATCH_READY.value in events
    assert EventType.COMMAND_EXECUTION_COMPLETED.value in events
    assert EventType.SYSTEM_SHUTDOWN.value in events


@pytest.mark.integration
async def test_four_loop_dry_run_never_touches_desktop_when_execution_disabled() -> None:
    """Verify dry_run_execution=True validates commands with EXECUTION_ENABLED=false."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyDryRunFourLoopTest1234567890",
        gemini_model="gemini-test",
        ai_min_request_interval_seconds=0.0,
        execution_enabled=False,
        require_action_confirmation=False,
        screen_capture_fps=20,
    )
    mock_sdk = _MockSDKClient(
        {
            "status": "ready",
            "explanation": "Click dry run target",
            "commands": [
                {
                    "action": "click",
                    "coordinates": {"x": 100, "y": 100},
                    "reasoning_summary": "Dry-run click",
                }
            ],
        }
    )

    orchestrator = Orchestrator(settings=settings, dry_run_execution=True)
    orchestrator.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orchestrator.metrics,
        frame_buffer=orchestrator.frame_buffer,
        mss_factory=_ScriptedMSS,
    )
    orchestrator.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orchestrator.budget_limiter,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        client_factory=lambda *a: mock_sdk,
    )
    orchestrator.execution_controller.mouse_executor._backend_factory = lambda: (
        _ for _ in ()
    ).throw(AssertionError("PyAutoGUI must never be instantiated in dry-run mode"))

    await orchestrator.start()
    await asyncio.sleep(0.06)
    await orchestrator.submit_instruction("Click target")
    await asyncio.sleep(0.1)
    await orchestrator.stop()

    assert orchestrator.metrics.get_counter("actions_dry_run") == 1
    assert orchestrator.metrics.get_counter("actions_executed") == 0
