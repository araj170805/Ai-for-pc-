"""Integration tests for mid-flight voice interruption and emergency-stop propagation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import ChangeLevel, EventType, ScreenFrame
from app.core.orchestrator import Orchestrator
from app.core.state import AgentLifecycleState
from app.execution.controller import ExecutionController
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates
from app.intelligence.gemini import GeminiClient


@pytest.mark.integration
async def test_new_instruction_mid_flight_cancels_or_invalidates_stale_inference(
    sample_png_bytes: bytes,
) -> None:
    """Verify newer user instruction invalidates slow in-flight Gemini responses."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyInterruptionIntegration123456789",
        gemini_model="gemini-test",
        ai_min_request_interval_seconds=0.0,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )

    executed_clicks: list[tuple[int | None, int | None]] = []

    class _RecordingGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            del button
            executed_clicks.append((x, y))

    v1_started = asyncio.Event()

    class _SlowThenFastSDK:
        def __init__(self) -> None:
            self.aio = type("_Aio", (), {"models": self})()
            self.calls = 0

        async def generate_content(self, **kwargs: Any) -> Any:
            self.calls += 1
            prompt = str(kwargs.get("contents", ["", ""])[1])
            if "First" in prompt:
                v1_started.set()
                await asyncio.sleep(0.25)
                target = {"x": 111, "y": 111}
            else:
                target = {"x": 222, "y": 222}

            return type(
                "_Resp",
                (),
                {
                    "text": json.dumps(
                        {
                            "status": "ready",
                            "explanation": "Click target",
                            "commands": [
                                {
                                    "action": "click",
                                    "coordinates": target,
                                    "reasoning_summary": "Click",
                                }
                            ],
                        }
                    ),
                    "parsed": None,
                    "usage_metadata": None,
                },
            )()

    sdk = _SlowThenFastSDK()
    orchestrator = Orchestrator(settings=settings, enable_screen_loop=False)
    orchestrator.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orchestrator.budget_limiter,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        client_factory=lambda *a: sdk,
    )
    orchestrator.execution_controller = ExecutionController(
        settings=settings,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        backend_factory=lambda: _RecordingGui(),
    )

    await orchestrator.start()
    try:
        frame = ScreenFrame(
            frame_id=1,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=2000,
            height=1000,
            monitor_index=1,
            change_score=100.0,
            image_hash="interrupt-frame",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
        )
        await orchestrator._handle_observed_frame(frame)
        await orchestrator.submit_instruction("First slow command")
        await asyncio.wait_for(v1_started.wait(), timeout=1.0)

        # Interrupt while v1 Gemini request is still in flight
        await orchestrator.submit_instruction("Second urgent command")
        await asyncio.sleep(0.1)

        assert orchestrator.state.intent_version == 2
        # Resized 2000x1000 -> 1280x640 (scale=1.5625), so (222, 222) -> (347, 347).
        assert executed_clicks == [(347, 347)]
        assert orchestrator.metrics.get_counter("stale_inference_count") >= 1
    finally:
        await orchestrator.stop()


@pytest.mark.integration
async def test_emergency_stop_halts_queued_batches_and_releases_inputs() -> None:
    """Verify emergency_stop blocks queued commands and prevents subsequent dispatch."""
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )
    released: list[str] = []

    class _TrackingGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, **kwargs: Any) -> None:
            del kwargs
            raise AssertionError("No click may execute after emergency stop")

        def mouseUp(self, button: str = "left") -> None:
            released.append(f"mouseUp:{button}")

        def keyUp(self, key: str) -> None:
            released.append(f"keyUp:{key}")

    ctrl = ExecutionController(settings=settings, backend_factory=lambda: _TrackingGui())
    orchestrator = Orchestrator(
        settings=settings,
        execution_controller=ctrl,
        enable_screen_loop=False,
    )

    await orchestrator.start()
    await orchestrator.state.set_screen_dimensions(1920, 1080)
    await orchestrator.submit_instruction("Wait then click")
    orchestrator.mouse_executor._active_buttons.add("left")
    orchestrator.keyboard_executor._active_modifiers.add("ctrl")

    orchestrator.batch_queue.put(
        CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=3000,
                    reasoning_summary="Long wait",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=10, y=10),
                    reasoning_summary="Must not run",
                    intent_version=1,
                ),
            ],
        )
    )
    await asyncio.sleep(0.04)
    await orchestrator.emergency_stop("user_panic_hotkey")

    assert orchestrator.state.lifecycle_state == AgentLifecycleState.EMERGENCY_STOPPED
    assert orchestrator.emergency_controller.is_stopped is True
    assert "mouseUp:left" in released
    assert "keyUp:ctrl" in released

    # Subsequent start() blocked while emergency stop is active
    with pytest.raises(RuntimeError, match="emergency stop"):
        await orchestrator.start()

    events = []
    while True:
        ev = orchestrator.event_bus.get_nowait()
        if ev is None:
            break
        events.append(ev.event_type)
    assert EventType.EMERGENCY_STOP_TRIGGERED.value in events
