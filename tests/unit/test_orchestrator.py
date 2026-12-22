"""Unit tests for Orchestrator lifecycle, isolation, defaults, and worker cancellation."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np
import pytest

from app.core.config import ActionType, AppSettings
from app.core.events import ChangeLevel, ScreenFrame
from app.core.orchestrator import Orchestrator
from app.core.state import AgentLifecycleState
from app.execution.controller import ExecutionController
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates
from app.intelligence.gemini import GeminiClient
from app.perception.audio import AudioCaptureError, AudioObserver
from app.perception.screen import ScreenCaptureError, ScreenObserver


class _IdleFakeMSS:
    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 320, "height": 180},
            {"left": 0, "top": 0, "width": 320, "height": 180},
        ]
        self.closed = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        arr = np.full((monitor["height"], monitor["width"], 4), 100, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        self.closed = True


@pytest.mark.unit
async def test_safe_defaults_never_init_gemini_mic_or_desktop_input() -> None:
    """Verify AI_ENABLED=false, AUDIO_ENABLED=false, EXECUTION_ENABLED=false stay inert."""
    settings = AppSettings(_env_file=None)
    sdk_called = False
    mic_called = False
    gui_called = False

    def _fail_sdk(*args: Any) -> Any:
        nonlocal sdk_called
        sdk_called = True
        raise AssertionError("Gemini SDK must not initialize when AI_ENABLED=false")

    def _fail_stream(**kwargs: Any) -> Any:
        nonlocal mic_called
        mic_called = True
        raise AssertionError("Microphone stream must not open when AUDIO_ENABLED=false")

    def _fail_gui() -> Any:
        nonlocal gui_called
        gui_called = True
        raise AssertionError("PyAutoGUI must not be invoked when EXECUTION_ENABLED=false")

    orchestrator = Orchestrator(
        settings=settings,
        screen_observer=ScreenObserver(settings=settings, mss_factory=_IdleFakeMSS),
        audio_observer=AudioObserver(settings=settings, stream_factory=_fail_stream),
        gemini_client=GeminiClient(
            settings=settings,
            budget_limiter=None,  # type: ignore[arg-type]
            client_factory=_fail_sdk,
        ),
    )
    orchestrator.gemini_client.budget_limiter = orchestrator.budget_limiter
    orchestrator.execution_controller.mouse_executor._backend_factory = _fail_gui
    orchestrator.execution_controller.keyboard_executor._backend_factory = _fail_gui

    await orchestrator.start()
    await orchestrator.submit_instruction("Open Notepad")
    orchestrator.command_queue.put_nowait(
        ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=10, y=10),
            reasoning_summary="Should be rejected by execution_disabled",
            intent_version=1,
        )
    )
    await asyncio.sleep(0.08)
    await orchestrator.stop()

    assert sdk_called is False
    assert mic_called is False
    assert gui_called is False
    assert orchestrator.gemini_client.is_initialized is False
    assert orchestrator.audio_observer.is_active is False
    assert orchestrator.metrics.get_counter("ai_requests_blocked_disabled") >= 1
    assert orchestrator.metrics.get_counter("actions_rejected") >= 1


@pytest.mark.unit
async def test_duplicate_start_blocked_and_partial_startup_cleans_up() -> None:
    """Verify duplicate start() raises and partial startup failures clean up."""
    settings = AppSettings(_env_file=None)
    orchestrator = Orchestrator(
        settings=settings,
        screen_observer=ScreenObserver(settings=settings, mss_factory=_IdleFakeMSS),
    )
    await orchestrator.start()
    assert orchestrator.is_running is True
    with pytest.raises(RuntimeError, match="already running"):
        await orchestrator.start()
    await orchestrator.stop()
    assert orchestrator.is_running is False

    # Simulate partial failure during start_hotkey_monitor()
    failing_orch = Orchestrator(
        settings=settings,
        screen_observer=ScreenObserver(settings=settings, mss_factory=_IdleFakeMSS),
        enable_hotkey_monitor=True,
    )

    def _boom() -> None:
        raise RuntimeError("hotkey hook failed")

    failing_orch.emergency_controller.start_hotkey_monitor = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="hotkey hook failed"):
        await failing_orch.start()
    assert failing_orch.is_running is False
    assert failing_orch._tasks == {}


@pytest.mark.unit
async def test_instruction_before_first_frame_waits_then_infers_when_frame_arrives(
    sample_png_bytes: bytes,
) -> None:
    """Verify instruction submitted before frame 1 is preserved until screen frame arrives."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyUnitTestSecretValue1234567890",
        gemini_model="gemini-test",
        ai_min_request_interval_seconds=0.0,
        frame_max_age_ms=5000,
    )
    orchestrator = Orchestrator(settings=settings, enable_screen_loop=False)
    calls: list[tuple[int, int]] = []

    async def _fake_infer(*, frame: ScreenFrame, intent: Any, context: Any = None) -> Any:
        del context
        calls.append((intent.version, frame.frame_id))
        from app.intelligence.commands import BatchStatus
        from app.intelligence.gemini import GeminiResponse

        return GeminiResponse(
            batch=CommandBatch(
                intent_version=intent.version,
                status=BatchStatus.NO_OP,
                commands=[],
                explanation="Observed frame",
            )
        )

    orchestrator.gemini_client.infer_actions = _fake_infer  # type: ignore[method-assign]

    await orchestrator.start()
    try:
        await orchestrator.submit_instruction("Click submit")
        await asyncio.sleep(0.05)
        # No screen frame yet -> waiting cleanly, zero Gemini calls so far
        assert calls == []

        frame = ScreenFrame(
            frame_id=1,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=1920,
            height=1080,
            monitor_index=1,
            change_score=100.0,
            image_hash="first-frame",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
        )
        await orchestrator._handle_observed_frame(frame)
        await asyncio.sleep(0.05)
        assert calls == [(1, 1)]
    finally:
        await orchestrator.stop()


@pytest.mark.unit
async def test_loop_error_isolation_keeps_orchestrator_alive(
    sample_png_bytes: bytes,
) -> None:
    """Verify recoverable screen, audio, and Gemini errors do not crash peer loops."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        audio_enabled=True,
        gemini_api_key="AIzaSyErrorIsolationSecret1234567890",
        gemini_model="gemini-test",
        ai_min_request_interval_seconds=0.0,
    )

    class _FlakyScreenObserver(ScreenObserver):
        def __init__(self) -> None:
            super().__init__(settings=settings, mss_factory=_IdleFakeMSS)
            self.attempts = 0

        async def run(self, **kwargs: Any) -> Any:
            self.attempts += 1
            if self.attempts == 1:
                raise ScreenCaptureError("transient GDI glitch")
            stop_ev = kwargs["stop_event"]
            await stop_ev.wait()
            return self.get_stats()

    class _FailingAudioObserver(AudioObserver):
        async def run(self, **kwargs: Any) -> Any:
            del kwargs
            raise AudioCaptureError("microphone unplugged")

    async def _failing_infer(**kwargs: Any) -> Any:
        del kwargs
        from app.intelligence.gemini import GeminiApiError, GeminiErrorCategory

        raise GeminiApiError("503 unavailable", category=GeminiErrorCategory.TRANSIENT)

    flaky_screen = _FlakyScreenObserver()
    orchestrator = Orchestrator(
        settings=settings,
        screen_observer=flaky_screen,
        audio_observer=_FailingAudioObserver(settings=settings, allow_activation=True),
    )
    orchestrator.gemini_client.infer_actions = _failing_infer  # type: ignore[method-assign]

    await orchestrator.start()
    try:
        await orchestrator.submit_instruction("Try action")
        await orchestrator._handle_observed_frame(
            ScreenFrame(
                frame_id=1,
                captured_at_monotonic=time.perf_counter(),
                captured_at_ns=time.perf_counter_ns(),
                width=1920,
                height=1080,
                monitor_index=1,
                change_score=100.0,
                image_hash="f1",
                image_bytes=sample_png_bytes,
                change_level=ChangeLevel.SIGNIFICANT,
            )
        )
        await asyncio.sleep(0.35)
        assert orchestrator.is_running is True
        assert flaky_screen.attempts >= 2
        assert orchestrator.metrics.get_counter("loop_failures") >= 3
        assert orchestrator.metrics.get_counter("observe_loop_restarts") >= 1
    finally:
        await orchestrator.stop()


@pytest.mark.unit
async def test_execute_cancellation_while_worker_in_flight_marks_uncertain_and_releases() -> None:
    """Verify cancelling EXECUTE during an in-flight worker call triggers input release."""
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )
    worker_started = asyncio.Event()
    release_events: list[str] = []

    class _BlockingGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, **kwargs: Any) -> None:
            del kwargs
            time.sleep(0.15)

        def mouseUp(self, button: str = "left") -> None:
            release_events.append(f"mouseUp:{button}")

        def keyUp(self, key: str) -> None:
            release_events.append(f"keyUp:{key}")

    ctrl = ExecutionController(settings=settings, backend_factory=lambda: _BlockingGui())
    orchestrator = Orchestrator(
        settings=settings,
        execution_controller=ctrl,
        enable_screen_loop=False,
    )

    orig_execute_batch = ctrl.execute_batch

    async def _wrapped_execute_batch(*args: Any, **kwargs: Any) -> Any:
        worker_started.set()
        return await orig_execute_batch(*args, **kwargs)

    ctrl.execute_batch = _wrapped_execute_batch  # type: ignore[method-assign]

    await orchestrator.start()
    await orchestrator.state.set_screen_dimensions(1920, 1080)
    await orchestrator.submit_instruction("Click slowly")
    orchestrator.batch_queue.put(
        CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=50, y=50),
                    reasoning_summary="Slow click",
                    intent_version=1,
                )
            ],
        )
    )

    await asyncio.wait_for(worker_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    orchestrator.mouse_executor._active_buttons.add("left")
    orchestrator._tasks[next(k for k in orchestrator._tasks if k.value == "EXECUTE")].cancel()
    await asyncio.sleep(0.02)
    assert orchestrator.execution_uncertain_in_flight is True
    assert "mouseUp:left" in release_events

    await orchestrator.stop()
    assert orchestrator.state.lifecycle_state == AgentLifecycleState.STOPPED
