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


@pytest.mark.unit
async def test_session_budget_exhaustion_after_503_is_terminal_without_warning_spam(
    caplog: Any,
    sample_png_bytes: bytes,
) -> None:
    """503 on 1/1 budget terminates session inference once, blocks new intents, resets cleanly."""
    import json
    import logging

    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyBudget503TestSecret1234567890",
        gemini_model="gemini-budget-test",
        ai_max_calls_per_session=1,
        ai_max_retries=0,
        ai_min_request_interval_seconds=0.0,
        frame_max_age_ms=5000,
    )

    class _Overload503Error(RuntimeError):
        code = 503

    def _make_frame(fid: int, img_hash: str) -> ScreenFrame:
        return ScreenFrame(
            frame_id=fid,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=10.0,
            image_hash=img_hash,
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )

    sdk_calls_session1 = 0

    class _SDK503:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_calls_session1
            del kwargs
            sdk_calls_session1 += 1
            raise _Overload503Error("503 UNAVAILABLE: temporary overload")

        def close(self) -> None:
            return None

    logger = logging.getLogger("test.orchestrator.budget503")
    caplog.set_level(logging.WARNING, logger="test.orchestrator.budget503")

    orch = Orchestrator(
        settings=settings,
        logger=logger,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        logger=logger,
        client_factory=_SDK503,
        privacy_gate=orch.privacy_gate,
    )

    await orch.start()
    try:
        await orch._handle_observed_frame(_make_frame(1, "hash-1"))
        await orch.submit_instruction("Type Hello 1", source="voice")
        await asyncio.sleep(0.08)

        assert sdk_calls_session1 == 1
        assert orch.budget_limiter.is_session_budget_exhausted is True
        assert orch.inference_budget_exhausted is True

        # Subsequent voice intents and screen updates must NOT call Gemini or spam warnings.
        await orch._handle_observed_frame(_make_frame(2, "hash-2"))
        await orch.submit_instruction("Type Hello 2", source="voice")
        await orch._handle_observed_frame(_make_frame(3, "hash-3"))
        await orch.submit_instruction("Type Hello 3", source="voice")
        await asyncio.sleep(0.08)

        assert sdk_calls_session1 == 1
        assert orch.state.intent_version == 3
        assert orch.inference_queue.qsize() == 0
        assert orch.metrics.get_counter("ai_session_budget_exhausted") == 1
        assert orch.metrics.get_counter("ai_requests_blocked_budget") == 0

        summary = orch.snapshot_metrics()
        assert summary["inference_budget_exhausted"] is True
        assert summary["inference_stop_reason"] == "session_budget_exhausted"
        assert summary["session_calls"] == 1
        assert summary["session_budget_limit"] == 1
        assert summary["inference_failure_reason"] is not None
        assert "503" in summary["inference_failure_reason"]

        exhausted_warnings = [
            rec.getMessage()
            for rec in caplog.records
            if "budget exhausted" in rec.getMessage().lower()
        ]
        assert len(exhausted_warnings) == 1
        assert not any(
            "INFER error handled safely" in r.getMessage() and "budget" in r.getMessage()
            for r in caplog.records
        )
    finally:
        await orch.stop()

    # Verify a new Orchestrator session starts with a fresh budget and can succeed cleanly.
    sdk_calls_session2 = 0

    class _SDKSuccess:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_calls_session2
            del kwargs
            sdk_calls_session2 += 1
            return type(
                "_Resp",
                (),
                {
                    "text": json.dumps(
                        {
                            "status": "no_op",
                            "explanation": "Fresh session succeeded.",
                            "commands": [],
                        }
                    ),
                    "parsed": None,
                    "usage_metadata": None,
                },
            )()

        def close(self) -> None:
            return None

    orch2 = Orchestrator(
        settings=settings,
        logger=logger,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
    )
    orch2.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch2.budget_limiter,
        intent_manager=orch2.intent_manager,
        metrics=orch2.metrics,
        logger=logger,
        client_factory=_SDKSuccess,
        privacy_gate=orch2.privacy_gate,
    )

    await orch2.start()
    try:
        assert orch2.inference_budget_exhausted is False
        assert orch2.budget_limiter.remaining_session_calls() == 1
        await orch2._handle_observed_frame(_make_frame(1, "hash-fresh"))
        await orch2.submit_instruction("Fresh session intent", source="voice")
        await asyncio.sleep(0.08)

        assert sdk_calls_session2 == 1
        assert orch2.budget_limiter.session_calls == 1
        assert orch2.inference_failure_reason is None
    finally:
        await orch2.stop()


@pytest.mark.unit
async def test_orchestrator_distinguishes_confirmation_cancel_vs_emergency_hotkey() -> None:
    """Confirm cancel stays CANCELLED/not-uncertain; hotkey enters EMERGENCY_STOPPED."""
    import json
    from pathlib import Path

    from app.core.events import EventType
    from app.execution.emergency import EmergencyStopController
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=True,
        execution_pause_seconds=0.0,
    )
    awaiting_confirm = asyncio.Event()
    gui_actions: list[str] = []

    class _NoTouchGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, **kwargs: Any) -> None:
            gui_actions.append("click")

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    async def _blocking_confirm(cmd: ComputerCommand) -> bool:
        del cmd
        awaiting_confirm.set()
        await asyncio.sleep(5.0)
        return True

    # Scenario 1: Shutdown during AWAITING_CONFIRMATION -> CANCELLED cleanly (0 clicks)
    audit_path_1 = Path(settings.audit_log_path).parent / "audit_confirm_cancel.jsonl"
    orch = Orchestrator(
        settings=settings,
        confirmation_handler=_blocking_confirm,
        enable_screen_loop=False,
        audit_logger=AuditLogger(log_path=audit_path_1, enabled=True),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Pad"
            ),
        ),
    )
    orch.execution_controller.mouse_executor._backend_factory = lambda: _NoTouchGui()

    await orch.start()
    await orch.state.set_screen_dimensions(1920, 1080)
    await orch.submit_instruction("Click safely")
    orch.batch_queue.put(
        CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=100, y=100),
                    reasoning_summary="Needs confirmation",
                    intent_version=1,
                )
            ],
        )
    )
    await asyncio.wait_for(awaiting_confirm.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    await orch.stop()

    assert gui_actions == []
    assert orch.execution_uncertain_in_flight is False
    assert orch.state.lifecycle_state == AgentLifecycleState.STOPPED
    snap1 = orch.snapshot_metrics()
    assert snap1["emergency_stopped"] is False
    assert snap1["worker_completed"] is True
    audit_events_1 = [
        json.loads(line) for line in audit_path_1.read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        e["event_type"] == "execution_cancelled" and e["uncertain"] is False for e in audit_events_1
    )

    # Scenario 2: Raw Win32 hotkey trigger_sync() -> lifecycle EMERGENCY_STOPPED & distinct reason
    awaiting_confirm_2 = asyncio.Event()

    async def _blocking_confirm_2(cmd: ComputerCommand) -> bool:
        del cmd
        awaiting_confirm_2.set()
        await asyncio.sleep(5.0)
        return True

    emg = EmergencyStopController()
    audit_path_2 = Path(settings.audit_log_path).parent / "audit_hotkey_stop.jsonl"
    orch2 = Orchestrator(
        settings=settings,
        confirmation_handler=_blocking_confirm_2,
        emergency_controller=emg,
        enable_screen_loop=False,
        audit_logger=AuditLogger(log_path=audit_path_2, enabled=True),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Pad"
            ),
        ),
    )
    orch2.execution_controller.mouse_executor._backend_factory = lambda: _NoTouchGui()

    await orch2.start()
    await orch2.state.set_screen_dimensions(1920, 1080)
    await orch2.submit_instruction("Click safely")
    orch2.batch_queue.put(
        CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=100, y=100),
                    reasoning_summary="Needs confirmation",
                    intent_version=1,
                )
            ],
        )
    )
    await asyncio.wait_for(awaiting_confirm_2.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    emg.trigger_sync("hotkey:ctrl+alt+shift+escape")
    await asyncio.sleep(0.05)
    await orch2.stop()

    assert gui_actions == []
    assert orch2.state.lifecycle_state == AgentLifecycleState.EMERGENCY_STOPPED
    snap2 = orch2.snapshot_metrics()
    assert snap2["emergency_stopped"] is True
    assert snap2["emergency_reason"] == "hotkey:ctrl+alt+shift+escape"
    assert snap2["execution_uncertain_in_flight"] is False
    seen_types = []
    while (ev := orch2.event_bus.get_nowait()) is not None:
        seen_types.append(ev.event_type)
    assert EventType.EMERGENCY_STOP_TRIGGERED.value in seen_types
