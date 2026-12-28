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


@pytest.mark.unit
async def test_inference_observability_audit_tokens_and_redaction(
    tmp_path: Any,
    sample_png_bytes: bytes,
) -> None:
    """INFERENCE_COMPLETED event and audit log capture status, tokens, and redacted text."""
    import json
    from dataclasses import dataclass

    from app.core.events import EventType
    from app.intelligence.commands import BatchStatus
    from app.monitoring.audit import AuditLogger
    from app.monitoring.logger import REDACTED_PLACEHOLDER
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    secret_key = "AIzaUnitTestSecretKey123456789012"
    audit_path = tmp_path / "infer_audit.jsonl"

    @dataclass
    class _Usage:
        prompt_token_count: int
        candidates_token_count: int
        total_token_count: int

    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key=secret_key,
        gemini_model="gemini-obs-test",
        ai_min_request_interval_seconds=0.0,
        frame_max_age_ms=5000,
    )

    # 1. Blocked response containing sensitive strings in explanation.
    class _BlockedSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            payload = {
                "status": "blocked",
                "explanation": (
                    f"Blocked window check password=MySecret123 key={secret_key} visible on screen"
                ),
                "commands": [],
            }
            return type(
                "_Resp",
                (),
                {"text": json.dumps(payload), "usage_metadata": _Usage(120, 18, 138)},
            )()

        def close(self) -> None:
            return None

    audit = AuditLogger(log_path=audit_path, enabled=True, secrets=settings.secret_values())
    orch = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        audit_logger=audit,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Pad"
            ),
        ),
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=_BlockedSDK,
        privacy_gate=orch.privacy_gate,
    )

    await orch.start()
    try:
        frame = ScreenFrame(
            frame_id=1,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=10.0,
            image_hash="obs-hash-1",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )
        await orch._handle_observed_frame(frame)
        await orch.submit_instruction("Type secret", source="cli")
        await asyncio.sleep(0.08)
    finally:
        await orch.stop()

    infer_events = []
    while (ev := orch.event_bus.get_nowait()) is not None:
        if ev.event_type == EventType.INFERENCE_COMPLETED.value:
            infer_events.append(ev)

    assert len(infer_events) == 1
    ev_payload = infer_events[0].payload
    assert ev_payload["status"] == BatchStatus.BLOCKED.value
    assert ev_payload["command_count"] == 0
    assert ev_payload["prompt_tokens"] == 120
    assert ev_payload["output_tokens"] == 18
    assert ev_payload["total_tokens"] == 138
    assert "MySecret123" not in ev_payload["explanation"]
    assert secret_key not in ev_payload["explanation"]
    assert REDACTED_PLACEHOLDER in ev_payload["explanation"]

    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    infer_records = [r for r in records if r["event_type"] == "inference_completed"]
    assert len(infer_records) == 1
    rec = infer_records[0]
    assert rec["session_id"] == audit.session_id
    assert rec["intent_version"] == 1
    assert rec["details"]["status"] == "blocked"
    assert rec["details"]["command_count"] == 0
    assert rec["details"]["prompt_tokens"] == 120
    assert rec["details"]["output_tokens"] == 18
    assert rec["details"]["total_tokens"] == 138
    assert "MySecret123" not in json.dumps(rec)
    assert secret_key not in json.dumps(rec)

    # 2. Missing/empty explanation on parsed CommandBatch is handled cleanly without crash.
    class _EmptyExplGemini:
        def __init__(self, res: Any) -> None:
            self._res = res

        async def infer_actions(self, **kwargs: Any) -> Any:
            del kwargs
            return self._res

        async def close(self) -> None:
            return None

    from app.intelligence.gemini import GeminiResponse

    empty_batch = CommandBatch(
        request_id="req-empty-expl",
        intent_version=1,
        status=BatchStatus.NO_OP,
        commands=[],
        explanation="",
    )
    audit_path_2 = tmp_path / "infer_audit_empty.jsonl"
    orch2 = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        audit_logger=AuditLogger(log_path=audit_path_2, enabled=True),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Pad"
            ),
        ),
    )
    orch2.gemini_client = _EmptyExplGemini(
        GeminiResponse(
            batch=empty_batch,
            prompt_tokens=None,
            output_tokens=None,
            total_tokens=None,
            model="gemini-obs-test",
            request_id="req-empty-expl",
            inference_latency_ms=10.0,
            preprocessing_latency_ms=1.0,
        )
    )
    await orch2.start()
    try:
        frame2 = ScreenFrame(
            frame_id=2,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=10.0,
            image_hash="obs-hash-2",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )
        await orch2._handle_observed_frame(frame2)
        await orch2.submit_instruction("Check status", source="cli")
        await asyncio.sleep(0.08)
    finally:
        await orch2.stop()

    empty_events = []
    while (ev := orch2.event_bus.get_nowait()) is not None:
        if ev.event_type == EventType.INFERENCE_COMPLETED.value:
            empty_events.append(ev)
    assert len(empty_events) == 1
    assert empty_events[0].payload["explanation"] == ""
    assert empty_events[0].payload["status"] == "no_op"


@pytest.mark.unit
async def test_unencoded_frame_recovery_minor_change_verification_and_repeated_session(
    tmp_path: Any,
) -> None:
    """Covers empty-byte frame defense, <2% change verification, budget/last_infer, and reset."""
    import json
    from dataclasses import dataclass

    import numpy as np
    from app.core.events import EventType
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate
    from app.perception.screen import ScreenObserver

    @dataclass
    class _Usage:
        prompt_token_count: int = 110
        candidates_token_count: int = 25
        total_token_count: int = 135

    visual_step = {"mode": "base"}

    class _DynamicMinorMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 320, "height": 180},
                {"left": 0, "top": 0, "width": 320, "height": 180},
            ]

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            arr = np.full((monitor["height"], monitor["width"], 4), 220, dtype=np.uint8)
            arr[:, :, 3] = 255
            if visual_step["mode"] == "minor_typed":
                # Small < 2% visual patch simulating typed characters in Notepad.
                arr[10:12, 10:20, :3] = 0
            return arr

        def close(self) -> None:
            return None

    sdk_requests: list[int] = []

    class _ReadyOneCallSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            sdk_requests.append(1)
            payload = {
                "status": "ready",
                "explanation": "Click visible target",
                "commands": [
                    {
                        "action": "click",
                        "coordinates": {"x": 100, "y": 90},
                        "reasoning_summary": "Click center",
                    }
                ],
            }
            return type(
                "_Resp",
                (),
                {"text": json.dumps(payload), "usage_metadata": _Usage()},
            )()

        def close(self) -> None:
            return None

    audit_path = tmp_path / "stabilized_audit.jsonl"
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyStabilizedTestKey1234567890",
        gemini_model="gemini-3.5-flash-lite",
        ai_max_calls_per_session=1,
        ai_min_request_interval_seconds=0.0,
        frame_max_age_ms=5000,
        screen_capture_fps=20,
        screen_change_threshold=2.0,
    )
    orch = Orchestrator(
        settings=settings,
        dry_run_execution=True,
        enable_screen_loop=True,
        audit_logger=AuditLogger(log_path=audit_path, enabled=True),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Untitled - Notepad"
            ),
        ),
    )
    orch.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orch.metrics,
        frame_buffer=orch.frame_buffer,
        mss_factory=lambda: _DynamicMinorMSS(),
        privacy_gate=orch.privacy_gate,
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=_ReadyOneCallSDK,
        privacy_gate=orch.privacy_gate,
    )

    await orch.start()
    try:
        # Frame 1 captured with encoded bytes; simulate a privacy clear followed by an UNCHANGED
        # empty-byte frame arriving while latest_screen_frame is None.
        await orch.screen_observer.initialize()
        f1 = await orch.screen_observer.capture_once(publish=False, force_encode=True)
        await orch._handle_observed_frame(f1)
        await orch.state.clear_screen_frame()
        f2_unchanged = await orch.screen_observer.capture_once(publish=False, force_encode=False)
        assert f2_unchanged.image_bytes == b""
        await orch._handle_observed_frame(f2_unchanged)
        # Empty-byte frame recovery ensures latest_screen_frame is encoded cleanly.
        recovered = orch.state.latest_screen_frame
        assert recovered is not None
        assert recovered.image_bytes != b""

        # Submit instruction and confirm inference + budget metadata.
        await orch.submit_instruction("Click visible target", source="cli")
        await asyncio.sleep(0.12)
        snap = orch.snapshot_metrics()
        assert len(sdk_requests) == 1
        assert snap["last_inference_status"] == "ready"
        assert snap["inference_stop_reason"] == "session_budget_exhausted"
        assert snap["inference_failure_reason"] is None

        # Simulate < 2% visual change (e.g. typing in Notepad) and confirm verify succeeds.
        prev_id = recovered.frame_id
        prev_hash = recovered.image_hash
        visual_step["mode"] = "minor_typed"
        changed, post_frame = await orch.verify_screen_change_since(
            previous_frame_id=prev_id,
            previous_image_hash=prev_hash,
            timeout_seconds=0.3,
        )
        assert changed is True
        assert post_frame is not None
        assert post_frame.image_hash != prev_hash
    finally:
        await orch.stop()

    # After stop(), stale frame/state must be cleared and audit diagnostics persisted.
    assert orch.state.latest_screen_frame is None
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    infer_evs = [e for e in events if e["event_type"] == EventType.INFERENCE_COMPLETED.value]
    assert len(infer_evs) == 1
    details = infer_evs[0]["details"]
    assert details["status"] == "ready"
    assert details["image_format"] == "jpeg"
    assert details["original_dimensions"] == "320x180"
    assert details["encoded_bytes"] > 0
    assert details["frame_age_ms"] >= 0.0


@pytest.mark.unit
async def test_post_completion_verification_states_and_timestamp_guards(
    tmp_path: Any,
    sample_png_bytes: bytes,
) -> None:
    """Covers tests 1-4, 10-11: stale/same-ts frame rejection, timeout, content mismatch."""
    import json

    from app.execution.results import VerificationStatus
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate, WindowTextObservation

    audit_path = tmp_path / "verify_audit.jsonl"
    settings = AppSettings(
        _env_file=None,
        audit_logging_enabled=True,
        audit_log_path=str(audit_path),
    )

    text_obs = WindowTextObservation(available=False, reason="unavailable")

    def _safe_window() -> ForegroundWindowInfo:
        return ForegroundWindowInfo(
            hwnd=123,
            pid=456,
            is_available=True,
            process_name="notepad.exe",
            title="Untitled - Notepad",
        )

    def _make_orch(text_fn: Any) -> Orchestrator:
        return Orchestrator(
            settings=settings,
            enable_screen_loop=False,
            audit_logger=AuditLogger(log_path=audit_path, enabled=True),
            privacy_gate=PrivacyGate(settings=settings, window_inspector=_safe_window),
            text_inspector=text_fn,
        )

    def _frame(fid: int, ts_mono: float, img_hash: str) -> ScreenFrame:
        return ScreenFrame(
            frame_id=fid,
            captured_at_monotonic=ts_mono,
            captured_at_ns=int(ts_mono * 1_000_000_000),
            width=640,
            height=360,
            monitor_index=1,
            change_score=5.0,
            image_hash=img_hash,
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )

    completion_ts = 500.0

    # 1. Cached pre-completion frame (captured BEFORE completion_ts) cannot pass verification.
    orch_1 = _make_orch(lambda: text_obs)
    await orch_1.state.update_screen_frame(_frame(110, completion_ts - 0.05, "changed-before"))
    res_1 = await orch_1.verify_action_outcome(
        previous_frame_id=1,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        timeout_seconds=0.06,
    )
    assert res_1.status == VerificationStatus.UNKNOWN
    assert res_1.is_verified is False
    orch_1.audit_logger.close()

    # 3. Frame captured at EXACT same timestamp (== completion_ts) is rejected -> UNKNOWN.
    orch_3 = _make_orch(lambda: text_obs)
    await orch_3.state.update_screen_frame(_frame(111, completion_ts, "changed-same-ts"))
    res_3 = await orch_3.verify_action_outcome(
        previous_frame_id=110,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        timeout_seconds=0.06,
    )
    assert res_3.status == VerificationStatus.UNKNOWN
    assert res_3.is_verified is False
    orch_3.audit_logger.close()

    # 4. Verification timeout with no new frame produces UNKNOWN.
    orch_4 = _make_orch(lambda: text_obs)
    res_4 = await orch_4.verify_action_outcome(
        previous_frame_id=110,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        timeout_seconds=0.06,
    )
    assert res_4.status == VerificationStatus.UNKNOWN
    assert res_4.screen_capture_wait_ms >= 0.0
    assert res_4.verification_ms >= res_4.screen_capture_wait_ms
    orch_4.audit_logger.close()

    # 2. Fresh post-completion frame -> SCREEN_CHANGED; TYPE still requires verified text.
    orch_2 = _make_orch(lambda: WindowTextObservation(available=False, reason="opaque_app"))
    await orch_2.state.update_screen_frame(_frame(112, completion_ts + 0.03, "post-typed-hash"))
    res_2 = await orch_2.verify_action_outcome(
        previous_frame_id=110,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        expected_typed_text="SKY PILOT LIVE TEST",
        timeout_seconds=0.08,
    )
    assert res_2.status == VerificationStatus.SCREEN_CHANGED
    assert res_2.screen_changed is True
    assert res_2.is_verified is False
    assert res_2.frame_id == 112
    orch_2.audit_logger.close()

    # 10. Content mismatch cannot produce CONTENT_VERIFIED even when screen changed.
    orch_10 = _make_orch(
        lambda: WindowTextObservation(
            available=True,
            text="something completely different",
            hwnd=123,
            control_class="Edit",
            reason="win32_control_text",
        )
    )
    await orch_10.state.update_screen_frame(_frame(113, completion_ts + 0.04, "post-mismatch-hash"))
    res_10 = await orch_10.verify_action_outcome(
        previous_frame_id=110,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        expected_typed_text="SKY PILOT LIVE TEST",
        timeout_seconds=0.08,
    )
    assert res_10.status == VerificationStatus.CONTENT_MISMATCH
    assert res_10.is_verified is False
    orch_10.record_outcome_verification(
        verified=res_10.is_verified,
        intent_version=1,
        frame_id=res_10.frame_id,
        verification_result=res_10,
    )
    orch_10.audit_logger.close()

    # 11. Content verified + verification metrics persisted safely in audit log.
    orch_11 = _make_orch(
        lambda: WindowTextObservation(
            available=True,
            text="Header SKY PILOT LIVE TEST footer",
            hwnd=123,
            control_class="Edit",
            reason="win32_control_text",
        )
    )
    await orch_11.state.update_screen_frame(_frame(114, completion_ts + 0.05, "post-ok-hash"))
    res_11 = await orch_11.verify_action_outcome(
        previous_frame_id=110,
        previous_image_hash="baseline-hash",
        min_captured_at_monotonic=completion_ts,
        expected_typed_text="SKY PILOT LIVE TEST",
        timeout_seconds=0.08,
    )
    assert res_11.status == VerificationStatus.CONTENT_VERIFIED
    assert res_11.is_verified is True
    orch_11.record_outcome_verification(
        verified=res_11.is_verified,
        intent_version=1,
        frame_id=res_11.frame_id,
        verification_result=res_11,
    )
    orch_11.audit_logger.close()

    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    verify_recs = [r for r in records if r["event_type"] == "outcome_verification"]
    assert len(verify_recs) == 2
    assert verify_recs[0]["outcome_verified"] is False
    assert verify_recs[0]["details"]["verification_status"] == "CONTENT_MISMATCH"
    assert verify_recs[1]["outcome_verified"] is True
    assert verify_recs[1]["details"]["verification_status"] == "CONTENT_VERIFIED"
    assert "verification_ms" in verify_recs[1]["details"]
    assert "screen_capture_wait_ms" in verify_recs[1]["details"]
    assert "SKY PILOT LIVE TEST" not in audit_path.read_text(encoding="utf-8")


@pytest.mark.unit
async def test_target_verification_contracts_c_d_e(
    tmp_path: Any,
    sample_png_bytes: bytes,
) -> None:
    """Tests C, D, E: Notepad verified success, unverified screen change, and wrong-app failure."""
    from app.core.config import ActionType
    from app.execution.controller import ExecutionController
    from app.execution.results import VerificationStatus
    from app.intelligence.commands import Coordinates
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate, WindowTextObservation

    audit_path = tmp_path / "verify_targets_cde.jsonl"
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
        audit_logging_enabled=True,
        audit_log_path=str(audit_path),
    )

    def _frame(fid: int, ts_mono: float, img_hash: str) -> ScreenFrame:
        return ScreenFrame(
            frame_id=fid,
            captured_at_monotonic=ts_mono,
            captured_at_ns=int(ts_mono * 1_000_000_000),
            width=1920,
            height=1080,
            monitor_index=1,
            change_score=5.0,
            image_hash=img_hash,
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )

    # Test C: Click IDE -> Notepad, TYPE runs in Notepad, and text checks CONTENT_VERIFIED.
    state_c = {"clicked": False, "typed": False}

    class _FakeGuiC:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            del x, y, button
            state_c["clicked"] = True

        def write(self, text: str) -> None:
            del text
            state_c["typed"] = True

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    ide_win = ForegroundWindowInfo(
        hwnd=111, pid=222, is_available=True, process_name="Antigravity IDE.exe", title="IDE"
    )
    notepad_win = ForegroundWindowInfo(
        hwnd=333, pid=444, is_available=True, process_name="notepad.exe", title="Untitled - Notepad"
    )
    ctrl_c = ExecutionController(
        settings=settings,
        backend_factory=lambda: _FakeGuiC(),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: notepad_win if state_c["clicked"] else ide_win,
        ),
        focus_inspector=lambda: notepad_win if state_c["clicked"] else ide_win,
        window_at_point_inspector=lambda _x, _y: notepad_win,
        audit_logger=AuditLogger(log_path=audit_path, enabled=True),
    )
    orch_c = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        execution_controller=ctrl_c,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: notepad_win if state_c["clicked"] else ide_win,
        ),
        text_inspector=lambda: WindowTextObservation(
            available=True,
            text="SKY PILOT TEST" if state_c["typed"] else "",
            hwnd=333,
            control_class="Edit",
            reason="win32_control_text",
            process_name="notepad.exe",
        ),
    )
    try:
        batch_c = CommandBatch(
            intent_version=1,
            source_image_dimensions=(1280, 720),
            original_screen_dimensions=(1920, 1080),
            expected_target_process="notepad.exe",
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=675, y=300),
                    reasoning_summary="Focus Notepad",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.TYPE,
                    text="SKY PILOT TEST",
                    reasoning_summary="Type phrase",
                    intent_version=1,
                ),
            ],
        )
        rep_c = await ctrl_c.execute_batch(
            batch_c, current_intent_version=1, screen_dimensions=(1920, 1080)
        )
        assert rep_c.executed_count == 2
        assert rep_c.results[0].mapped_x == 1012 and rep_c.results[0].mapped_y == 450
        await orch_c.state.update_screen_frame(
            _frame(50, (rep_c.final_executed_completed_at or time.perf_counter()) + 0.05, "new-h")
        )
        res_c = await orch_c.verify_action_outcome(
            previous_frame_id=49,
            previous_image_hash="old-h",
            min_captured_at_monotonic=rep_c.final_executed_completed_at,
            expected_typed_text="SKY PILOT TEST",
            expected_target_process="notepad.exe",
            timeout_seconds=0.05,
        )
        assert res_c.status == VerificationStatus.CONTENT_VERIFIED
        assert res_c.is_verified is True
        assert res_c.actual_target_process == "notepad.exe"
    finally:
        ctrl_c.close()
        orch_c.audit_logger.close()

    # Test D: Screen changes after TYPE, but accessible text verification is unavailable ->
    # outcome_verified MUST remain False!
    orch_d = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(settings=settings, window_inspector=lambda: notepad_win),
        text_inspector=lambda: WindowTextObservation(
            available=False,
            reason="accessible_text_control_unavailable",
            process_name="notepad.exe",
        ),
    )
    ts_d = 900.0
    await orch_d.state.update_screen_frame(_frame(60, ts_d + 0.05, "after-type"))
    res_d = await orch_d.verify_action_outcome(
        previous_frame_id=59,
        previous_image_hash="before-type",
        min_captured_at_monotonic=ts_d,
        expected_typed_text="SKY PILOT TEST",
        expected_target_process="notepad.exe",
        timeout_seconds=0.05,
    )
    assert res_d.status == VerificationStatus.SCREEN_CHANGED
    assert res_d.screen_changed is True
    assert res_d.is_verified is False
    orch_d.audit_logger.close()

    # Test E: Text appears in an incorrect application -> FAILED target_window_mismatch!
    orch_e = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(settings=settings, window_inspector=lambda: ide_win),
        text_inspector=lambda: WindowTextObservation(
            available=True,
            text="SKY PILOT TEST",
            hwnd=111,
            control_class="Edit",
            reason="win32_control_text",
            process_name="Antigravity IDE.exe",
        ),
    )
    await orch_e.state.update_screen_frame(_frame(70, ts_d + 0.05, "wrong-app-type"))
    res_e = await orch_e.verify_action_outcome(
        previous_frame_id=69,
        previous_image_hash="before-wrong",
        min_captured_at_monotonic=ts_d,
        expected_typed_text="SKY PILOT TEST",
        expected_target_process="notepad.exe",
        timeout_seconds=0.05,
    )
    assert res_e.status == VerificationStatus.FAILED
    assert res_e.reason == "target_window_mismatch"
    assert res_e.is_verified is False
    assert res_e.actual_target_process == "Antigravity IDE.exe"
    orch_e.audit_logger.close()


@pytest.mark.unit
async def test_gemini_api_failure_writes_sanitized_audit_event_once(
    tmp_path: Any,
    sample_png_bytes: bytes,
) -> None:
    """GeminiApiError writes a single redacted inference_failed audit record and latches budget."""
    import json

    from app.intelligence.gemini import GeminiClient
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    secret = "AIzaSyFailAuditSecretMustRedact123456"
    audit_path = tmp_path / "infer_fail_audit.jsonl"
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key=secret,
        gemini_model="gemini-3.5-flash-lite",
        ai_max_calls_per_session=1,
        ai_max_retries=0,
        ai_min_request_interval_seconds=0.0,
        audit_logging_enabled=True,
        audit_log_path=str(audit_path),
    )

    class _Error404(Exception):
        code = 404

    class _FailingModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            raise _Error404(
                f"404 NOT_FOUND. x-goog-api-key={secret} "
                "Authorization: Bearer tok123 Requested entity was not found."
            )

    class _FailingSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": _FailingModels()})()

        def close(self) -> None:
            return None

    orch = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        audit_logger=AuditLogger(log_path=audit_path, enabled=True, secrets=(secret,)),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                hwnd=1, pid=2, is_available=True, process_name="notepad.exe", title="Notepad"
            ),
        ),
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=lambda k, t: _FailingSDK(k, t),
    )
    try:
        await orch.start()
        frame = ScreenFrame(
            frame_id=1,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=100.0,
            image_hash="fail-audit-frame",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
            privacy_reason="safe",
        )
        await orch._handle_observed_frame(frame)
        await orch.submit_instruction("Launch Chrome")
        for _ in range(40):
            if orch.inference_budget_exhausted:
                break
            await asyncio.sleep(0.02)

        assert orch.inference_budget_exhausted is True
        # Follow-up intent does not re-call Gemini or emit duplicate failure audit entries.
        await orch.submit_instruction("Second intent")
        await asyncio.sleep(0.05)
    finally:
        await orch.stop()

    raw_text = audit_path.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "tok123" not in raw_text

    records = [json.loads(line) for line in raw_text.splitlines()]
    failed_events = [r for r in records if r["event_type"] == "inference_failed"]
    assert len(failed_events) == 1
    ev = failed_events[0]
    assert ev["timestamp_utc"]
    assert ev["session_id"] == orch.audit_logger.session_id
    assert ev["intent_version"] == 1
    details = ev["details"]
    assert details["request_id"]
    assert details["session_id"] == orch.audit_logger.session_id
    assert details["model"] == "gemini-3.5-flash-lite"
    assert details["status_code"] == 404
    assert details["error_category"] == "invalid_request"
    assert "404 NOT_FOUND" in details["error_description"]
    assert len(details["error_description"]) <= 320
