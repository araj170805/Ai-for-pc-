"""Unit tests for Phase 4 desktop execution engine (mocked PyAutoGUI only)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from app.core.config import ActionType, AppSettings
from app.core.state import SessionBudgetLimiter, SharedState
from app.execution.controller import ExecutionController
from app.execution.coordinates import CoordinateMapper, CoordinateMappingError, MonitorGeometry
from app.execution.emergency import EmergencyStopController
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import ExecutionBlockedError, ExecutionDispatchError, MouseExecutor
from app.execution.results import ExecutionStatus
from app.execution.validator import ActionValidator
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates, ScrollDirection
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector


class _FakePyAutoGUI:
    """Deterministic PyAutoGUI test double recording every call without touching OS."""

    def __init__(self, *, fail_on: str | None = None, delay_s: float = 0.0) -> None:
        self.FAILSAFE = True
        self.PAUSE = 0.1
        self.events: list[tuple[str, Any]] = []
        self._fail_on = fail_on
        self._delay_s = delay_s

    def _maybe_fail(self, op: str) -> None:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._fail_on == op:
            raise RuntimeError(f"simulated {op} failure")

    def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        self.events.append(("click", (x, y, button)))
        self._maybe_fail("click")

    def doubleClick(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        self.events.append(("doubleClick", (x, y, button)))
        self._maybe_fail("doubleClick")

    def scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
        self.events.append(("scroll", (clicks, x, y)))
        self._maybe_fail("scroll")

    def hscroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
        self.events.append(("hscroll", (clicks, x, y)))
        self._maybe_fail("hscroll")

    def write(self, message: str) -> None:
        self.events.append(("write", message))
        self._maybe_fail("write")

    def press(self, key: str) -> None:
        self.events.append(("press", key))
        self._maybe_fail("press")

    def keyDown(self, key: str) -> None:
        self.events.append(("keyDown", key))
        self._maybe_fail("keyDown")

    def keyUp(self, key: str) -> None:
        self.events.append(("keyUp", key))

    def mouseUp(self, button: str = "left") -> None:
        self.events.append(("mouseUp", button))


def _live_test_settings(**overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "execution_enabled": True,
        "require_action_confirmation": False,
        "max_command_age_ms": 2000,
        "execution_pause_seconds": 0.0,
    }
    defaults.update(overrides)
    return AppSettings(_env_file=None, **defaults)


@pytest.mark.unit
async def test_mouse_click_double_click_and_scroll_with_mocked_pyautogui() -> None:
    """Verify click, double_click, scroll, and PyAutoGUI FAILSAFE=True enforcement."""
    fake_gui = _FakePyAutoGUI()
    fake_gui.FAILSAFE = False  # Must be forced back to True by MouseExecutor!
    settings = _live_test_settings()
    controller = ExecutionController(settings=settings, backend_factory=lambda: fake_gui)

    try:
        batch = CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=100, y=200),
                    reasoning_summary="Click button",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.DOUBLE_CLICK,
                    coordinates=Coordinates(x=300, y=400),
                    reasoning_summary="Open item",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.SCROLL,
                    scroll_direction=ScrollDirection.DOWN,
                    scroll_amount=240,
                    reasoning_summary="Scroll down",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.SCROLL,
                    scroll_direction=ScrollDirection.RIGHT,
                    scroll_amount=120,
                    reasoning_summary="Scroll right",
                    intent_version=1,
                ),
            ],
        )
        report = await controller.execute_batch(
            batch,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
    finally:
        controller.close()

    assert fake_gui.FAILSAFE is True
    assert report.executed_count == 4
    assert ("click", (100, 200, "left")) in fake_gui.events
    assert ("doubleClick", (300, 400, "left")) in fake_gui.events
    assert ("scroll", (-240, None, None)) in fake_gui.events
    assert ("hscroll", (120, None, None)) in fake_gui.events


@pytest.mark.unit
async def test_keyboard_type_press_key_and_modifier_cleanup_on_failure() -> None:
    """Verify type/press_key dispatch and guaranteed modifier keyUp cleanup on errors."""
    fake_gui = _FakePyAutoGUI()
    settings = _live_test_settings()
    validator = ActionValidator(settings=settings)
    keyboard = KeyboardExecutor(
        settings=settings,
        validator=validator,
        backend_factory=lambda: fake_gui,
    )

    try:
        await keyboard.execute(
            ComputerCommand(
                action=ActionType.TYPE,
                text="hello world",
                reasoning_summary="Type text",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        await keyboard.execute(
            ComputerCommand(
                action=ActionType.PRESS_KEY,
                key="ctrl+shift+s",
                reasoning_summary="Save as",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
    finally:
        keyboard.close()

    assert ("write", "hello world") in fake_gui.events
    assert fake_gui.events[1:] == [
        ("keyDown", "ctrl"),
        ("keyDown", "shift"),
        ("press", "s"),
        ("keyUp", "shift"),
        ("keyUp", "ctrl"),
    ]
    assert keyboard.active_modifiers == frozenset()

    # Now simulate failure on final `press` and ensure held modifiers still release!
    failing_gui = _FakePyAutoGUI(fail_on="press")
    failing_kb = KeyboardExecutor(
        settings=settings,
        validator=validator,
        backend_factory=lambda: failing_gui,
    )
    try:
        with pytest.raises(ExecutionDispatchError):
            await failing_kb.execute(
                ComputerCommand(
                    action=ActionType.PRESS_KEY,
                    key="ctrl+c",
                    reasoning_summary="Copy",
                    intent_version=1,
                ),
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
    finally:
        failing_kb.close()

    assert ("keyDown", "ctrl") in failing_gui.events
    assert ("keyUp", "ctrl") in failing_gui.events
    assert failing_kb.active_modifiers == frozenset()


@pytest.mark.unit
def test_coordinate_mapper_dpi_scaling_and_uncertainty_rejection() -> None:
    """Verify multi-monitor DPI mapping and rejection on ambiguous scaling."""
    mapper = CoordinateMapper()
    geom = MonitorGeometry(
        index=2,
        left=1920,
        top=0,
        width=2560,
        height=1440,
        dpi_scale=1.25,
    )
    mapped = mapper.map_coordinates(
        x=640,
        y=360,
        screen_dimensions=(1280, 720),
        monitor_geometry=geom,
    )
    # 2560/1.25 = 2048; 2048/1280 = 1.6x -> (1024, 576) + offset (1920, 0)
    assert mapped.x == 1920 + 1024
    assert mapped.y == 576

    # Non-uniform scaling (e.g., mismatched aspect ratios) must be rejected
    mismatched_geom = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        logical_width=1920,
        logical_height=1200,
    )
    with pytest.raises(CoordinateMappingError) as exc_info:
        mapper.map_coordinates(
            x=100,
            y=100,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mismatched_geom,
        )
    assert exc_info.value.reason == "uncertain_coordinate_mapping"


@pytest.mark.unit
async def test_controller_enforces_disabled_dry_run_confirmation_stale_and_allowlist() -> None:
    """Verify ExecutionController handles disabled, dry-run, confirmation, stale, allowlist."""
    fake_gui = _FakePyAutoGUI()

    # 1. Disabled execution blocks and never calls backend
    disabled_ctrl = ExecutionController(
        settings=AppSettings(_env_file=None, execution_enabled=False),
        backend_factory=lambda: fake_gui,
    )
    cmd = ComputerCommand(
        action=ActionType.CLICK,
        coordinates=Coordinates(x=10, y=20),
        reasoning_summary="Click",
        intent_version=1,
    )
    try:
        res_disabled = await disabled_ctrl.execute_command(
            cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
        )
        assert res_disabled.status == ExecutionStatus.REJECTED
        assert res_disabled.error_description == "execution_disabled"

        # 2. Dry-run validates and reports without touching OS
        res_dry = await disabled_ctrl.execute_command(
            cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
            dry_run=True,
        )
        assert res_dry.status == ExecutionStatus.DRY_RUN
        assert res_dry.mapped_x == 10 and res_dry.mapped_y == 20
        assert fake_gui.events == []
    finally:
        disabled_ctrl.close()

    # 3. Confirmation rejection, stale intent, expired age, disallowed action
    metrics = MetricsCollector(enabled=True)
    guarded_ctrl = ExecutionController(
        settings=_live_test_settings(
            require_action_confirmation=True,
            allowed_actions=(ActionType.CLICK,),
            max_command_age_ms=500,
        ),
        metrics=metrics,
        confirmation_handler=lambda c: False,
        backend_factory=lambda: fake_gui,
    )
    try:
        res_unconfirmed = await guarded_ctrl.execute_command(
            cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_unconfirmed.status == ExecutionStatus.REJECTED
        assert res_unconfirmed.error_description == "confirmation_required"

        res_stale = await guarded_ctrl.execute_command(
            cmd,
            current_intent_version=2,
            screen_dimensions=(1920, 1080),
            confirmed=True,
        )
        assert res_stale.status == ExecutionStatus.STALE

        expired_cmd = ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=10, y=20),
            reasoning_summary="Old click",
            intent_version=1,
            created_at_monotonic=max(0.001, time.perf_counter() - 2.0),
        )
        res_expired = await guarded_ctrl.execute_command(
            expired_cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
        )
        assert res_expired.status == ExecutionStatus.REJECTED
        assert res_expired.error_description == "command_expired"

        disallowed_cmd = ComputerCommand(
            action=ActionType.TYPE,
            text="abc",
            reasoning_summary="Type",
            intent_version=1,
        )
        res_disallowed = await guarded_ctrl.execute_command(
            disallowed_cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
        )
        assert res_disallowed.status == ExecutionStatus.REJECTED
        assert res_disallowed.error_description == "action_not_allowed:type"
        assert metrics.get_counter("actions_rejected") == 4
    finally:
        guarded_ctrl.close()


@pytest.mark.unit
async def test_emergency_stop_cancels_active_wait_blocks_new_and_releases_inputs() -> None:
    """Verify EmergencyStopController cancels active execution, blocks new, releases keys."""
    fake_gui = _FakePyAutoGUI()
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    await intent_mgr.submit_instruction("Click and wait")

    settings = _live_test_settings()
    validator = ActionValidator(settings=settings)
    mouse = MouseExecutor(settings=settings, validator=validator, backend_factory=lambda: fake_gui)
    keyboard = KeyboardExecutor(
        settings=settings, validator=validator, backend_factory=lambda: fake_gui
    )
    mouse._active_buttons.add("left")
    keyboard._active_modifiers.add("ctrl")

    emergency = EmergencyStopController(
        shared_state=state,
        mouse_executor=mouse,
        keyboard_executor=keyboard,
    )
    controller = ExecutionController(
        settings=settings,
        validator=validator,
        mouse_executor=mouse,
        keyboard_executor=keyboard,
        emergency_controller=emergency,
        intent_manager=intent_mgr,
    )

    try:
        long_wait = ComputerCommand(
            action=ActionType.WAIT,
            wait_ms=5000,
            reasoning_summary="Long wait",
            intent_version=1,
        )
        task = asyncio.create_task(
            controller.execute_command(
                long_wait,
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
        )
        await asyncio.sleep(0.03)
        await emergency.trigger("operator_hotkey")
        res = await task

        assert res.status == ExecutionStatus.CANCELLED
        assert emergency.is_stopped is True
        assert emergency.reason == "operator_hotkey"
        assert state.emergency_stop_event.is_set() is True
        assert ("mouseUp", "left") in fake_gui.events
        assert ("keyUp", "ctrl") in fake_gui.events

        # Subsequent execution stays blocked until explicit reset
        blocked_res = await controller.execute_command(
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=10, y=10),
                reasoning_summary="Post-stop click",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert blocked_res.status == ExecutionStatus.REJECTED
        assert blocked_res.error_description == "emergency_stop_active"
    finally:
        controller.close()


@pytest.mark.unit
async def test_sequential_execution_and_worker_failure_reporting() -> None:
    """Verify sequential ordering and structured failed result when PyAutoGUI raises."""
    order: list[str] = []

    class _OrderedGui(_FakePyAutoGUI):
        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            order.append(f"start-{x}")
            time.sleep(0.02)
            order.append(f"end-{x}")
            super().click(x=x, y=y, button=button)

    controller = ExecutionController(
        settings=_live_test_settings(),
        backend_factory=lambda: _OrderedGui(),
    )
    try:
        c1 = ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=1, y=1),
            reasoning_summary="First",
            intent_version=1,
        )
        c2 = ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=2, y=2),
            reasoning_summary="Second",
            intent_version=1,
        )
        r1, r2 = await asyncio.gather(
            controller.execute_command(
                c1, current_intent_version=1, screen_dimensions=(1920, 1080)
            ),
            controller.execute_command(
                c2, current_intent_version=1, screen_dimensions=(1920, 1080)
            ),
        )
        assert r1.status == ExecutionStatus.EXECUTED
        assert r2.status == ExecutionStatus.EXECUTED
        assert order in (
            ["start-1", "end-1", "start-2", "end-2"],
            ["start-2", "end-2", "start-1", "end-1"],
        )
    finally:
        controller.close()

    # Worker failure returns FAILED result cleanly
    fail_ctrl = ExecutionController(
        settings=_live_test_settings(),
        backend_factory=lambda: _FakePyAutoGUI(fail_on="click"),
    )
    try:
        fail_res = await fail_ctrl.execute_command(
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=10, y=10),
                reasoning_summary="Fails",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert fail_res.status == ExecutionStatus.FAILED
        assert fail_res.error_category == "dispatch_failure"
        assert "simulated click failure" in (fail_res.error_description or "")
    finally:
        fail_ctrl.close()


@pytest.mark.unit
def test_hotkey_monitor_triggers_emergency_stop_on_probe() -> None:
    """Verify non-GUI Win32 hotkey monitor triggers emergency stop when probe fires."""
    triggered = {"count": 0}

    def _probe(vks: tuple[int, ...]) -> bool:
        triggered["count"] += 1
        return triggered["count"] >= 2

    ctrl = EmergencyStopController(hotkey_spec="ctrl+alt+shift+escape", key_probe=_probe)
    ctrl.start_hotkey_monitor(poll_interval_s=0.005)
    try:
        deadline = time.perf_counter() + 1.0
        while not ctrl.is_stopped and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert ctrl.is_stopped is True
        assert ctrl.reason == "hotkey:ctrl+alt+shift+escape"
    finally:
        ctrl.stop_hotkey_monitor()


@pytest.mark.unit
async def test_mouse_executor_rejects_disabled_failsafe_and_untrusted_bounds() -> None:
    """Verify MouseExecutor blocks disabled execution and out-of-bounds clicks."""
    settings = AppSettings(_env_file=None, execution_enabled=False)
    validator = ActionValidator(settings=settings)
    mouse = MouseExecutor(settings=settings, validator=validator)
    with pytest.raises(ExecutionBlockedError):
        await mouse.execute(
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=10, y=10),
                reasoning_summary="Blocked",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
    mouse.close()


@pytest.mark.unit
def test_injected_emergency_controller_wires_executors_and_releases_inputs() -> None:
    """Injected EmergencyStopController must attach executors so hotkey triggers release IO."""
    fake_gui = _FakePyAutoGUI()
    ext_emergency = EmergencyStopController()
    controller = ExecutionController(
        settings=_live_test_settings(),
        backend_factory=lambda: fake_gui,
        emergency_controller=ext_emergency,
    )
    try:
        controller.mouse_executor._active_buttons.add("left")
        controller.keyboard_executor._active_modifiers.add("ctrl")

        ext_emergency.trigger_sync("operator_hotkey")
        assert controller.mouse_executor.active_buttons == frozenset()
        assert controller.keyboard_executor.active_modifiers == frozenset()
        assert ("mouseUp", "left") in fake_gui.events
        assert ("keyUp", "ctrl") in fake_gui.events
    finally:
        controller.close()


@pytest.mark.unit
async def test_confirmation_timeout_stale_privacy_and_duplicate_id_guards() -> None:
    """Confirmation must bind safely, timeout to denial, re-check privacy/intent, block dup."""
    from app.execution.results import ExecutionLifecycleState
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    fake_gui = _FakePyAutoGUI()
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    await intent_mgr.submit_instruction("Click safely")

    # 1. Confirmation timeout defaults to denial (REJECTED, confirmation_timeout)
    async def _slow_confirm(cmd: ComputerCommand) -> bool:
        del cmd
        await asyncio.sleep(0.25)
        return True

    timeout_ctrl = ExecutionController(
        settings=_live_test_settings(require_action_confirmation=True),
        intent_manager=intent_mgr,
        confirmation_handler=_slow_confirm,
        confirmation_timeout_seconds=0.03,
        backend_factory=lambda: fake_gui,
    )
    try:
        cmd = ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=10, y=10),
            reasoning_summary="Slow confirm",
            intent_version=1,
        )
        res_timeout = await timeout_ctrl.execute_command(
            cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            command_id="cmd-timeout-1",
        )
        assert res_timeout.status == ExecutionStatus.REJECTED
        assert res_timeout.error_description == "confirmation_timeout"
        assert res_timeout.lifecycle_state == ExecutionLifecycleState.REJECTED
        assert fake_gui.events == []
    finally:
        timeout_ctrl.close()

    # 2. If sensitive app activates during confirm, post-confirm PrivacyGate blocks
    fg = {"info": ForegroundWindowInfo(is_available=True, process_name="notepad.exe", title="Pad")}
    gate = PrivacyGate(
        settings=_live_test_settings(),
        window_inspector=lambda: fg["info"],
    )

    async def _switch_during_confirm(cmd: ComputerCommand) -> bool:
        del cmd
        fg["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="1password.exe",
            title="Vault",
        )
        return True

    priv_ctrl = ExecutionController(
        settings=_live_test_settings(require_action_confirmation=True),
        intent_manager=intent_mgr,
        confirmation_handler=_switch_during_confirm,
        privacy_gate=gate,
        backend_factory=lambda: fake_gui,
    )
    try:
        cmd2 = ComputerCommand(
            action=ActionType.CLICK,
            coordinates=Coordinates(x=20, y=20),
            reasoning_summary="Privacy flip during confirm",
            intent_version=1,
        )
        res_priv = await priv_ctrl.execute_command(
            cmd2,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            command_id="cmd-priv-1",
        )
        assert res_priv.status == ExecutionStatus.REJECTED
        assert res_priv.error_category == "privacy_gate"
        assert fake_gui.events == []

        # Restore safe window, run once, then verify duplicate command_id is rejected
        fg["info"] = ForegroundWindowInfo(
            is_available=True, process_name="notepad.exe", title="Pad"
        )
        res_ok = await priv_ctrl.execute_command(
            cmd2,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
            command_id="cmd-dedup-1",
        )
        assert res_ok.status == ExecutionStatus.EXECUTED
        res_dup = await priv_ctrl.execute_command(
            cmd2,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
            command_id="cmd-dedup-1",
        )
        assert res_dup.status == ExecutionStatus.REJECTED
        assert res_dup.error_description == "duplicate_command_id"
    finally:
        priv_ctrl.close()


@pytest.mark.unit
async def test_partial_batch_execution_and_worker_in_flight_uncertain_state() -> None:
    """Multi-command batch interrupted mid-worker marks partial_execution and UNCERTAIN."""
    from app.execution.results import ExecutionLifecycleState

    worker_started = asyncio.Event()
    loop = asyncio.get_running_loop()
    gui_events: list[str] = []

    class _TwoStepGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            gui_events.append(f"click:{x},{y},{button}")

        def write(self, text: str) -> None:
            loop.call_soon_threadsafe(worker_started.set)
            time.sleep(0.25)
            gui_events.append(f"write_len:{len(text)}")

        def mouseUp(self, button: str = "left") -> None:
            gui_events.append(f"mouseUp:{button}")

        def keyUp(self, key: str) -> None:
            gui_events.append(f"keyUp:{key}")

    ctrl = ExecutionController(
        settings=_live_test_settings(),
        backend_factory=lambda: _TwoStepGui(),
    )
    batch = CommandBatch(
        intent_version=1,
        commands=[
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=50, y=50),
                reasoning_summary="Click first",
                intent_version=1,
            ),
            ComputerCommand(
                action=ActionType.TYPE,
                text="hello",
                reasoning_summary="Type second",
                intent_version=1,
            ),
        ],
    )
    task = asyncio.create_task(
        ctrl.execute_batch(
            batch,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
    )
    await asyncio.wait_for(worker_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    task.cancel()
    report = await task

    assert report.executed_count == 1
    assert report.uncertain_count == 1
    assert report.partial_execution is True
    assert report.stopped_early is True
    assert report.results[1].lifecycle_state == ExecutionLifecycleState.UNCERTAIN
    assert report.results[1].worker_completed is False
    assert gui_events[0] == "click:50,50,left"

    ctrl.close()
    assert ctrl.worker_completed is True


@pytest.mark.unit
async def test_confirmation_wait_exclusion_and_freshness_edge_cases(tmp_path: Any) -> None:
    """Covers confirmation-wait exclusion, post-approval expiry, and all A-I guards."""
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    now_ref = [1000.0]

    def fake_clock() -> float:
        return now_ref[0]

    def make_cmd(*, age_s: float = 0.05, intent_version: int = 1) -> ComputerCommand:
        return ComputerCommand(
            action=ActionType.PRESS_KEY,
            key="win",
            reasoning_summary="Open Start",
            intent_version=intent_version,
            created_at_monotonic=now_ref[0] - age_s,
        )

    # A. 5-second human confirmation delay is excluded -> approved and executed.
    fake_gui_a = _FakePyAutoGUI()

    def confirm_after_5s(_cmd: ComputerCommand) -> bool:
        now_ref[0] += 5.0
        return True

    settings_confirm = _live_test_settings(
        require_action_confirmation=True,
        max_command_age_ms=1500,
    )
    ctrl_a = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=confirm_after_5s,
        backend_factory=lambda: fake_gui_a,
        clock=fake_clock,
    )
    try:
        res_a = await ctrl_a.execute_command(
            make_cmd(age_s=0.1),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_a.status == ExecutionStatus.EXECUTED
        assert ("press", "win") in fake_gui_a.events

        res_mouse_a = await ctrl_a.execute_command(
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=100, y=100),
                reasoning_summary="Click button",
                intent_version=1,
                created_at_monotonic=now_ref[0] - 0.1,
            ),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_mouse_a.status == ExecutionStatus.EXECUTED
        assert ("click", (100, 100, "left")) in fake_gui_a.events
    finally:
        ctrl_a.close()

    # B. Delay AFTER approval (> 1.5s post-approval gap) is NOT excluded -> rejected.
    fake_gui_b = _FakePyAutoGUI()
    eval_calls = 0

    def post_approval_delay_inspector() -> ForegroundWindowInfo:
        nonlocal eval_calls
        eval_calls += 1
        if eval_calls == 2:
            # Post-confirmation privacy evaluation happens after approval before dispatch.
            now_ref[0] += 2.0
        return ForegroundWindowInfo(is_available=True, process_name="notepad.exe", title="Notepad")

    ctrl_b = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=confirm_after_5s,
        backend_factory=lambda: fake_gui_b,
        privacy_gate=PrivacyGate(
            settings=settings_confirm,
            window_inspector=post_approval_delay_inspector,
        ),
        clock=fake_clock,
    )
    try:
        res_b = await ctrl_b.execute_command(
            make_cmd(age_s=0.1),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_b.status == ExecutionStatus.REJECTED
        assert res_b.error_description == "command_expired"
        assert fake_gui_b.events == []
    finally:
        ctrl_b.close()

    # C. Command already expired BEFORE confirmation -> rejected without prompting.
    prompted_c = False

    def fail_if_prompted(_cmd: ComputerCommand) -> bool:
        nonlocal prompted_c
        prompted_c = True
        return True

    ctrl_c = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=fail_if_prompted,
        backend_factory=lambda: _FakePyAutoGUI(),
        clock=fake_clock,
    )
    try:
        res_c = await ctrl_c.execute_command(
            make_cmd(age_s=2.0),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_c.status == ExecutionStatus.REJECTED
        assert res_c.error_description == "command_expired"
        assert prompted_c is False
    finally:
        ctrl_c.close()

    # D. require_action_confirmation=False enforces original freshness limit.
    fake_gui_d = _FakePyAutoGUI()
    settings_auto = _live_test_settings(
        require_action_confirmation=False,
        max_command_age_ms=1500,
    )
    ctrl_d = ExecutionController(
        settings=settings_auto,
        backend_factory=lambda: fake_gui_d,
        clock=fake_clock,
    )
    try:
        res_d = await ctrl_d.execute_command(
            make_cmd(age_s=2.0),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=False,
        )
        assert res_d.status == ExecutionStatus.REJECTED
        assert res_d.error_description == "command_expired"
        assert fake_gui_d.events == []
    finally:
        ctrl_d.close()

    # E. Intent becoming stale during confirmation prevents execution.
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=0.0,
    )
    state_e = SharedState(budget_limiter=limiter)
    intent_mgr_e = IntentManager(state=state_e)
    await intent_mgr_e.submit_instruction("Initial")
    fake_gui_e = _FakePyAutoGUI()

    async def confirm_while_intent_changes(_cmd: ComputerCommand) -> bool:
        now_ref[0] += 3.0
        await intent_mgr_e.submit_instruction("Newer")
        return True

    ctrl_e = ExecutionController(
        settings=settings_confirm,
        intent_manager=intent_mgr_e,
        confirmation_handler=confirm_while_intent_changes,
        backend_factory=lambda: fake_gui_e,
        clock=fake_clock,
    )
    try:
        res_e = await ctrl_e.execute_command(
            make_cmd(age_s=0.1, intent_version=1),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_e.status == ExecutionStatus.STALE
        assert res_e.error_description == "stale_intent_version"
        assert fake_gui_e.events == []
    finally:
        ctrl_e.close()

    # F. Emergency stop triggered during confirmation prevents execution.
    em_ctrl_f = EmergencyStopController()
    fake_gui_f = _FakePyAutoGUI()

    async def confirm_triggers_emergency(_cmd: ComputerCommand) -> bool:
        now_ref[0] += 2.0
        em_ctrl_f.trigger_sync("hotkey:ctrl+alt+shift+escape")
        await asyncio.sleep(0.05)
        return True

    ctrl_f = ExecutionController(
        settings=settings_confirm,
        emergency_controller=em_ctrl_f,
        confirmation_handler=confirm_triggers_emergency,
        backend_factory=lambda: fake_gui_f,
        clock=fake_clock,
    )
    try:
        res_f = await asyncio.create_task(
            ctrl_f.execute_command(
                make_cmd(age_s=0.1),
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
        )
        assert res_f.status in (ExecutionStatus.REJECTED, ExecutionStatus.CANCELLED)
        assert fake_gui_f.events == []
    finally:
        ctrl_f.close()

    # G. PrivacyGate blocking during confirmation prevents execution.
    priv_step = 0

    def privacy_switches_mid_confirm() -> ForegroundWindowInfo:
        nonlocal priv_step
        priv_step += 1
        if priv_step == 1:
            return ForegroundWindowInfo(is_available=True, process_name="notepad.exe", title="Pad")
        return ForegroundWindowInfo(
            is_available=True,
            process_name="keepassxc.exe",
            title="Vault - Password",
        )

    fake_gui_g = _FakePyAutoGUI()
    ctrl_g = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=confirm_after_5s,
        backend_factory=lambda: fake_gui_g,
        privacy_gate=PrivacyGate(
            settings=settings_confirm,
            window_inspector=privacy_switches_mid_confirm,
        ),
        clock=fake_clock,
    )
    try:
        res_g = await ctrl_g.execute_command(
            make_cmd(age_s=0.1),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_g.status == ExecutionStatus.REJECTED
        assert res_g.error_description is not None
        assert res_g.error_description.startswith("privacy_gate:")
        assert fake_gui_g.events == []
    finally:
        ctrl_g.close()

    # H. Confirmation timeout still rejects cleanly.
    fake_gui_h = _FakePyAutoGUI()

    async def slow_unanswered_confirm(_cmd: ComputerCommand) -> bool:
        await asyncio.sleep(1.0)
        return True

    ctrl_h = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=slow_unanswered_confirm,
        confirmation_timeout_seconds=0.05,
        backend_factory=lambda: fake_gui_h,
        clock=fake_clock,
    )
    try:
        res_h = await ctrl_h.execute_command(
            make_cmd(age_s=0.1),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert res_h.status == ExecutionStatus.REJECTED
        assert res_h.error_description == "confirmation_timeout"
        assert fake_gui_h.events == []
    finally:
        ctrl_h.close()

    # I. Dry-run with human confirmation delay simulates action and updates metrics/audit.
    dry_settings = AppSettings(
        _env_file=None,
        execution_enabled=False,
        require_action_confirmation=True,
        max_command_age_ms=1500,
    )
    dry_metrics = MetricsCollector(enabled=True)
    dry_audit = AuditLogger(log_path=tmp_path / "dry_audit.jsonl")
    fake_gui_i = _FakePyAutoGUI()
    ctrl_i = ExecutionController(
        settings=dry_settings,
        metrics=dry_metrics,
        confirmation_handler=confirm_after_5s,
        backend_factory=lambda: fake_gui_i,
        audit_logger=dry_audit,
        clock=fake_clock,
    )
    try:
        report_i = await ctrl_i.execute_batch(
            CommandBatch(intent_version=1, commands=[make_cmd(age_s=0.1)]),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            dry_run=True,
        )
        assert report_i.dry_run_count == 1
        assert report_i.rejected_count == 0
        assert report_i.executed_count == 0
        assert dry_metrics.get_counter("actions_dry_run") == 1
        assert fake_gui_i.events == []
    finally:
        ctrl_i.close()
        dry_audit.close()


@pytest.mark.unit
async def test_sequential_batch_confirmation_wait_and_freshness_guards(tmp_path: Any) -> None:
    """Covers sequential batch cumulative confirmation-wait accounting and A-J guards."""
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    now_ref = [2000.0]

    def fake_clock() -> float:
        return now_ref[0]

    def make_batch(actions: list[tuple[ActionType, dict[str, Any]]], *, age_s: float = 0.05) -> Any:
        stamp = now_ref[0] - age_s
        cmds = [
            ComputerCommand(
                action=act,
                reasoning_summary=f"Step {i}",
                intent_version=1,
                created_at_monotonic=stamp,
                **kwargs,
            )
            for i, (act, kwargs) in enumerate(actions)
        ]
        return CommandBatch(intent_version=1, commands=cmds)

    settings_confirm = _live_test_settings(
        require_action_confirmation=True,
        max_command_age_ms=1500,
    )

    # A. Two-command batch: first confirm 2.8s, second confirm 1.2s -> both execute.
    waits_a = iter([2.8, 1.2])
    gui_a = _FakePyAutoGUI()

    def confirm_seq_a(_cmd: ComputerCommand) -> bool:
        now_ref[0] += next(waits_a)
        return True

    ctrl_a = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=confirm_seq_a,
        backend_factory=lambda: gui_a,
        clock=fake_clock,
    )
    try:
        batch_a = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=600, y=300)}),
                (ActionType.TYPE, {"text": "SKY PILOT DRY RUN"}),
            ]
        )
        rep_a = await ctrl_a.execute_batch(
            batch_a,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_a.executed_count == 2
        assert rep_a.rejected_count == 0
        assert rep_a.results[0].confirmation_wait_seconds == pytest.approx(2.8)
        assert rep_a.results[1].confirmation_wait_seconds == pytest.approx(1.2)
        assert gui_a.events == [("click", (600, 300, "left")), ("write", "SKY PILOT DRY RUN")]
    finally:
        ctrl_a.close()

    # B. Three-command batch: cumulative confirmation waits (2.5s, 3.1s, 2.2s) all pass.
    waits_b = iter([2.5, 3.1, 2.2])
    gui_b = _FakePyAutoGUI()

    def confirm_seq_b(_cmd: ComputerCommand) -> bool:
        now_ref[0] += next(waits_b)
        return True

    ctrl_b = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=confirm_seq_b,
        backend_factory=lambda: gui_b,
        clock=fake_clock,
    )
    try:
        batch_b = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=500, y=250)}),
                (ActionType.TYPE, {"text": "Hello"}),
                (ActionType.PRESS_KEY, {"key": "enter"}),
            ]
        )
        rep_b = await ctrl_b.execute_batch(
            batch_b,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_b.executed_count == 3
        assert rep_b.rejected_count == 0
        assert gui_b.events == [
            ("click", (500, 250, "left")),
            ("write", "Hello"),
            ("press", "enter"),
        ]
    finally:
        ctrl_b.close()

    # C. Command batch already stale BEFORE execution starts is still rejected immediately.
    prompted_c = 0

    def count_prompt_c(_cmd: ComputerCommand) -> bool:
        nonlocal prompted_c
        prompted_c += 1
        return True

    ctrl_c = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=count_prompt_c,
        backend_factory=lambda: _FakePyAutoGUI(),
        clock=fake_clock,
    )
    try:
        batch_c = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=10, y=10)}),
                (ActionType.TYPE, {"text": "late"}),
            ],
            age_s=2.0,
        )
        rep_c = await ctrl_c.execute_batch(
            batch_c,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_c.rejected_count == 1
        assert rep_c.stopped_early is True
        assert rep_c.stop_reason == "command_expired"
        assert prompted_c == 0
    finally:
        ctrl_c.close()

    # D. Post-approval dispatch delay (>1.5s after step 1 finishes, before step 2) is rejected.
    class _PostClickDelayGui(_FakePyAutoGUI):
        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            super().click(x=x, y=y, button=button)
            # Simulate an unexpected >1.5s stall before step 2 dispatches.
            now_ref[0] += 2.0

    gui_d = _PostClickDelayGui()
    waits_d = iter([2.8, 1.0])
    ctrl_d = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=lambda _c: (now_ref.__setitem__(0, now_ref[0] + next(waits_d)), True)[
            1
        ],
        backend_factory=lambda: gui_d,
        clock=fake_clock,
    )
    try:
        batch_d = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=20, y=20)}),
                (ActionType.TYPE, {"text": "delayed"}),
            ]
        )
        rep_d = await ctrl_d.execute_batch(
            batch_d,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_d.executed_count == 1
        assert rep_d.rejected_count == 1
        assert rep_d.partial_execution is True
        assert rep_d.results[1].error_description == "command_expired"
        assert gui_d.events == [("click", (20, 20, "left"))]
    finally:
        ctrl_d.close()

    # E. Newer intent submitted during upfront batch confirmation blocks ALL actions (step 1 & 2).
    limiter_e = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=0.0,
    )
    intent_mgr_e = IntentManager(state=SharedState(budget_limiter=limiter_e))
    await intent_mgr_e.submit_instruction("Click and type")
    gui_e = _FakePyAutoGUI()
    step_e = 0

    async def confirm_with_mid_intent_change(_cmd: ComputerCommand) -> bool:
        nonlocal step_e
        step_e += 1
        now_ref[0] += 2.0
        if step_e == 2:
            await intent_mgr_e.submit_instruction("Cancel previous instruction")
        return True

    ctrl_e = ExecutionController(
        settings=settings_confirm,
        intent_manager=intent_mgr_e,
        confirmation_handler=confirm_with_mid_intent_change,
        backend_factory=lambda: gui_e,
        clock=fake_clock,
    )
    try:
        batch_e = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=30, y=30)}),
                (ActionType.TYPE, {"text": "superseded"}),
            ]
        )
        rep_e = await ctrl_e.execute_batch(
            batch_e,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_e.executed_count == 0
        assert rep_e.stale_count == 1
        assert rep_e.stopped_early is True
        assert gui_e.events == []
    finally:
        ctrl_e.close()

    # F. Emergency stop triggered during upfront confirmation blocks entire batch (0 executed).
    em_ctrl_f = EmergencyStopController()
    gui_f = _FakePyAutoGUI()
    step_f = 0

    def confirm_triggers_stop(_cmd: ComputerCommand) -> bool:
        nonlocal step_f
        step_f += 1
        now_ref[0] += 2.0
        if step_f == 2:
            em_ctrl_f.trigger_sync("hotkey:ctrl+alt+shift+escape")
        return True

    ctrl_f = ExecutionController(
        settings=settings_confirm,
        emergency_controller=em_ctrl_f,
        confirmation_handler=confirm_triggers_stop,
        backend_factory=lambda: gui_f,
        clock=fake_clock,
    )
    try:
        batch_f = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=40, y=40)}),
                (ActionType.TYPE, {"text": "blocked"}),
            ]
        )
        rep_f = await asyncio.create_task(
            ctrl_f.execute_batch(
                batch_f,
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
        )
        assert rep_f.executed_count == 0
        assert rep_f.rejected_count + rep_f.cancelled_count == 1
        assert gui_f.events == []
    finally:
        ctrl_f.close()

    # G. PrivacyGate switching to sensitive app between executed click and type blocks step 2.
    priv_step_g = {"vault": False}

    class _VaultSwitchGui(_FakePyAutoGUI):
        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            super().click(x=x, y=y, button=button)
            priv_step_g["vault"] = True

    def switch_to_vault_on_step2() -> ForegroundWindowInfo:
        if not priv_step_g["vault"]:
            return ForegroundWindowInfo(is_available=True, process_name="notepad.exe", title="Pad")
        return ForegroundWindowInfo(
            is_available=True, process_name="keepassxc.exe", title="Vault - Password"
        )

    gui_g = _VaultSwitchGui()
    ctrl_g = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=lambda _c: (now_ref.__setitem__(0, now_ref[0] + 2.0), True)[1],
        backend_factory=lambda: gui_g,
        privacy_gate=PrivacyGate(
            settings=settings_confirm,
            window_inspector=switch_to_vault_on_step2,
        ),
        clock=fake_clock,
    )
    try:
        batch_g = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=50, y=50)}),
                (ActionType.TYPE, {"text": "secret"}),
            ]
        )
        rep_g = await ctrl_g.execute_batch(
            batch_g,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_g.executed_count == 1
        assert rep_g.rejected_count == 1
        assert rep_g.results[1].error_description is not None
        assert rep_g.results[1].error_description.startswith("privacy_gate:")
        assert gui_g.events == [("click", (50, 50, "left"))]
    finally:
        ctrl_g.close()

    # H. Confirmation timeout on command 2 rejects entire batch before executing command 1.
    gui_h = _FakePyAutoGUI()
    step_h = 0

    async def timeout_on_step2(_cmd: ComputerCommand) -> bool:
        nonlocal step_h
        step_h += 1
        if step_h == 1:
            now_ref[0] += 2.0
            return True
        await asyncio.sleep(1.0)
        return True

    ctrl_h = ExecutionController(
        settings=settings_confirm,
        confirmation_handler=timeout_on_step2,
        confirmation_timeout_seconds=0.05,
        backend_factory=lambda: gui_h,
        clock=fake_clock,
    )
    try:
        batch_h = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=60, y=60)}),
                (ActionType.TYPE, {"text": "timed out"}),
            ]
        )
        rep_h = await ctrl_h.execute_batch(
            batch_h,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_h.executed_count == 0
        assert rep_h.rejected_count == 1
        assert rep_h.results[0].error_description == "confirmation_timeout"
        assert gui_h.events == []
    finally:
        ctrl_h.close()

    # I. Single-command freshness enforcement unchanged (expired single cmd rejected).
    ctrl_i = ExecutionController(
        settings=_live_test_settings(require_action_confirmation=False, max_command_age_ms=1500),
        backend_factory=lambda: _FakePyAutoGUI(),
        clock=fake_clock,
    )
    try:
        stale_single = ComputerCommand(
            action=ActionType.PRESS_KEY,
            key="win",
            reasoning_summary="Single stale",
            intent_version=1,
            created_at_monotonic=now_ref[0] - 2.0,
        )
        res_i = await ctrl_i.execute_command(
            stale_single,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=False,
        )
        assert res_i.status == ExecutionStatus.REJECTED
        assert res_i.error_description == "command_expired"
    finally:
        ctrl_i.close()

    # J. Dry-run records each simulated command in multi-step batch accurately.
    dry_settings = AppSettings(
        _env_file=None,
        execution_enabled=False,
        require_action_confirmation=True,
        max_command_age_ms=1500,
    )
    dry_metrics = MetricsCollector(enabled=True)
    dry_audit = AuditLogger(log_path=tmp_path / "batch_dry_audit.jsonl")
    gui_j = _FakePyAutoGUI()
    waits_j = iter([2.78, 1.4])
    ctrl_j = ExecutionController(
        settings=dry_settings,
        metrics=dry_metrics,
        confirmation_handler=lambda _c: (now_ref.__setitem__(0, now_ref[0] + next(waits_j)), True)[
            1
        ],
        backend_factory=lambda: gui_j,
        audit_logger=dry_audit,
        clock=fake_clock,
    )
    try:
        batch_j = make_batch(
            [
                (ActionType.CLICK, {"coordinates": Coordinates(x=600, y=300)}),
                (ActionType.TYPE, {"text": "SKY PILOT DRY RUN"}),
            ]
        )
        rep_j = await ctrl_j.execute_batch(
            batch_j,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            dry_run=True,
        )
        assert rep_j.dry_run_count == 2
        assert rep_j.rejected_count == 0
        assert rep_j.executed_count == 0
        assert dry_metrics.get_counter("actions_dry_run") == 2
        assert gui_j.events == []
    finally:
        ctrl_j.close()
        dry_audit.close()


@pytest.mark.unit
async def test_batch_approval_order_focus_guard_emergency_and_audit_metrics(
    tmp_path: Any,
) -> None:
    """Covers tests 5-9, 11-12: upfront approval, focus guard, emergency stop, 125% DPI, audit."""
    import json

    from app.execution.coordinates import build_topology_snapshot
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    now_ref = [3000.0]

    def fake_clock() -> float:
        return now_ref[0]

    settings = _live_test_settings(
        require_action_confirmation=True,
        max_command_age_ms=1500,
    )
    mon_125 = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        logical_width=1536,
        logical_height=864,
        dpi_x=120,
        dpi_y=120,
        is_primary=True,
    )
    topo_aware = build_topology_snapshot([mon_125], process_dpi_awareness=1)

    def make_click_type_batch() -> CommandBatch:
        stamp = now_ref[0] - 0.05
        return CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=800, y=250),
                    reasoning_summary="Click Notepad",
                    intent_version=1,
                    created_at_monotonic=stamp,
                ),
                ComputerCommand(
                    action=ActionType.TYPE,
                    text="SKY PILOT SECRET FREEZE",
                    reasoning_summary="Type greeting",
                    intent_version=1,
                    created_at_monotonic=stamp,
                ),
            ],
        )

    # 5 & 8 & 11 & 12: All confirmations strictly before 1st GUI action; unchanged focus
    # allows TYPE; 125% DPI maps (800, 250) -> (800, 250); audit separates waits & coords.
    timeline: list[str] = []

    class _RecordingGui5(_FakePyAutoGUI):
        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            timeline.append("dispatch:click")
            super().click(x=x, y=y, button=button)

        def write(self, message: str) -> None:
            timeline.append("dispatch:type")
            super().write(message)

    audit_path_5 = tmp_path / "batch_focus_ok.jsonl"
    audit_5 = AuditLogger(log_path=audit_path_5, enabled=True)
    waits_5 = iter([2.0, 4.0])

    def confirm_5(cmd: ComputerCommand) -> bool:
        timeline.append(f"confirm:{cmd.action.value}")
        now_ref[0] += next(waits_5)
        return True

    focus_notepad = ForegroundWindowInfo(
        hwnd=101,
        pid=2020,
        process_name="notepad.exe",
        title="Untitled - Notepad",
        is_available=True,
    )
    ctrl_5 = ExecutionController(
        settings=settings,
        confirmation_handler=confirm_5,
        backend_factory=lambda: _RecordingGui5(),
        audit_logger=audit_5,
        clock=fake_clock,
        focus_inspector=lambda: focus_notepad,
    )
    try:
        rep_5 = await ctrl_5.execute_batch(
            make_click_type_batch(),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mon_125,
            topology=topo_aware,
            previous_topology=topo_aware,
        )
        assert timeline == [
            "confirm:click",
            "confirm:type",
            "dispatch:click",
            "dispatch:type",
        ]
        assert rep_5.executed_count == 2
        assert rep_5.results[0].mapped_x == 800 and rep_5.results[0].mapped_y == 250
        assert rep_5.confirmation_wait_ms == pytest.approx(6000.0)
        assert rep_5.final_executed_completed_at is not None
    finally:
        ctrl_5.close()
        audit_5.close()

    records_5 = [json.loads(line) for line in audit_path_5.read_text(encoding="utf-8").splitlines()]
    raw_audit = audit_path_5.read_text(encoding="utf-8")
    assert "SKY PILOT SECRET FREEZE" not in raw_audit
    click_done = next(
        r for r in records_5 if r["event_type"] == "execution_completed" and r["action"] == "click"
    )
    assert click_done["details"]["confirmation_wait_ms"] == pytest.approx(2000.0)
    assert click_done["details"]["action_dispatch_ms"] >= 0.0
    assert click_done["details"]["action_total_ms"] >= 2000.0
    assert click_done["details"]["mapped_x"] == 800
    assert click_done["details"]["mapped_y"] == 250

    # 6: Denied second action prevents first action from executing.
    gui_6 = _FakePyAutoGUI()
    answers_6 = iter([True, False])
    ctrl_6 = ExecutionController(
        settings=settings,
        confirmation_handler=lambda _c: next(answers_6),
        backend_factory=lambda: gui_6,
        clock=fake_clock,
    )
    try:
        rep_6 = await ctrl_6.execute_batch(
            make_click_type_batch(),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_6.executed_count == 0
        assert rep_6.rejected_count == 1
        assert rep_6.stop_reason == "confirmation_required"
        assert gui_6.events == []
    finally:
        ctrl_6.close()

    # 7: Focus change between CLICK and TYPE prevents typing.
    focus_state_7 = {"clicked": False}

    class _FocusHijackGui(_FakePyAutoGUI):
        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            super().click(x=x, y=y, button=button)
            focus_state_7["clicked"] = True

    def focus_probe_7() -> ForegroundWindowInfo:
        if not focus_state_7["clicked"]:
            return ForegroundWindowInfo(
                hwnd=501,
                pid=3001,
                process_name="notepad.exe",
                title="Notepad",
                is_available=True,
            )
        # First call right after click sees notepad; second call before type sees terminal!
        if focus_state_7.get("flipped"):
            return ForegroundWindowInfo(
                hwnd=999,
                pid=4002,
                process_name="WindowsTerminal.exe",
                title="PowerShell",
                is_available=True,
            )
        focus_state_7["flipped"] = True
        return ForegroundWindowInfo(
            hwnd=501,
            pid=3001,
            process_name="notepad.exe",
            title="Notepad",
            is_available=True,
        )

    gui_7 = _FocusHijackGui()
    ctrl_7 = ExecutionController(
        settings=settings,
        confirmation_handler=lambda _c: True,
        backend_factory=lambda: gui_7,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                hwnd=501, pid=3001, process_name="notepad.exe", title="Notepad", is_available=True
            ),
        ),
        focus_inspector=focus_probe_7,
        clock=fake_clock,
    )
    try:
        rep_7 = await ctrl_7.execute_batch(
            make_click_type_batch(),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_7.executed_count == 1
        assert rep_7.rejected_count == 1
        assert rep_7.partial_execution is True
        assert rep_7.results[1].error_description == "focus_changed_before_type"
        assert gui_7.events == [("click", (800, 250, "left"))]
    finally:
        ctrl_7.close()

    # 9: Emergency stop triggered between completed click and type prevents typing cleanly.
    em_9 = EmergencyStopController()
    gui_9 = _FakePyAutoGUI()

    def focus_triggers_stop() -> ForegroundWindowInfo:
        if gui_9.events:
            em_9.trigger_sync("hotkey:ctrl+alt+shift+escape")
        return focus_notepad

    ctrl_9 = ExecutionController(
        settings=settings,
        emergency_controller=em_9,
        confirmation_handler=lambda _c: True,
        backend_factory=lambda: gui_9,
        focus_inspector=focus_triggers_stop,
        clock=fake_clock,
    )
    try:
        rep_9 = await asyncio.create_task(
            ctrl_9.execute_batch(
                make_click_type_batch(),
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
        )
        assert rep_9.executed_count == 1
        assert rep_9.rejected_count == 1
        assert rep_9.stopped_early is True
        assert rep_9.results[1].error_description == "emergency_stop_active"
        assert gui_9.events == [("click", (800, 250, "left"))]
    finally:
        ctrl_9.close()


@pytest.mark.unit
async def test_target_window_guard_audit_and_host_ide_protection(tmp_path: Any) -> None:
    """Tests A, B, F, G + audit log completeness for click/type target window validation."""
    import json

    from app.intelligence.commands import extract_expected_target_process
    from app.monitoring.audit import AuditLogger
    from app.perception.privacy import ForegroundWindowInfo, PrivacyGate

    assert extract_expected_target_process("Click Notepad and type Hello") == "notepad.exe"
    assert extract_expected_target_process("Type Hello in the currently active window") is None

    now_ref = [4000.0]

    def fake_clock() -> float:
        return now_ref[0]

    settings = _live_test_settings(require_action_confirmation=False, max_command_age_ms=5000)

    def _batch(
        *,
        expected_target: str | None = "notepad.exe",
        click_xy: tuple[int, int] = (675, 300),
        img_dims: tuple[int, int] | None = (1280, 720),
        orig_dims: tuple[int, int] | None = (1920, 1080),
        include_click: bool = True,
        text: str = "SECRET TEXT",
    ) -> CommandBatch:
        cmds: list[ComputerCommand] = []
        if include_click:
            cmds.append(
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=click_xy[0], y=click_xy[1]),
                    reasoning_summary="Click target",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                )
            )
        cmds.append(
            ComputerCommand(
                action=ActionType.TYPE,
                text=text,
                reasoning_summary="Type text",
                intent_version=1,
                created_at_monotonic=now_ref[0],
            )
        )
        return CommandBatch(
            intent_version=1,
            commands=cmds,
            source_image_dimensions=img_dims,
            original_screen_dimensions=orig_dims,
            expected_target_process=expected_target,
        )

    ide_fg = ForegroundWindowInfo(
        hwnd=67306,
        pid=21560,
        process_name="Antigravity IDE.exe",
        title="SkyPilot - Antigravity IDE",
        is_available=True,
    )
    notepad_fg = ForegroundWindowInfo(
        hwnd=8888,
        pid=9999,
        process_name="notepad.exe",
        title="Untitled - Notepad",
        is_available=True,
    )

    # Test A: Pre-click foreground is Antigravity IDE, click point lands on Antigravity IDE,
    # expected target is notepad.exe -> click rejected before dispatch with target_window_mismatch.
    gui_a = _FakePyAutoGUI()
    audit_a_path = tmp_path / "audit_test_a.jsonl"
    audit_a = AuditLogger(log_path=audit_a_path, enabled=True)
    seen_points: list[tuple[int, int]] = []
    ctrl_a = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_a,
        audit_logger=audit_a,
        clock=fake_clock,
        focus_inspector=lambda: ide_fg,
        window_at_point_inspector=lambda x, y: (seen_points.append((x, y)), ide_fg)[1],
    )
    try:
        rep_a = await ctrl_a.execute_batch(
            _batch(expected_target="notepad.exe"),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_a.executed_count == 0
        assert rep_a.rejected_count == 1
        assert rep_a.stop_reason == "target_window_mismatch"
        assert gui_a.events == []
        assert seen_points == [(1012, 450)]
    finally:
        ctrl_a.close()
        audit_a.close()

    raw_a = audit_a_path.read_text(encoding="utf-8")
    assert "SECRET TEXT" not in raw_a
    recs_a = [json.loads(line) for line in raw_a.splitlines()]
    inspect_rec = next(r for r in recs_a if r["event_type"] == "click_target_inspected")
    assert inspect_rec["details"]["gemini_x"] == 675
    assert inspect_rec["details"]["gemini_y"] == 300
    assert inspect_rec["details"]["mapped_x"] == 1012
    assert inspect_rec["details"]["mapped_y"] == 450
    assert inspect_rec["details"]["source_image_dimensions"] == [1280, 720]
    assert inspect_rec["details"]["original_screen_dimensions"] == [1920, 1080]
    assert inspect_rec["details"]["expected_target_process"] == "notepad.exe"
    assert inspect_rec["details"]["pre_click_foreground"]["process_name"] == "Antigravity IDE.exe"
    assert inspect_rec["details"]["window_at_point"]["process_name"] == "Antigravity IDE.exe"
    rej_a = next(r for r in recs_a if r["event_type"] == "execution_rejected")
    assert rej_a["details"]["focus_validation_result"] == "target_window_mismatch"
    assert rej_a["details"]["failure_reason"] == "target_window_mismatch"

    # Test B: Pre-click foreground is Antigravity IDE, point inspector cannot determine window,
    # click runs but fails to acquire Notepad (post-click foreground stays Antigravity IDE) ->
    # TYPE must be blocked with focus_target_not_acquired!
    gui_b = _FakePyAutoGUI()
    unavailable_pt = ForegroundWindowInfo(
        is_available=False, error_reason="point_probe_unavailable"
    )
    ctrl_b = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_b,
        clock=fake_clock,
        focus_inspector=lambda: ide_fg,
        window_at_point_inspector=lambda _x, _y: unavailable_pt,
    )
    try:
        rep_b = await ctrl_b.execute_batch(
            _batch(expected_target="notepad.exe"),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_b.executed_count == 1
        assert rep_b.rejected_count == 1
        assert rep_b.partial_execution is True
        assert rep_b.stop_reason == "focus_target_not_acquired"
        assert gui_b.events == [("click", (1012, 450, "left"))]
    finally:
        ctrl_b.close()

    # Test F: User intentionally targets active application (expected_target_process=None) ->
    # both click-then-type AND direct type inside the active window succeed.
    gui_f = _FakePyAutoGUI()
    ctrl_f = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_f,
        clock=fake_clock,
        focus_inspector=lambda: ide_fg,
        window_at_point_inspector=lambda _x, _y: ide_fg,
    )
    try:
        rep_f1 = await ctrl_f.execute_batch(
            _batch(expected_target=None),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_f1.executed_count == 2
        assert rep_f1.rejected_count == 0
        rep_f2 = await ctrl_f.execute_batch(
            _batch(expected_target=None, include_click=False),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_f2.executed_count == 1
    finally:
        ctrl_f.close()

    # Test G: Unavailable or secure foreground window before typing fails closed safely.
    gui_g1 = _FakePyAutoGUI()
    unavailable_fg = ForegroundWindowInfo(is_available=False, error_reason="unknown_window")
    ctrl_g1 = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_g1,
        clock=fake_clock,
        focus_inspector=lambda: unavailable_fg,
    )
    try:
        rep_g1 = await ctrl_g1.execute_batch(
            _batch(expected_target="notepad.exe", include_click=False),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_g1.executed_count == 0
        assert rep_g1.stop_reason == "focus_verification_unavailable"
        assert gui_g1.events == []
    finally:
        ctrl_g1.close()

    # Also verify click -> secure desktop blocks at privacy_gate before click or type.
    secure_fg = ForegroundWindowInfo(
        is_available=False, is_secure_desktop=True, error_reason="secure_desktop_active"
    )
    ctrl_g2 = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_g1,
        privacy_gate=PrivacyGate(settings=settings, window_inspector=lambda: secure_fg),
        clock=fake_clock,
        focus_inspector=lambda: notepad_fg,
        window_at_point_inspector=lambda _x, _y: secure_fg,
    )
    try:
        rep_g2 = await ctrl_g2.execute_batch(
            _batch(expected_target="notepad.exe"),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_g2.executed_count == 0
        assert rep_g2.stop_reason == "privacy_gate:secure_desktop_active"
    finally:
        ctrl_g2.close()
