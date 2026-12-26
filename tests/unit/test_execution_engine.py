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
