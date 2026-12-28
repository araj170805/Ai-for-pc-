"""Offline tests for allowlisted application launching, wait age tracking, and UX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import main as cli_main
import pytest
from app.core.config import ActionType, AppSettings
from app.execution.controller import ExecutionController
from app.execution.launcher import (
    APPROVED_APP_REGISTRY,
    AppLauncher,
    AppLaunchLifecycleState,
    _default_popen,
)
from app.execution.validator import ActionValidator
from app.intelligence.commands import (
    AllowedAppId,
    CommandBatch,
    ComputerCommand,
    GeminiStructuredCommand,
    validate_symbolic_app_id,
)
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate, WindowTextObservation
from pydantic import ValidationError


class _RecordingGui:
    FAILSAFE = True
    PAUSE = 0.0

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        del button
        self.events.append(("click", x, y))

    def write(self, text: str) -> None:
        self.events.append(("write", text))

    def press(self, key: str) -> None:
        self.events.append(("press", key))

    def mouseUp(self, button: str = "left") -> None:
        return None

    def keyUp(self, key: str) -> None:
        return None


def _base_settings(**overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "execution_enabled": True,
        "require_action_confirmation": False,
        "execution_pause_seconds": 0.0,
        "max_command_age_ms": 1500,
    }
    defaults.update(overrides)
    return AppSettings(_env_file=None, **defaults)


@pytest.mark.unit
async def test_unsupported_action_rejected_before_any_action_and_reported(
    tmp_path: Path,
) -> None:
    """Test A + Observability: disallowed wait in batch rejects index 1 before index 0."""
    settings = _base_settings(
        allowed_actions=(
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.TYPE,
            ActionType.PRESS_KEY,
            ActionType.SCROLL,
        ),
    )
    gui = _RecordingGui()
    ctrl = ExecutionController(settings=settings, backend_factory=lambda: gui)
    now = 5000.0
    ctrl._clock = lambda: now
    try:
        batch = CommandBatch(
            intent_version=1,
            expected_target_process="chrome.exe",
            commands=[
                ComputerCommand(
                    action=ActionType.PRESS_KEY,
                    key="win",
                    reasoning_summary="Open Start menu",
                    intent_version=1,
                    created_at_monotonic=now,
                ),
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=500,
                    reasoning_summary="Wait for search",
                    intent_version=1,
                    created_at_monotonic=now,
                ),
                ComputerCommand(
                    action=ActionType.TYPE,
                    text="Chrome",
                    reasoning_summary="Search Chrome",
                    intent_version=1,
                    created_at_monotonic=now,
                ),
            ],
        )
        rep = await ctrl.execute_batch(
            batch,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep.executed_count == 0
        assert rep.rejected_count == 1
        assert rep.stop_reason == "action_not_allowed:wait"
        assert gui.events == []
        assert rep.rejected_details == (
            {
                "index": 1,
                "action": "wait",
                "reason": "action_not_allowed:wait",
                "status": "rejected",
            },
        )
    finally:
        ctrl.close()

    # Interactive console output exposes index, action, rejection reason, and stop reason.
    class _FakeAioModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            payload = {
                "status": "ready",
                "explanation": "Press win then wait.",
                "commands": [
                    {
                        "action": "press_key",
                        "key": "win",
                        "reasoning_summary": "Press Win",
                    },
                    {
                        "action": "wait",
                        "wait_ms": 500,
                        "reasoning_summary": "Wait for Start menu",
                    },
                ],
            }
            return type("_Resp", (), {"text": json.dumps(payload), "parsed": None})()

    class _FakeSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": _FakeAioModels()})()

        def close(self) -> None:
            return None

    import numpy as np

    class _StubMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, mon: dict[str, int]) -> Any:
            arr = np.full((mon["height"], mon["width"], 4), 40, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    cli_settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaTestCliRejectionOutput12345678",
        gemini_model="gemini-mock-test",
        ai_min_request_interval_seconds=0.0,
        allowed_actions=(ActionType.CLICK, ActionType.TYPE, ActionType.PRESS_KEY),
        audit_log_path=str(tmp_path / "cli_reject_audit.jsonl"),
    )
    answers = iter(["y", "y", "ENABLE EXECUTION"])
    outputs: list[str] = []
    code = await cli_main.run_interactive_session(
        cli_settings,
        enable_screen=True,
        enable_ai=True,
        enable_execution=True,
        duration_seconds=5.0,
        instruction="Open Chrome",
        input_fn=lambda _: next(answers),
        output_fn=outputs.append,
        mss_factory=_StubMSS,
        gemini_client_factory=_FakeSDK,
        pyautogui_factory=lambda: _RecordingGui(),
        privacy_gate=PrivacyGate(
            settings=cli_settings,
            window_inspector=lambda: ForegroundWindowInfo(
                hwnd=10,
                pid=20,
                is_available=True,
                process_name="Antigravity IDE.exe",
                title="Workspace",
            ),
        ),
    )
    assert code == 0
    joined = "\n".join(outputs)
    assert "action_not_allowed:wait" in joined
    assert "[EXECUTE REJECTED] index=1 action=wait reason=action_not_allowed:wait" in joined
    assert "batch_stop_reason=action_not_allowed:wait" in joined


@pytest.mark.unit
async def test_wait_executes_when_enabled_and_excluded_from_command_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests B & C: WAIT executes when enabled, doesn't expire batch, and deadline works."""
    now_ref = [6000.0]

    async def _fast_sleep(delay: float) -> None:
        now_ref[0] += delay

    monkeypatch.setattr("app.execution.controller.asyncio.sleep", _fast_sleep)

    settings = _base_settings(
        allowed_actions=(ActionType.WAIT, ActionType.PRESS_KEY),
        max_command_age_ms=1500,
    )
    gui = _RecordingGui()
    ctrl = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui,
        clock=lambda: now_ref[0],
    )
    try:
        # Test B + C: Two 900ms WAITs (1800ms total > 1500ms MAX_COMMAND_AGE_MS) + PRESS_KEY.
        batch_ok = CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=900,
                    reasoning_summary="First wait",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=900,
                    reasoning_summary="Second wait",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
                ComputerCommand(
                    action=ActionType.PRESS_KEY,
                    key="enter",
                    reasoning_summary="Submit after waits",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
            ],
        )
        rep_ok = await ctrl.execute_batch(
            batch_ok,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            batch_timeout_seconds=5.0,
        )
        assert rep_ok.executed_count == 3
        assert rep_ok.rejected_count == 0
        assert gui.events == [("press", "enter")]

        # Explicit batch execution deadline still bounds runaway batches.
        gui.events.clear()
        batch_deadline = CommandBatch(
            intent_version=1,
            commands=[
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=900,
                    reasoning_summary="Wait 1",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
                ComputerCommand(
                    action=ActionType.WAIT,
                    wait_ms=900,
                    reasoning_summary="Wait 2",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
                ComputerCommand(
                    action=ActionType.PRESS_KEY,
                    key="enter",
                    reasoning_summary="Should exceed deadline",
                    intent_version=1,
                    created_at_monotonic=now_ref[0],
                ),
            ],
        )
        rep_dl = await ctrl.execute_batch(
            batch_deadline,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            batch_timeout_seconds=1.5,
        )
        assert rep_dl.executed_count == 2
        assert rep_dl.rejected_count == 1
        assert rep_dl.stop_reason == "batch_execution_deadline_exceeded"
        assert gui.events == []
    finally:
        ctrl.close()


@pytest.mark.unit
def test_symbolic_app_id_and_shell_free_registry_validation() -> None:
    """Tests D, E, F: Only approved registry IDs succeed and shell=False is enforced."""
    assert set(APPROVED_APP_REGISTRY) == {"chrome", "notepad", "calculator"}
    assert validate_symbolic_app_id(AllowedAppId.CHROME) == "chrome"
    assert validate_symbolic_app_id(" Notepad ") == "notepad"

    for bad in (
        "",
        "powershell",
        "cmd",
        r"C:\Windows\notepad.exe",
        "chrome --incognito",
        "foo&bar",
    ):
        with pytest.raises(ValueError):
            validate_symbolic_app_id(bad)
        with pytest.raises(ValidationError):
            ComputerCommand(
                action=ActionType.LAUNCH_APP,
                app_id=bad,
                reasoning_summary="Bad app id",
                intent_version=1,
            )
        with pytest.raises(ValidationError):
            GeminiStructuredCommand(
                action=ActionType.LAUNCH_APP,
                app_id=bad,  # type: ignore[arg-type]
                reasoning_summary="Bad schema id",
            )

    # ActionValidator also rejects unapproved identifiers even if bypassed via model_construct.
    validator = ActionValidator(settings=_base_settings(allowed_actions=(ActionType.LAUNCH_APP,)))
    forged = ComputerCommand.model_construct(
        action=ActionType.LAUNCH_APP,
        app_id="powershell",
        reasoning_summary="Bypass test",
        intent_version=1,
        created_at_monotonic=10.0,
        requires_confirmation=False,
    )
    val_res = validator.validate(
        command=forged,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        now=10.1,
        confirmed=True,
    )
    assert val_res.is_valid is False
    assert val_res.rejection_reason == "unknown_app_identifier"

    # Test F: _default_popen passes [str(exe_path)] with shell=False.
    fake_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    with patch("app.execution.launcher.subprocess.Popen") as popen_mock:
        popen_mock.return_value = type("_Proc", (), {"pid": 4321})()
        _default_popen(fake_exe)
        popen_mock.assert_called_once()
        args, kwargs = popen_mock.call_args
        assert args[0] == [str(fake_exe)]
        assert kwargs.get("shell") is False


@pytest.mark.unit
async def test_chrome_launch_lifecycle_verification_and_missing_exe_fail_closed(
    tmp_path: Path,
) -> None:
    """Tests G, H, J: process vs foreground separation, Chrome launch before focus, fail-closed."""
    settings = _base_settings(
        allowed_actions=(
            ActionType.LAUNCH_APP,
            ActionType.TYPE,
            ActionType.PRESS_KEY,
        ),
    )
    fake_chrome = tmp_path / "chrome.exe"
    fake_chrome.write_bytes(b"MZ")
    fake_bad_name = tmp_path / "malicious.exe"
    fake_bad_name.write_bytes(b"MZ")

    ide_fg = ForegroundWindowInfo(
        hwnd=111, pid=222, is_available=True, process_name="Antigravity IDE.exe", title="IDE"
    )
    chrome_fg = ForegroundWindowInfo(
        hwnd=555, pid=9001, is_available=True, process_name="chrome.exe", title="New Tab - Chrome"
    )

    # Test H + G: Chrome starts while IDE is foreground; process is detected via PID while
    # foreground has NOT yet switched -> launch succeeds with process_verified=True,
    # foreground_verified=False, and lifecycle_state=PROCESS_DETECTED (NOT WINDOW_FOREGROUND).
    launcher_g = AppLauncher(
        settings=settings,
        validator=ActionValidator(settings=settings),
        path_resolver=lambda _id: (APPROVED_APP_REGISTRY["chrome"], fake_chrome),
        process_spawner=lambda p: type("_Proc", (), {"pid": 9001, "poll": lambda s: None})(),
        process_inspector=lambda pid: "chrome.exe" if pid == 9001 else None,
        process_scanner=lambda _exps: None,
        focus_inspector=lambda: ide_fg,
        sleep_fn=lambda _s: None,
        verify_timeout_seconds=0.1,
    )
    gui_g = _RecordingGui()
    ctrl_g = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_g,
        app_launcher=launcher_g,
        focus_inspector=lambda: ide_fg,
    )
    try:
        batch_g = CommandBatch(
            intent_version=1,
            expected_target_process="chrome.exe",
            commands=[
                ComputerCommand(
                    action=ActionType.LAUNCH_APP,
                    app_id="chrome",
                    reasoning_summary="Launch Chrome",
                    intent_version=1,
                    created_at_monotonic=7000.0,
                )
            ],
        )
        ctrl_g._clock = lambda: 7000.1
        rep_g = await ctrl_g.execute_batch(
            batch_g,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_g.executed_count == 1
        res_g = rep_g.results[0]
        assert res_g.launch_pid == 9001
        assert res_g.launch_process_verified is True
        assert res_g.launch_foreground_verified is False
        assert res_g.launch_lifecycle_state == AppLaunchLifecycleState.PROCESS_DETECTED.value
    finally:
        ctrl_g.close()

    # After LAUNCH_APP verifies Chrome as foreground, subsequent TYPE in Chrome succeeds.
    state_fg = {"launched": False}

    class _FakeSpawner:
        def __call__(self, path: Path) -> Any:
            del path
            state_fg["launched"] = True
            return type("_Proc", (), {"pid": 9002, "poll": lambda s: None})()

    fg_fn = lambda: chrome_fg if state_fg["launched"] else ide_fg  # noqa: E731
    launcher_ok = AppLauncher(
        settings=settings,
        validator=ActionValidator(settings=settings),
        path_resolver=lambda _id: (APPROVED_APP_REGISTRY["chrome"], fake_chrome),
        process_spawner=_FakeSpawner(),
        process_inspector=lambda pid: "chrome.exe" if pid == 9002 else None,
        process_scanner=lambda _exps: None,
        focus_inspector=fg_fn,
        sleep_fn=lambda _s: None,
        verify_timeout_seconds=0.1,
    )
    gui_ok = _RecordingGui()
    ctrl_ok = ExecutionController(
        settings=settings,
        backend_factory=lambda: gui_ok,
        app_launcher=launcher_ok,
        focus_inspector=fg_fn,
    )
    try:
        batch_ok = CommandBatch(
            intent_version=1,
            expected_target_process="chrome.exe",
            commands=[
                ComputerCommand(
                    action=ActionType.LAUNCH_APP,
                    app_id="chrome",
                    reasoning_summary="Launch Chrome",
                    intent_version=1,
                    created_at_monotonic=7100.0,
                ),
                ComputerCommand(
                    action=ActionType.TYPE,
                    text="https://example.com",
                    reasoning_summary="Type URL into Chrome",
                    intent_version=1,
                    created_at_monotonic=7100.0,
                ),
            ],
        )
        ctrl_ok._clock = lambda: 7100.1
        rep_ok = await ctrl_ok.execute_batch(
            batch_ok,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )
        assert rep_ok.executed_count == 2
        assert rep_ok.results[0].launch_foreground_verified is True
        assert (
            rep_ok.results[0].launch_lifecycle_state
            == AppLaunchLifecycleState.WINDOW_FOREGROUND.value
        )
        assert gui_ok.events == [("write", "https://example.com")]
    finally:
        ctrl_ok.close()

    # Test J: Missing executable, mismatched filename, or unverified spawned PID fails closed.
    for bad_resolver, bad_inspector in [
        (lambda _id: (_ for _ in ()).throw(FileNotFoundError("missing chrome.exe")), None),
        (lambda _id: (APPROVED_APP_REGISTRY["chrome"], fake_bad_name), None),
        (
            lambda _id: (APPROVED_APP_REGISTRY["chrome"], fake_chrome),
            lambda _pid: "wrongproc.exe",
        ),
    ]:
        launcher_fail = AppLauncher(
            settings=settings,
            validator=ActionValidator(settings=settings),
            path_resolver=bad_resolver,
            process_spawner=lambda _p: type("_Proc", (), {"pid": 777, "poll": lambda s: 1})(),
            process_inspector=bad_inspector or (lambda _pid: "chrome.exe"),
            process_scanner=lambda _exps: None,
            focus_inspector=lambda: ide_fg,
            sleep_fn=lambda _s: None,
            verify_timeout_seconds=0.06,
        )
        ctrl_fail = ExecutionController(
            settings=settings,
            app_launcher=launcher_fail,
            focus_inspector=lambda: ide_fg,
        )
        try:
            batch_fail = CommandBatch(
                intent_version=1,
                expected_target_process="chrome.exe",
                commands=[
                    ComputerCommand(
                        action=ActionType.LAUNCH_APP,
                        app_id="chrome",
                        reasoning_summary="Fail closed test",
                        intent_version=1,
                        created_at_monotonic=7200.0,
                    )
                ],
            )
            ctrl_fail._clock = lambda: 7200.1
            rep_fail = await ctrl_fail.execute_batch(
                batch_fail,
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
            assert rep_fail.executed_count == 0
            assert rep_fail.failed_count == 1
        finally:
            ctrl_fail.close()

    # Also verify Orchestrator outcome verification keeps process_verified != foreground_verified.
    from app.core.events import ChangeLevel, ScreenFrame
    from app.core.orchestrator import Orchestrator
    from app.execution.results import VerificationStatus

    orch = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(settings=settings, window_inspector=lambda: ide_fg),
        text_inspector=lambda: WindowTextObservation(available=False, reason="unavailable"),
    )
    await orch.state.update_screen_frame(
        ScreenFrame(
            frame_id=2,
            captured_at_monotonic=8000.2,
            captured_at_ns=8000_200_000_000,
            width=640,
            height=360,
            monitor_index=1,
            change_score=10.0,
            image_hash="chrome-opening",
            image_bytes=b"x",
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=True,
        )
    )
    ver = await orch.verify_action_outcome(
        previous_frame_id=1,
        previous_image_hash="before",
        min_captured_at_monotonic=8000.0,
        expected_target_process="chrome.exe",
        launch_process_verified=True,
        launch_foreground_verified=False,
        timeout_seconds=0.05,
    )
    assert ver.status == VerificationStatus.UNKNOWN
    assert ver.reason == "launched_process_not_foreground"
    assert ver.is_verified is False
    orch.audit_logger.close()
