"""End-to-end mocked live demo pipeline contract (Notepad type + verify outcome)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import main as cli_main
import numpy as np
from app.core.config import ActionType, AppSettings
from app.core.orchestrator import Orchestrator
from app.execution.controller import ExecutionController
from app.execution.coordinates import (
    MonitorGeometry,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
)
from app.execution.emergency import EmergencyStopController
from app.intelligence.commands import BatchStatus, CommandBatch, ComputerCommand
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate
from app.perception.screen import ScreenObserver


class _NotepadChangeMSS:
    """Mocked MSS capture whose frame changes cleanly once desktop typing runs."""

    def __init__(self, state_box: dict[str, bool]) -> None:
        self._state_box = state_box
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        base = 220 if self._state_box["typed"] else 40
        arr = np.full((monitor["height"], monitor["width"], 4), base, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        return None


class _MockPyAutoGUI:
    def __init__(self, state_box: dict[str, bool]) -> None:
        self.FAILSAFE = True
        self._state_box = state_box
        self.events: list[tuple[Any, ...]] = []

    def click(self, x: int, y: int, button: str = "left") -> None:
        self.events.append(("click", x, y, button))

    def doubleClick(self, x: int, y: int, button: str = "left") -> None:
        self.events.append(("double_click", x, y, button))

    def scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
        self.events.append(("scroll", clicks, x, y))

    def write(self, text: str, interval: float = 0.0) -> None:
        self.events.append(("write", text))
        self._state_box["typed"] = True

    def press(self, key: str) -> None:
        self.events.append(("press", key))

    def hotkey(self, *keys: str) -> None:
        self.events.append(("hotkey", keys))

    def keyUp(self, key: str) -> None:
        self.events.append(("keyUp", key))

    def mouseUp(self, button: str = "left") -> None:
        self.events.append(("mouseUp", button))


@dataclass
class _FakeUsage:
    prompt_token_count: int = 90
    candidates_token_count: int = 24
    total_token_count: int = 114


@dataclass
class _FakeResp:
    text: str
    usage_metadata: Any = None


async def test_live_demo_contract_notepad_confirms_executes_and_verifies_screen_change() -> None:
    """Reproducible Notepad contract: screen -> Gemini -> user approval -> execute -> verify."""
    visual_state = {"typed": False}
    pyautogui_mock = _MockPyAutoGUI(visual_state)

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaMockValidKey1234567890",
        gemini_model="gemini-2.5-flash",
        ai_min_request_interval_seconds=0.0,
        screen_capture_fps=30,
        screen_change_threshold=1.0,
        require_action_confirmation=True,
    )

    class _FakeAioModels:
        async def generate_content(self, **kwargs: Any) -> _FakeResp:
            payload = {
                "status": "ready",
                "explanation": "Click inside Notepad and type greeting.",
                "commands": [
                    {
                        "action": ActionType.TYPE.value,
                        "text": "Hello from SkyPilot",
                        "confidence": 0.96,
                        "reasoning_summary": "Type greeting into active Notepad window.",
                    }
                ],
            }
            return _FakeResp(text=json.dumps(payload), usage_metadata=_FakeUsage())

    class _FakeAio:
        def __init__(self) -> None:
            self.models = _FakeAioModels()

    class _FakeSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            self.aio = _FakeAio()

        def close(self) -> None:
            return None

    mon = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=640,
        height=360,
        dpi_scale=1.0,
        dpi_x=96,
        dpi_y=96,
        is_primary=True,
    )
    topo_discovery = WindowsMonitorDiscovery(
        probe_fn=lambda: build_topology_snapshot([mon], process_dpi_awareness=2)
    )

    # Confirmation prompts: enable_screen='y', enable_ai='y', enable_execution='ENABLE EXECUTION',
    # per-action approve='y'.
    prompts = iter(["y", "y", "ENABLE EXECUTION", "y"])
    outputs: list[str] = []

    from app.perception.privacy import WindowTextObservation

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        enable_execution=True,
        instruction="Open the existing Notepad window and type Hello from SkyPilot.",
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        mss_factory=lambda: _NotepadChangeMSS(visual_state),
        gemini_client_factory=_FakeSDK,
        pyautogui_factory=lambda: pyautogui_mock,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        monitor_discovery=topo_discovery,
        text_inspector=lambda: WindowTextObservation(
            available=True,
            text="Hello from SkyPilot" if visual_state["typed"] else "",
            hwnd=1,
            control_class="Edit",
            reason="win32_control_text",
            process_name="notepad.exe",
        ),
    )

    assert code == 0
    assert ("write", "Hello from SkyPilot") in pyautogui_mock.events
    joined = "\n".join(outputs)
    assert "[PROPOSED ACTION]" in joined
    assert "[EXECUTE] executed=1" in joined
    assert "outcome_verified=True" in joined


async def test_live_pipeline_emergency_stop_halts_approved_batch_cleanly() -> None:
    """Emergency stop immediately prevents execution and releases desktop inputs."""
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
    )
    pyautogui_mock = _MockPyAutoGUI({"typed": False})
    emergency_ctrl = EmergencyStopController()
    exec_ctrl = ExecutionController(
        settings=settings,
        backend_factory=lambda: pyautogui_mock,
        emergency_controller=emergency_ctrl,
    )
    orchestrator = Orchestrator(
        settings,
        screen_observer=ScreenObserver(
            settings=settings,
            mss_factory=lambda: _NotepadChangeMSS({"typed": False}),
        ),
        execution_controller=exec_ctrl,
        emergency_controller=emergency_ctrl,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        enable_screen_loop=False,
    )

    await orchestrator.start()
    try:
        intent = await orchestrator.submit_instruction("Type secret", source="cli")
        await orchestrator.emergency_stop("operator_hotkey")
        orchestrator.batch_queue.put(
            CommandBatch(
                intent_version=intent.version,
                status=BatchStatus.READY,
                commands=[
                    ComputerCommand(
                        action=ActionType.TYPE,
                        text="should never run",
                        intent_version=intent.version,
                        reasoning_summary="Should be blocked by emergency stop",
                    )
                ],
            )
        )
        await asyncio.sleep(0.05)
        assert not any(ev[0] == "write" for ev in pyautogui_mock.events)
    finally:
        await orchestrator.stop()
