"""Opt-in manual hardware smoke test for Phase 4 Windows execution safety.

Skipped by default in automated pytest runs. Even when enabled, this smoke test
queries Windows display geometry via PyAutoGUI and performs a non-destructive
dry-run / failsafe verification — or a harmless relative 0px scroll only when
explicitly confirmed.

Run manually on Windows 11 with:
    $env:SKYPILOT_RUN_HARDWARE_TESTS="1"
    .venv\\Scripts\\python.exe -m pytest tests/integration/test_execution_hardware_smoke.py -s
"""

from __future__ import annotations

import os

import pyautogui
import pytest
from app.core.config import ActionType, AppSettings
from app.execution.controller import ExecutionController
from app.execution.results import ExecutionStatus
from app.intelligence.commands import ComputerCommand, Coordinates

_HARDWARE_ENABLED = os.environ.get("SKYPILOT_RUN_HARDWARE_TESTS", "").strip() == "1"


@pytest.mark.hardware
@pytest.mark.integration
@pytest.mark.skipif(
    not _HARDWARE_ENABLED,
    reason="Hardware smoke test is opt-in (set SKYPILOT_RUN_HARDWARE_TESTS=1).",
)
async def test_windows_execution_failsafe_and_dry_run_smoke() -> None:
    """Verify PyAutoGUI screen size, FAILSAFE=True, and safe dry-run validation."""
    width, height = pyautogui.size()
    assert width > 0 and height > 0
    assert pyautogui.FAILSAFE is True

    settings = AppSettings(
        _env_file=None, execution_enabled=False, require_action_confirmation=True
    )
    controller = ExecutionController(settings=settings)
    try:
        res = await controller.execute_command(
            ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=width // 2, y=height // 2),
                reasoning_summary="Manual hardware smoke dry-run check",
                intent_version=1,
            ),
            current_intent_version=1,
            screen_dimensions=(width, height),
            confirmed=True,
            dry_run=True,
        )
        assert res.status == ExecutionStatus.DRY_RUN
        assert res.mapped_x == width // 2
        assert res.mapped_y == height // 2
    finally:
        controller.close()
