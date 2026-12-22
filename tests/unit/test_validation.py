"""Unit tests for Pydantic command schema and ActionValidator safety gates."""

from __future__ import annotations

import pytest
from app.core.config import ActionType, AppSettings
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import ExecutionBlockedError, MouseExecutor
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand
from pydantic import ValidationError


def _enabled_settings(**overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "execution_enabled": True,
        "require_action_confirmation": False,
        "max_command_age_ms": 1500,
        "allowed_actions": (
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.TYPE,
            ActionType.PRESS_KEY,
            ActionType.SCROLL,
        ),
    }
    defaults.update(overrides)
    return AppSettings(_env_file=None, **defaults)


@pytest.mark.unit
def test_computer_command_schema_rejects_extra_fields_and_missing_coords() -> None:
    """Verify strict schema blocks arbitrary fields and incomplete parameters."""
    with pytest.raises(ValidationError):
        ComputerCommand(
            action=ActionType.CLICK,
            x=100,
            y=200,
            reason="click button",
            intent_version=1,
            created_at_monotonic=10.0,
            shell_command="whoami",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        ComputerCommand(
            action=ActionType.CLICK,
            x=100,
            y=None,
            reason="missing y",
            intent_version=1,
            created_at_monotonic=10.0,
        )


@pytest.mark.unit
def test_action_validator_rejects_disallowed_action() -> None:
    """Verify ActionValidator enforces the configured action allowlist."""
    settings = _enabled_settings(allowed_actions=(ActionType.CLICK,))
    validator = ActionValidator(settings=settings)
    cmd = ComputerCommand(
        action=ActionType.TYPE,
        text="hello",
        reason="type greeting",
        intent_version=1,
        created_at_monotonic=100.0,
    )

    result = validator.validate(
        command=cmd,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        now=100.1,
    )
    assert result.is_valid is False
    assert result.rejection_reason == "action_not_allowed:type"


@pytest.mark.unit
def test_action_validator_rejects_expired_command_and_future_timestamp() -> None:
    """Verify command age validation rejects stale or invalid-clock commands."""
    settings = _enabled_settings(max_command_age_ms=1000)
    validator = ActionValidator(settings=settings)
    cmd = ComputerCommand(
        action=ActionType.PRESS_KEY,
        key="enter",
        reason="submit form",
        intent_version=2,
        created_at_monotonic=100.0,
    )

    expired = validator.validate(
        command=cmd,
        current_intent_version=2,
        screen_dimensions=(1920, 1080),
        now=101.5,
    )
    assert expired.is_valid is False
    assert expired.rejection_reason == "command_expired"

    future = validator.validate(
        command=cmd,
        current_intent_version=2,
        screen_dimensions=(1920, 1080),
        now=99.0,
    )
    assert future.is_valid is False
    assert future.rejection_reason == "invalid_command_timestamp"


@pytest.mark.unit
def test_action_validator_rejects_stale_intent_version() -> None:
    """Verify commands generated for a superseded intent version are rejected."""
    settings = _enabled_settings()
    validator = ActionValidator(settings=settings)
    cmd = ComputerCommand(
        action=ActionType.CLICK,
        x=250,
        y=300,
        reason="open file menu",
        intent_version=1,
        created_at_monotonic=50.0,
    )

    result = validator.validate(
        command=cmd,
        current_intent_version=2,
        screen_dimensions=(1920, 1080),
        now=50.1,
    )
    assert result.is_valid is False
    assert result.rejection_reason == "stale_intent_version"


@pytest.mark.unit
def test_action_validator_checks_screen_bounds_and_confirmation() -> None:
    """Verify coordinate bounds and confirmation gates operate properly."""
    settings = _enabled_settings(require_action_confirmation=True)
    validator = ActionValidator(settings=settings)
    out_of_bounds = ComputerCommand(
        action=ActionType.CLICK,
        x=1920,
        y=500,
        reason="edge click",
        intent_version=1,
        created_at_monotonic=50.0,
    )
    res_bounds = validator.validate(
        command=out_of_bounds,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        now=50.1,
        confirmed=True,
    )
    assert res_bounds.is_valid is False
    assert res_bounds.rejection_reason == "coordinates_out_of_bounds"

    valid_cmd = ComputerCommand(
        action=ActionType.CLICK,
        x=500,
        y=500,
        reason="safe click",
        intent_version=1,
        created_at_monotonic=50.0,
    )
    needs_confirm = validator.validate(
        command=valid_cmd,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        now=50.1,
        confirmed=False,
    )
    assert needs_confirm.is_valid is False
    assert needs_confirm.requires_confirmation is True
    assert needs_confirm.rejection_reason == "confirmation_required"

    approved = validator.validate(
        command=valid_cmd,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        now=50.1,
        confirmed=True,
    )
    assert approved.is_valid is True


@pytest.mark.unit
async def test_executors_block_when_execution_disabled(
    safe_default_settings: AppSettings,
) -> None:
    """Verify mouse and keyboard executors refuse action when execution is disabled."""
    validator = ActionValidator(settings=safe_default_settings)
    mouse = MouseExecutor(settings=safe_default_settings, validator=validator)
    keyboard = KeyboardExecutor(settings=safe_default_settings, validator=validator)

    click_cmd = ComputerCommand(
        action=ActionType.CLICK,
        x=10,
        y=10,
        reason="test",
        intent_version=1,
    )
    type_cmd = ComputerCommand(
        action=ActionType.TYPE,
        text="abc",
        reason="test",
        intent_version=1,
    )

    with pytest.raises(ExecutionBlockedError, match="execution_disabled"):
        await mouse.execute(
            click_cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )

    with pytest.raises(ExecutionBlockedError, match="execution_disabled"):
        await keyboard.execute(
            type_cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
        )

    mouse.emergency_release()
    keyboard.emergency_release()
    assert mouse.active_buttons == frozenset()
    assert keyboard.active_modifiers == frozenset()
