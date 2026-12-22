"""Pre-execution safety gate for all computer-use commands."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.core.config import ActionType, AppSettings
from app.intelligence.commands import ComputerCommand


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of validating a candidate desktop command."""

    is_valid: bool
    rejection_reason: str | None = None
    requires_confirmation: bool = False


class ActionValidator:
    """Validates allowlist, age, intent version, screen bounds, and safety gates."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def validate(
        self,
        *,
        command: ComputerCommand,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        emergency_stopped: bool = False,
        now: float | None = None,
        confirmed: bool = False,
    ) -> ValidationResult:
        """Run all safety checks before dispatching a command to Windows desktop."""
        if emergency_stopped:
            return ValidationResult(is_valid=False, rejection_reason="emergency_stop_active")

        if not self.settings.execution_enabled:
            return ValidationResult(is_valid=False, rejection_reason="execution_disabled")

        if command.action not in self.settings.allowed_actions:
            return ValidationResult(
                is_valid=False,
                rejection_reason=f"action_not_allowed:{command.action.value}",
            )

        if current_intent_version <= 0 or command.intent_version != current_intent_version:
            return ValidationResult(is_valid=False, rejection_reason="stale_intent_version")

        age_ms = command.age_ms(now=now)
        if age_ms < 0:
            return ValidationResult(is_valid=False, rejection_reason="invalid_command_timestamp")
        if age_ms > self.settings.max_command_age_ms:
            return ValidationResult(is_valid=False, rejection_reason="command_expired")

        if command.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK):
            if screen_dimensions is None:
                return ValidationResult(
                    is_valid=False,
                    rejection_reason="screen_dimensions_unknown",
                )
            width, height = screen_dimensions
            assert command.x is not None and command.y is not None
            if not (0 <= command.x < width and 0 <= command.y < height):
                return ValidationResult(
                    is_valid=False,
                    rejection_reason="coordinates_out_of_bounds",
                )

        needs_confirmation = (
            self.settings.require_action_confirmation or command.requires_confirmation
        )
        if needs_confirmation and not confirmed:
            return ValidationResult(
                is_valid=False,
                rejection_reason="confirmation_required",
                requires_confirmation=True,
            )

        return ValidationResult(is_valid=True, requires_confirmation=needs_confirmation)

    def current_monotonic(self) -> float:
        """Return current monotonic timestamp for testability."""
        return time.perf_counter()
