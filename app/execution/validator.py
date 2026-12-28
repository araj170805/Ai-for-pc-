"""Pre-execution safety gate for all computer-use commands."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.core.config import ActionType, AppSettings
from app.execution.coordinates import (
    CoordinateMapper,
    CoordinateMappingError,
    MappedCoordinates,
    MonitorGeometry,
    MonitorTopologySnapshot,
)
from app.intelligence.commands import (
    ComputerCommand,
    validate_key_specification,
    validate_symbolic_app_id,
)


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of validating a candidate desktop command."""

    is_valid: bool
    rejection_reason: str | None = None
    requires_confirmation: bool = False
    mapped_coordinates: MappedCoordinates | None = None


class ActionValidator:
    """Validates allowlist, age, intent version, key/text safety, bounds, and confirmation."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        coordinate_mapper: CoordinateMapper | None = None,
    ) -> None:
        self.settings = settings
        self.coordinate_mapper = coordinate_mapper or CoordinateMapper()

    def validate(
        self,
        *,
        command: ComputerCommand,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        image_dimensions: tuple[int, int] | None = None,
        emergency_stopped: bool = False,
        now: float | None = None,
        confirmed: bool = False,
        dry_run: bool = False,
        monitor_geometry: MonitorGeometry | None = None,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
    ) -> ValidationResult:
        """Run all safety checks before dispatching a command to Windows desktop."""
        if emergency_stopped:
            return ValidationResult(is_valid=False, rejection_reason="emergency_stop_active")

        if not dry_run and not self.settings.execution_enabled:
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

        mapped: MappedCoordinates | None = None
        if command.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK) or (
            command.action == ActionType.SCROLL and (command.x is not None or command.y is not None)
        ):
            if command.x is None or command.y is None:
                return ValidationResult(is_valid=False, rejection_reason="missing_coordinates")
            try:
                mapped = self.coordinate_mapper.map_coordinates(
                    x=command.x,
                    y=command.y,
                    screen_dimensions=screen_dimensions,
                    image_dimensions=image_dimensions,
                    monitor_geometry=monitor_geometry,
                    topology=topology,
                    previous_topology=previous_topology,
                    allow_mixed_dpi=allow_mixed_dpi,
                )
            except CoordinateMappingError as exc:
                return ValidationResult(is_valid=False, rejection_reason=exc.reason)

        if command.action == ActionType.TYPE:
            if not command.text:
                return ValidationResult(is_valid=False, rejection_reason="empty_type_text")
            if "\x00" in command.text:
                return ValidationResult(
                    is_valid=False, rejection_reason="invalid_control_character"
                )
            if len(command.text) > self.settings.execution_max_type_length:
                return ValidationResult(is_valid=False, rejection_reason="type_text_too_long")

        if command.action == ActionType.PRESS_KEY:
            if not command.key:
                return ValidationResult(is_valid=False, rejection_reason="missing_key_spec")
            try:
                validate_key_specification(command.key)
            except ValueError:
                return ValidationResult(is_valid=False, rejection_reason="disallowed_key_spec")

        if command.action == ActionType.SCROLL and (
            command.scroll_amount is None or command.scroll_amount == 0
        ):
            return ValidationResult(is_valid=False, rejection_reason="invalid_scroll_amount")

        if command.action == ActionType.WAIT and (
            command.wait_ms is None or not (50 <= command.wait_ms <= 10000)
        ):
            return ValidationResult(is_valid=False, rejection_reason="invalid_wait_duration")

        if command.action == ActionType.LAUNCH_APP:
            if not command.app_id:
                return ValidationResult(is_valid=False, rejection_reason="missing_app_id")
            try:
                validate_symbolic_app_id(command.app_id)
            except ValueError:
                return ValidationResult(is_valid=False, rejection_reason="unknown_app_identifier")

        needs_confirmation = (
            self.settings.require_action_confirmation or command.requires_confirmation
        )
        if needs_confirmation and not confirmed:
            return ValidationResult(
                is_valid=False,
                rejection_reason="confirmation_required",
                requires_confirmation=True,
                mapped_coordinates=mapped,
            )

        return ValidationResult(
            is_valid=True,
            requires_confirmation=needs_confirmation,
            mapped_coordinates=mapped,
        )

    def current_monotonic(self) -> float:
        """Return current monotonic timestamp for testability."""
        return time.perf_counter()
