"""Keyboard execution safety boundary for Windows desktop automation.

TODO(milestone-execution):
- Dispatch validated TYPE and PRESS_KEY commands via PyAutoGUI inside
  ``asyncio.to_thread`` with an explicit safe key allowlist.
- Always release tracked modifier keys in ``finally`` / ``emergency_release``.
"""

from __future__ import annotations

from app.core.config import ActionType, AppSettings
from app.execution.mouse import ExecutionBlockedError
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand


class KeyboardExecutor:
    """Validated keyboard automation boundary; never executes without safety clearance."""

    SUPPORTED_ACTIONS = frozenset({ActionType.TYPE, ActionType.PRESS_KEY})

    def __init__(self, *, settings: AppSettings, validator: ActionValidator) -> None:
        self.settings = settings
        self.validator = validator
        self._active_modifiers: set[str] = set()

    @property
    def active_modifiers(self) -> frozenset[str]:
        """Return currently tracked held modifier keys."""
        return frozenset(self._active_modifiers)

    async def execute(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        emergency_stopped: bool = False,
        confirmed: bool = False,
    ) -> None:
        """Validate and dispatch a keyboard command when execution is enabled."""
        if command.action not in self.SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported keyboard action: {command.action.value}")

        result = self.validator.validate(
            command=command,
            current_intent_version=current_intent_version,
            screen_dimensions=screen_dimensions,
            emergency_stopped=emergency_stopped,
            confirmed=confirmed,
        )
        if not result.is_valid:
            raise ExecutionBlockedError(f"Keyboard command rejected: {result.rejection_reason}")

        # TODO(milestone-execution): Wire PyAutoGUI keyboard dispatch with key allowlist
        # and try/finally modifier release.
        raise NotImplementedError(
            "Live PyAutoGUI keyboard execution is deferred to the execution milestone."
        )

    def emergency_release(self) -> None:
        """Release any tracked modifier keys cleanly during emergency stop or errors."""
        self._active_modifiers.clear()
