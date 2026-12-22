"""Mouse execution safety boundary for Windows desktop automation.

TODO(milestone-execution):
- Dispatch validated CLICK, DOUBLE_CLICK, and SCROLL commands via PyAutoGUI
  inside ``asyncio.to_thread`` with ``pyautogui.FAILSAFE = True``.
- Always release held mouse buttons in ``finally`` / ``emergency_release``.
"""

from __future__ import annotations

from app.core.config import ActionType, AppSettings
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand


class ExecutionBlockedError(RuntimeError):
    """Raised when a desktop action is blocked by execution safety guards."""


class MouseExecutor:
    """Validated mouse automation boundary; never executes without safety clearance."""

    SUPPORTED_ACTIONS = frozenset({ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.SCROLL})

    def __init__(self, *, settings: AppSettings, validator: ActionValidator) -> None:
        self.settings = settings
        self.validator = validator
        self._active_buttons: set[str] = set()

    @property
    def active_buttons(self) -> frozenset[str]:
        """Return currently tracked held mouse buttons."""
        return frozenset(self._active_buttons)

    async def execute(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        emergency_stopped: bool = False,
        confirmed: bool = False,
    ) -> None:
        """Validate and dispatch a mouse command when execution is enabled."""
        if command.action not in self.SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported mouse action: {command.action.value}")

        result = self.validator.validate(
            command=command,
            current_intent_version=current_intent_version,
            screen_dimensions=screen_dimensions,
            emergency_stopped=emergency_stopped,
            confirmed=confirmed,
        )
        if not result.is_valid:
            raise ExecutionBlockedError(f"Mouse command rejected: {result.rejection_reason}")

        # TODO(milestone-execution): Wire PyAutoGUI dispatch with FAILSAFE=True
        # and try/finally button release.
        raise NotImplementedError(
            "Live PyAutoGUI mouse execution is deferred to the execution milestone."
        )

    def emergency_release(self) -> None:
        """Release any tracked mouse buttons cleanly during emergency stop or errors."""
        self._active_buttons.clear()
