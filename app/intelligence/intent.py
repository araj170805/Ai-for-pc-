"""Intent versioning and interruption handling across concurrent loops."""

from __future__ import annotations

from app.core.state import ActiveIntent, SharedState


class IntentManager:
    """Coordinates user instruction updates, interruptions, and stale checks."""

    def __init__(self, state: SharedState) -> None:
        self._state = state

    @property
    def current_version(self) -> int:
        """Return the latest active intent version."""
        return self._state.intent_version

    async def submit_instruction(self, instruction: str, *, source: str = "voice") -> ActiveIntent:
        """Register a new instruction, superseding any older in-flight work."""
        return await self._state.update_intent(instruction=instruction, source=source)

    async def is_current(self, intent_version: int) -> bool:
        """Return True if ``intent_version`` has not been superseded by an interruption."""
        return await self._state.is_intent_current(intent_version)
