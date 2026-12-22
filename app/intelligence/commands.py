"""Strict Pydantic command schemas for desktop computer-use actions.

The AI model must never generate executable Python code or arbitrary shell commands.
All actions must validate against this strict schema and the configured allowlist.
"""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import ActionType


class ComputerCommand(BaseModel):
    """Validated structured command emitted by the INFER loop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionType
    x: int | None = Field(default=None, ge=0)
    y: int | None = Field(default=None, ge=0)
    text: str | None = Field(default=None, max_length=500)
    key: str | None = Field(default=None, max_length=64)
    scroll_amount: int | None = Field(default=None, ge=-5000, le=5000)
    reason: str = Field(min_length=1, max_length=300)
    intent_version: int = Field(ge=1)
    created_at_monotonic: float = Field(default_factory=time.perf_counter, gt=0.0)
    requires_confirmation: bool = False

    @model_validator(mode="after")
    def _validate_action_parameters(self) -> ComputerCommand:
        if self.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK) and (
            self.x is None or self.y is None
        ):
            raise ValueError(f"{self.action.value} requires non-negative x and y coordinates.")

        if self.action == ActionType.TYPE and (self.text is None or not self.text):
            raise ValueError("type action requires non-empty text.")

        if self.action == ActionType.PRESS_KEY and (self.key is None or not self.key.strip()):
            raise ValueError("press_key action requires a non-empty key name.")

        if self.action == ActionType.SCROLL and (
            self.scroll_amount is None or self.scroll_amount == 0
        ):
            raise ValueError("scroll action requires a non-zero scroll_amount.")

        return self

    def age_ms(self, now: float | None = None) -> float:
        """Return command age in milliseconds relative to monotonic clock."""
        current = time.perf_counter() if now is None else now
        return (current - self.created_at_monotonic) * 1000.0


class CommandBatch(BaseModel):
    """Bounded batch of structured commands produced for a single inference turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    commands: list[ComputerCommand] = Field(default_factory=list, max_length=10)
    thought_summary: str = Field(default="", max_length=500)
