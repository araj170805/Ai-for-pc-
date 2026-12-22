"""Strict Pydantic command schemas for desktop computer-use actions.

The AI model must never generate executable Python code or arbitrary shell commands.
All model outputs are parsed into ``GeminiStructuredOutput`` and converted into
authoritative ``CommandBatch`` / ``ComputerCommand`` objects stamped with the
local ``intent_version`` and ``created_at_monotonic``.
"""

from __future__ import annotations

import time
import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import ActionType

_ALLOWED_SINGLE_KEYS = frozenset(
    {
        *{chr(c) for c in range(ord("a"), ord("z") + 1)},
        *{str(d) for d in range(10)},
        *(f"f{i}" for i in range(1, 13)),
        "enter",
        "return",
        "tab",
        "space",
        "backspace",
        "delete",
        "escape",
        "esc",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "insert",
        "win",
        "ctrl",
        "alt",
        "shift",
        "capslock",
        "printscreen",
        "volumeup",
        "volumedown",
        "volumemute",
    }
)
_MODIFIER_KEYS = frozenset({"ctrl", "alt", "shift", "win"})


class ScrollDirection(StrEnum):
    """Supported scroll directions for mouse wheel automation."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class BatchStatus(StrEnum):
    """Lifecycle/decision status of a structured CommandBatch."""

    READY = "ready"
    NO_OP = "no_op"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"
    STALE = "stale"


class Coordinates(BaseModel):
    """Non-negative screen coordinates for pointer actions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: int = Field(ge=0)
    y: int = Field(ge=0)


def validate_key_specification(raw_key: str) -> str:
    """Validate single keys or modifier combos (e.g. ``ctrl+c``, ``enter``)."""
    cleaned = raw_key.strip().lower()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError("press_key key specification cannot be empty or contain whitespace.")

    parts = [part.strip() for part in cleaned.split("+")]
    if any(not part for part in parts):
        raise ValueError(f"Malformed key combination: {raw_key!r}")

    if len(parts) > 4:
        raise ValueError(f"Key combination has too many keys: {raw_key!r}")

    for idx, part in enumerate(parts):
        if part not in _ALLOWED_SINGLE_KEYS:
            raise ValueError(f"Unsupported key in press_key: {part!r}")
        if idx < len(parts) - 1 and part not in _MODIFIER_KEYS:
            raise ValueError(f"Non-modifier key {part!r} must be the final key in a combo.")

    return "+".join(parts)


def _validate_command_fields(
    *,
    action: ActionType,
    x: int | None,
    y: int | None,
    coordinates: Coordinates | None,
    text: str | None,
    key: str | None,
    scroll_direction: ScrollDirection | None,
    scroll_amount: int | None,
    wait_ms: int | None,
) -> None:
    if action in (ActionType.CLICK, ActionType.DOUBLE_CLICK):
        has_xy = x is not None and y is not None
        has_coords = coordinates is not None
        if not has_xy and not has_coords:
            raise ValueError(f"{action.value} requires non-negative x and y coordinates.")

    if action == ActionType.TYPE and (text is None or not text):
        raise ValueError("type action requires non-empty text.")

    if action == ActionType.PRESS_KEY:
        if key is None or not key.strip():
            raise ValueError("press_key action requires a non-empty key specification.")
        validate_key_specification(key)

    if action == ActionType.SCROLL:
        if scroll_direction is None:
            raise ValueError("scroll action requires scroll_direction.")
        if scroll_amount is None or scroll_amount == 0:
            raise ValueError("scroll action requires a non-zero bounded scroll_amount.")

    if action == ActionType.WAIT and wait_ms is None:
        raise ValueError("wait action requires bounded wait_ms (50..10000).")


class GeminiStructuredCommand(BaseModel):
    """Model-facing strict schema used for Gemini structured JSON generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionType
    coordinates: Coordinates | None = None
    text: str | None = Field(default=None, max_length=500)
    key: str | None = Field(default=None, max_length=64)
    scroll_direction: ScrollDirection | None = None
    scroll_amount: int | None = Field(default=None, ge=-5000, le=5000)
    wait_ms: int | None = Field(default=None, ge=50, le=10000)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning_summary: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _validate_parameters(self) -> GeminiStructuredCommand:
        _validate_command_fields(
            action=self.action,
            x=None,
            y=None,
            coordinates=self.coordinates,
            text=self.text,
            key=self.key,
            scroll_direction=self.scroll_direction,
            scroll_amount=self.scroll_amount,
            wait_ms=self.wait_ms,
        )
        return self


class GeminiStructuredOutput(BaseModel):
    """Model-facing batch returned by Gemini before authoritative stamping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: BatchStatus = BatchStatus.READY
    explanation: str = Field(min_length=1, max_length=500)
    commands: list[GeminiStructuredCommand] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _validate_status_commands(self) -> GeminiStructuredOutput:
        if self.status == BatchStatus.STALE:
            raise ValueError("Model output cannot claim STALE status directly.")
        if self.status == BatchStatus.NO_OP and self.commands:
            raise ValueError("NO_OP batch cannot contain executable commands.")
        return self


class ComputerCommand(BaseModel):
    """Authoritative validated structured command emitted by the INFER loop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionType
    x: int | None = Field(default=None, ge=0)
    y: int | None = Field(default=None, ge=0)
    coordinates: Coordinates | None = None
    text: str | None = Field(default=None, max_length=500)
    key: str | None = Field(default=None, max_length=64)
    scroll_direction: ScrollDirection | None = None
    scroll_amount: int | None = Field(default=None, ge=-5000, le=5000)
    wait_ms: int | None = Field(default=None, ge=50, le=10000)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=300)
    reasoning_summary: str = Field(min_length=1, max_length=300)
    intent_version: int = Field(ge=1)
    created_at_monotonic: float = Field(default_factory=time.perf_counter, gt=0.0)
    requires_confirmation: bool = False

    @model_validator(mode="before")
    @classmethod
    def _sync_fields_before(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        # Sync reason <-> reasoning_summary
        if "reasoning_summary" not in updated and "reason" in updated:
            updated["reasoning_summary"] = updated["reason"]
        elif "reason" not in updated and "reasoning_summary" in updated:
            updated["reason"] = updated["reasoning_summary"]

        # Sync x/y <-> coordinates
        coords = updated.get("coordinates")
        x_val = updated.get("x")
        y_val = updated.get("y")
        if coords is not None and x_val is None and y_val is None:
            if isinstance(coords, Coordinates):
                updated["x"] = coords.x
                updated["y"] = coords.y
            elif isinstance(coords, dict):
                updated["x"] = coords.get("x")
                updated["y"] = coords.get("y")
        elif x_val is not None and y_val is not None and coords is None:
            updated["coordinates"] = {"x": x_val, "y": y_val}
        return updated

    @model_validator(mode="after")
    def _validate_action_parameters(self) -> ComputerCommand:
        _validate_command_fields(
            action=self.action,
            x=self.x,
            y=self.y,
            coordinates=self.coordinates,
            text=self.text,
            key=self.key,
            scroll_direction=self.scroll_direction,
            scroll_amount=self.scroll_amount,
            wait_ms=self.wait_ms,
        )
        if self.coordinates is not None and (
            self.x != self.coordinates.x or self.y != self.coordinates.y
        ):
            raise ValueError("x/y and coordinates must match when both are supplied.")
        return self

    def age_ms(self, now: float | None = None) -> float:
        """Return command age in milliseconds relative to monotonic clock."""
        current = time.perf_counter() if now is None else now
        return (current - self.created_at_monotonic) * 1000.0


Command = ComputerCommand


class CommandBatch(BaseModel):
    """Bounded batch of structured commands produced for a single inference turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        min_length=1,
        max_length=64,
    )
    intent_version: int = Field(default=1, ge=1)
    status: BatchStatus = BatchStatus.READY
    commands: list[ComputerCommand] = Field(default_factory=list, max_length=10)
    explanation: str = Field(default="", max_length=500)
    thought_summary: str = Field(default="", max_length=500)

    @model_validator(mode="before")
    @classmethod
    def _sync_explanation_before(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        if "explanation" not in updated and "thought_summary" in updated:
            updated["explanation"] = updated["thought_summary"]
        elif "thought_summary" not in updated and "explanation" in updated:
            updated["thought_summary"] = updated["explanation"]
        return updated

    @classmethod
    def from_model_output(
        cls,
        output: GeminiStructuredOutput,
        *,
        request_id: str,
        intent_version: int,
        created_at_monotonic: float | None = None,
    ) -> CommandBatch:
        """Convert validated GeminiStructuredOutput into an authoritative CommandBatch."""
        stamp = time.perf_counter() if created_at_monotonic is None else created_at_monotonic
        commands = [
            ComputerCommand(
                action=cmd.action,
                coordinates=cmd.coordinates,
                text=cmd.text,
                key=(validate_key_specification(cmd.key) if cmd.key is not None else None),
                scroll_direction=cmd.scroll_direction,
                scroll_amount=cmd.scroll_amount,
                wait_ms=cmd.wait_ms,
                confidence=cmd.confidence,
                reasoning_summary=cmd.reasoning_summary,
                intent_version=intent_version,
                created_at_monotonic=stamp,
            )
            for cmd in output.commands
        ]
        return cls(
            request_id=request_id,
            intent_version=intent_version,
            status=output.status,
            commands=commands,
            explanation=output.explanation,
        )
