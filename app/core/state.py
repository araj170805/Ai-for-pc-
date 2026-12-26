"""Shared asynchronous state, intent versioning, and API budget protection."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.core.events import ScreenFrame


class AgentLifecycleState(StrEnum):
    """High-level runtime lifecycle states for the SkyPilot orchestrator."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    EMERGENCY_STOPPED = "emergency_stopped"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ActiveIntent:
    """Versioned representation of the user's current active voice/text intent."""

    version: int
    instruction: str
    created_at_monotonic: float
    source: str = "voice"


class SessionBudgetLimiter:
    """Enforces session caps, per-minute rate limits, cooldowns, and deduplication."""

    def __init__(
        self,
        *,
        max_calls_per_minute: int,
        max_calls_per_session: int,
        min_request_interval_seconds: float,
    ) -> None:
        if max_calls_per_minute < 1:
            raise ValueError("max_calls_per_minute must be >= 1.")
        if max_calls_per_session < 1:
            raise ValueError("max_calls_per_session must be >= 1.")
        if min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be >= 0.")

        self._max_calls_per_minute = max_calls_per_minute
        self._max_calls_per_session = max_calls_per_session
        self._min_request_interval_seconds = min_request_interval_seconds

        self._lock = threading.Lock()
        self._session_calls: int = 0
        self._minute_window: deque[float] = deque()
        self._last_call_monotonic: float | None = None
        self._last_frame_hash: str | None = None
        self._last_intent_version: int | None = None

    @property
    def session_calls(self) -> int:
        """Number of Gemini requests recorded in the current session."""
        with self._lock:
            return self._session_calls

    @property
    def max_calls_per_session(self) -> int:
        """Configured maximum Gemini requests permitted in this session."""
        return self._max_calls_per_session

    @property
    def is_session_budget_exhausted(self) -> bool:
        """Return True once the session request cap has been reached."""
        with self._lock:
            return self._session_calls >= self._max_calls_per_session

    def remaining_session_calls(self) -> int:
        """Remaining allowed calls before hitting the session budget cap."""
        with self._lock:
            return max(0, self._max_calls_per_session - self._session_calls)

    def _prune_minute_window(self, now: float) -> None:
        cutoff = now - 60.0
        while self._minute_window and self._minute_window[0] <= cutoff:
            self._minute_window.popleft()

    def can_request(
        self,
        *,
        now: float | None = None,
        frame_hash: str | None = None,
        intent_version: int | None = None,
    ) -> tuple[bool, str | None]:
        """Determine whether an inference call is permitted right now.

        Returns ``(True, None)`` when allowed, or ``(False, reason)`` when blocked.
        """
        current = time.perf_counter() if now is None else now
        with self._lock:
            if self._session_calls >= self._max_calls_per_session:
                return False, "session_budget_exhausted"

            self._prune_minute_window(current)
            if len(self._minute_window) >= self._max_calls_per_minute:
                return False, "per_minute_rate_limit_reached"

            if (
                self._last_call_monotonic is not None
                and self._min_request_interval_seconds > 0
                and (current - self._last_call_monotonic) < self._min_request_interval_seconds
            ):
                return False, "cooldown_active"

            if (
                frame_hash is not None
                and intent_version is not None
                and frame_hash == self._last_frame_hash
                and intent_version == self._last_intent_version
            ):
                return False, "duplicate_frame_and_intent"

            return True, None

    def try_acquire(
        self,
        *,
        now: float | None = None,
        frame_hash: str | None = None,
        intent_version: int | None = None,
    ) -> tuple[bool, str | None]:
        """Atomically check budget/deduplication guards and record a call slot."""
        current = time.perf_counter() if now is None else now
        with self._lock:
            if self._session_calls >= self._max_calls_per_session:
                return False, "session_budget_exhausted"

            self._prune_minute_window(current)
            if len(self._minute_window) >= self._max_calls_per_minute:
                return False, "per_minute_rate_limit_reached"

            if (
                self._last_call_monotonic is not None
                and self._min_request_interval_seconds > 0
                and (current - self._last_call_monotonic) < self._min_request_interval_seconds
            ):
                return False, "cooldown_active"

            if (
                frame_hash is not None
                and intent_version is not None
                and frame_hash == self._last_frame_hash
                and intent_version == self._last_intent_version
            ):
                return False, "duplicate_frame_and_intent"

            self._session_calls += 1
            self._minute_window.append(current)
            self._last_call_monotonic = current
            if frame_hash is not None:
                self._last_frame_hash = frame_hash
            if intent_version is not None:
                self._last_intent_version = intent_version
            return True, None


class SharedState:
    """Async-safe shared coordination state across OBSERVE, LISTEN, INFER, EXECUTE."""

    def __init__(self, budget_limiter: SessionBudgetLimiter) -> None:
        self._lock = asyncio.Lock()
        self._lifecycle_state = AgentLifecycleState.IDLE
        self._intent_version: int = 0
        self._active_intent: ActiveIntent | None = None
        self._screen_dimensions: tuple[int, int] | None = None
        self._latest_screen_frame: ScreenFrame | None = None
        self._emergency_stop_reason: str | None = None
        self.emergency_stop_event = asyncio.Event()
        self.intent_changed_event = asyncio.Event()
        self.frame_updated_event = asyncio.Event()
        self.budget_limiter = budget_limiter

    @property
    def lifecycle_state(self) -> AgentLifecycleState:
        """Return current orchestrator lifecycle state."""
        return self._lifecycle_state

    @property
    def intent_version(self) -> int:
        """Return current monotonically increasing intent version."""
        return self._intent_version

    @property
    def active_intent(self) -> ActiveIntent | None:
        """Return the latest active intent, if one has been issued."""
        return self._active_intent

    @property
    def screen_dimensions(self) -> tuple[int, int] | None:
        """Return observed ``(width, height)`` of the target monitor."""
        return self._screen_dimensions

    @property
    def latest_screen_frame(self) -> ScreenFrame | None:
        """Return the latest valid captured ScreenFrame, if available."""
        return self._latest_screen_frame

    @property
    def emergency_stop_reason(self) -> str | None:
        """Return reason recorded when emergency stop was triggered."""
        return self._emergency_stop_reason

    async def set_lifecycle_state(self, state: AgentLifecycleState) -> None:
        """Update lifecycle state under lock."""
        async with self._lock:
            self._lifecycle_state = state

    async def set_screen_dimensions(self, width: int, height: int) -> None:
        """Update known screen dimensions used by coordinate validation."""
        if width <= 0 or height <= 0:
            raise ValueError("Screen dimensions must be positive integers.")
        async with self._lock:
            self._screen_dimensions = (width, height)

    async def update_screen_frame(self, frame: ScreenFrame) -> None:
        """Atomically store the latest valid screen frame and monitor dimensions."""
        if frame.width <= 0 or frame.height <= 0:
            raise ValueError("Screen frame dimensions must be positive integers.")
        async with self._lock:
            self._latest_screen_frame = frame
            self._screen_dimensions = (frame.width, frame.height)
            self.frame_updated_event.set()

    async def clear_screen_frame(self) -> None:
        """Clear any buffered screen frame (for example while privacy gate is paused)."""
        async with self._lock:
            self._latest_screen_frame = None

    async def update_intent(self, instruction: str, *, source: str = "voice") -> ActiveIntent:
        """Advance intent version and supersede any prior in-flight commands."""
        cleaned = instruction.strip()
        if not cleaned:
            raise ValueError("Intent instruction cannot be empty.")

        async with self._lock:
            self._intent_version += 1
            intent = ActiveIntent(
                version=self._intent_version,
                instruction=cleaned,
                created_at_monotonic=time.perf_counter(),
                source=source,
            )
            self._active_intent = intent
            self.intent_changed_event.set()
            return intent

    async def is_intent_current(self, version: int) -> bool:
        """Return True if ``version`` matches the latest active intent version."""
        async with self._lock:
            return self._intent_version > 0 and version == self._intent_version

    async def trigger_emergency_stop(self, reason: str) -> None:
        """Latch emergency stop, blocking execution and signaling all loops to halt."""
        async with self._lock:
            self._emergency_stop_reason = reason.strip() or "unspecified_emergency_stop"
            self._lifecycle_state = AgentLifecycleState.EMERGENCY_STOPPED
            self.emergency_stop_event.set()
            self.intent_changed_event.set()
