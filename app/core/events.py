"""Typed event primitives, latest-frame-wins buffer, and bounded async event bus."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum


class LoopName(StrEnum):
    """Identifiers for the four concurrent agent loops."""

    OBSERVE = "OBSERVE"
    LISTEN = "LISTEN"
    INFER = "INFER"
    EXECUTE = "EXECUTE"


class ChangeLevel(StrEnum):
    """Classification of local visual difference between consecutive screen frames."""

    UNCHANGED = "unchanged"
    MINOR = "minor"
    SIGNIFICANT = "significant"


@dataclass(frozen=True, slots=True)
class ScreenFrame:
    """Immutable metadata and encoded bytes for a captured desktop frame."""

    frame_id: int
    captured_at_monotonic: float
    width: int
    height: int
    monitor_index: int
    change_score: float
    image_hash: str
    image_bytes: bytes = b""
    captured_at_ns: int = 0
    capture_latency_ms: float = 0.0
    processing_latency_ms: float = 0.0
    change_level: ChangeLevel = ChangeLevel.SIGNIFICANT
    is_duplicate: bool = False

    def age_ms(self, now: float | None = None, *, now_ns: int | None = None) -> float:
        """Return frame age in milliseconds relative to monotonic clock."""
        if now_ns is not None and self.captured_at_ns > 0:
            return max(0.0, (now_ns - self.captured_at_ns) / 1_000_000.0)
        if now is None and self.captured_at_ns > 0:
            return max(0.0, (time.perf_counter_ns() - self.captured_at_ns) / 1_000_000.0)
        current = time.perf_counter() if now is None else now
        return max(0.0, (current - self.captured_at_monotonic) * 1000.0)

    def is_expired(
        self,
        max_age_ms: int,
        now: float | None = None,
        *,
        now_ns: int | None = None,
    ) -> bool:
        """Return True when the frame exceeds the allowed maximum age."""
        return self.age_ms(now=now, now_ns=now_ns) > max_age_ms


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    """Transcribed user instruction emitted by the LISTEN loop."""

    text: str
    intent_version: int
    captured_at_monotonic: float
    confidence: float | None = None
    is_final: bool = True
    captured_at_ns: int = 0
    language: str | None = None
    source: str = "voice"
    segment_duration_ms: float = 0.0
    transcription_latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """Structured event passed across internal coordination queues."""

    loop: LoopName
    event_type: str
    payload: object
    timestamp_monotonic: float = field(default_factory=time.perf_counter)


class LatestFrameBuffer:
    """Single-slot latest-frame-wins buffer preventing stale frame backlogs.

    Real-time perception must never queue unbounded frames. Putting a new frame
    replaces any unread older frame and increments ``dropped_frames``.
    """

    def __init__(self) -> None:
        self._latest: ScreenFrame | None = None
        self._has_new_frame = asyncio.Event()
        self._dropped_frames: int = 0
        self._total_received: int = 0

    @property
    def dropped_frames(self) -> int:
        """Number of unread frames overwritten by newer captures."""
        return self._dropped_frames

    @property
    def total_received(self) -> int:
        """Total number of frames submitted to the buffer."""
        return self._total_received

    def has_pending(self) -> bool:
        """Return True if an unread frame is currently available."""
        return self._latest is not None

    def peek_nowait(self) -> ScreenFrame | None:
        """Return the latest unread frame without removing it, or None if empty."""
        return self._latest

    def put(self, frame: ScreenFrame) -> bool:
        """Store the newest frame, replacing any unread frame.

        Returns True if an older unread frame was dropped.
        """
        dropped = self._latest is not None
        if dropped:
            self._dropped_frames += 1
        self._latest = frame
        self._total_received += 1
        self._has_new_frame.set()
        return dropped

    def get_nowait(self) -> ScreenFrame | None:
        """Pop and return the latest unread frame, or None if empty."""
        frame = self._latest
        self._latest = None
        self._has_new_frame.clear()
        return frame

    async def get_latest(self, *, timeout: float | None = None) -> ScreenFrame | None:
        """Wait until a frame is available (or timeout expires) and pop it."""
        if self._latest is None:
            if timeout is None:
                await self._has_new_frame.wait()
            else:
                try:
                    await asyncio.wait_for(self._has_new_frame.wait(), timeout=timeout)
                except TimeoutError:
                    return None
        return self.get_nowait()

    def clear(self) -> None:
        """Discard any pending unread frame."""
        self._latest = None
        self._has_new_frame.clear()


class AsyncEventBus:
    """Bounded async queue with explicit drop-oldest backpressure handling."""

    def __init__(self, maxsize: int = 64) -> None:
        if maxsize < 1:
            raise ValueError("AsyncEventBus maxsize must be at least 1.")
        self._maxsize = maxsize
        self._buffer: deque[AgentEvent] = deque()
        self._available = asyncio.Event()
        self._dropped_events: int = 0

    @property
    def maxsize(self) -> int:
        """Maximum number of buffered events before drop-oldest triggers."""
        return self._maxsize

    @property
    def dropped_events(self) -> int:
        """Total number of oldest events dropped under backpressure."""
        return self._dropped_events

    def qsize(self) -> int:
        """Current number of queued events."""
        return len(self._buffer)

    def publish(self, event: AgentEvent) -> bool:
        """Push an event, dropping the oldest queued item if full.

        Returns True if an older event was evicted.
        """
        evicted = False
        if len(self._buffer) >= self._maxsize:
            self._buffer.popleft()
            self._dropped_events += 1
            evicted = True
        self._buffer.append(event)
        self._available.set()
        return evicted

    def get_nowait(self) -> AgentEvent | None:
        """Pop the oldest available event, or return None if empty."""
        if not self._buffer:
            self._available.clear()
            return None
        event = self._buffer.popleft()
        if not self._buffer:
            self._available.clear()
        return event

    async def get(self, *, timeout: float | None = None) -> AgentEvent | None:
        """Wait for an event up to optional timeout and return it."""
        if not self._buffer:
            if timeout is None:
                await self._available.wait()
            else:
                try:
                    await asyncio.wait_for(self._available.wait(), timeout=timeout)
                except TimeoutError:
                    return None
        return self.get_nowait()
