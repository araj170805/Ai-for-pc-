"""Unit tests for LatestFrameBuffer, AsyncEventBus, SharedState, and IntentManager."""

from __future__ import annotations

import time

import pytest
from app.core.events import (
    AgentEvent,
    AsyncEventBus,
    LatestFrameBuffer,
    LoopName,
    ScreenFrame,
)
from app.core.state import SessionBudgetLimiter, SharedState
from app.intelligence.intent import IntentManager


def _make_frame(frame_id: int, captured_at: float | None = None) -> ScreenFrame:
    return ScreenFrame(
        frame_id=frame_id,
        captured_at_monotonic=time.perf_counter() if captured_at is None else captured_at,
        width=1920,
        height=1080,
        monitor_index=1,
        change_score=5.0,
        image_hash=f"hash-{frame_id}",
        image_bytes=b"img",
    )


@pytest.mark.unit
async def test_latest_frame_buffer_overwrites_unread_frames() -> None:
    """Verify latest-frame-wins semantics prevent frame queue backlogs."""
    buf = LatestFrameBuffer()
    assert buf.put(_make_frame(1)) is False
    assert buf.put(_make_frame(2)) is True
    assert buf.put(_make_frame(3)) is True

    assert buf.total_received == 3
    assert buf.dropped_frames == 2

    latest = await buf.get_latest(timeout=0.1)
    assert latest is not None
    assert latest.frame_id == 3
    assert buf.has_pending() is False
    assert await buf.get_latest(timeout=0.01) is None


@pytest.mark.unit
def test_async_event_bus_drops_oldest_when_full() -> None:
    """Verify bounded event bus evicts oldest event under backpressure."""
    bus = AsyncEventBus(maxsize=2)
    assert bus.publish(AgentEvent(LoopName.OBSERVE, "a", 1)) is False
    assert bus.publish(AgentEvent(LoopName.OBSERVE, "b", 2)) is False
    assert bus.publish(AgentEvent(LoopName.OBSERVE, "c", 3)) is True

    assert bus.dropped_events == 1
    assert bus.qsize() == 2
    first = bus.get_nowait()
    second = bus.get_nowait()
    assert first is not None and first.event_type == "b"
    assert second is not None and second.event_type == "c"


@pytest.mark.unit
async def test_intent_versioning_and_interruption() -> None:
    """Verify new voice instructions bump intent_version and invalidate old ones."""
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    state = SharedState(budget_limiter=limiter)
    manager = IntentManager(state=state)

    first = await manager.submit_instruction("Open Notepad")
    assert first.version == 1
    assert await manager.is_current(1) is True

    second = await manager.submit_instruction("Wait, open Calculator instead")
    assert second.version == 2
    assert await manager.is_current(1) is False
    assert await manager.is_current(2) is True
