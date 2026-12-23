"""Unit tests for cross-loop queue backpressure, coalescing, and event coordination."""

from __future__ import annotations

import asyncio

import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import (
    BoundedBatchQueue,
    EventType,
    InferenceRequest,
    LatestInferenceQueue,
)
from app.core.orchestrator import Orchestrator
from app.intelligence.commands import CommandBatch, ComputerCommand


@pytest.mark.unit
async def test_latest_inference_queue_coalesces_without_losing_instruction_priority() -> None:
    """Verify screen updates coalesce into 1 slot and preserve instruction triggers."""
    queue = LatestInferenceQueue()
    assert queue.qsize() == 0

    assert queue.put(InferenceRequest(intent_version=1, reason="user_instruction")) is False
    # Screen update for same version updates frame_id while preserving user_instruction reason
    assert (
        queue.put(InferenceRequest(intent_version=1, reason="screen_updated", frame_id=42)) is True
    )
    assert queue.qsize() == 1
    assert queue.replaced_requests == 1

    req = await queue.get(timeout=0.1)
    assert req is not None
    assert req.intent_version == 1
    assert req.reason == "user_instruction"
    assert req.frame_id == 42

    # Subsequent newer intent replaces older screen trigger completely
    queue.put(InferenceRequest(intent_version=1, reason="screen_updated", frame_id=43))
    queue.put(InferenceRequest(intent_version=2, reason="user_instruction", frame_id=43))
    req2 = queue.get_nowait()
    assert req2 is not None and req2.intent_version == 2


@pytest.mark.unit
async def test_bounded_batch_queue_evicts_oldest_and_wakes_on_shutdown() -> None:
    """Verify BoundedBatchQueue enforces maxsize=2 drop-oldest and instant wake()."""
    bq = BoundedBatchQueue(maxsize=2)
    b1 = CommandBatch(request_id="b1", intent_version=1, commands=[])
    b2 = CommandBatch(request_id="b2", intent_version=1, commands=[])
    b3 = CommandBatch(request_id="b3", intent_version=1, commands=[])

    assert bq.put(b1) is False
    assert bq.put(b2) is False
    assert bq.put(b3) is True
    assert bq.dropped_batches == 1
    assert bq.qsize() == 2

    first = bq.get_nowait()
    second = bq.get_nowait()
    assert isinstance(first, CommandBatch) and first.request_id == "b2"
    assert isinstance(second, CommandBatch) and second.request_id == "b3"

    waiter = asyncio.create_task(bq.get())
    await asyncio.sleep(0.01)
    bq.wake()
    assert await asyncio.wait_for(waiter, timeout=0.5) is None


@pytest.mark.unit
async def test_prune_stale_batches_and_shutdown_event_emission() -> None:
    """Verify stale batches are pruned on new intent and shutdown emits SYSTEM_SHUTDOWN."""
    settings = AppSettings(_env_file=None)
    orchestrator = Orchestrator(settings=settings, enable_screen_loop=False)

    await orchestrator.submit_instruction("Initial instruction")
    old_batch = CommandBatch(
        request_id="old",
        intent_version=1,
        commands=[
            ComputerCommand(
                action=ActionType.WAIT,
                wait_ms=100,
                reasoning_summary="old wait",
                intent_version=1,
            )
        ],
    )
    orchestrator.batch_queue.put(old_batch)
    await orchestrator.submit_instruction("New instruction")
    assert orchestrator.batch_queue.qsize() == 0
    assert orchestrator.metrics.get_counter("stale_batches_pruned") == 1

    await orchestrator.start()
    await orchestrator.stop()

    emitted_types: list[str] = []
    while True:
        ev = orchestrator.event_bus.get_nowait()
        if ev is None:
            break
        emitted_types.append(ev.event_type)

    assert EventType.USER_INSTRUCTION_UPDATED.value in emitted_types
    assert EventType.SYSTEM_SHUTDOWN.value in emitted_types
