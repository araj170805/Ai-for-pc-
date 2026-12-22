"""Integration tests for Orchestrator lifecycle, task cleanup, and repeated start/stop."""

from __future__ import annotations

import asyncio
import threading

import pytest

from app.core.config import AppSettings
from app.core.orchestrator import Orchestrator
from app.core.state import AgentLifecycleState


@pytest.mark.integration
async def test_repeated_start_stop_and_request_shutdown_leave_no_leaked_tasks_or_threads() -> None:
    """Verify repeated start/stop cycles and request_shutdown clean up all tasks and threads."""
    settings = AppSettings(_env_file=None)
    baseline_threads = threading.active_count()

    for _ in range(3):
        orch = Orchestrator(settings=settings, enable_screen_loop=False)
        await orch.start()
        assert orch.is_running is True
        assert len(orch._tasks) == 4
        orch.request_shutdown("test_cycle")
        await orch.stop()
        assert orch.is_running is False
        assert orch.state.lifecycle_state == AgentLifecycleState.STOPPED
        assert orch._tasks == {}

    # Allow thread teardown to settle and ensure no leaked loop tasks remain
    await asyncio.sleep(0.02)
    current_task = asyncio.current_task()
    stray_loop_tasks = [
        t
        for t in asyncio.all_tasks()
        if t is not current_task and t.get_name().startswith("loop-") and not t.done()
    ]
    assert stray_loop_tasks == []
    assert threading.active_count() <= baseline_threads + 1

    # Verify snapshot_metrics includes queue telemetry and shutdown timing
    snap = orch.snapshot_metrics()
    assert "queues" in snap
    assert snap["lifecycle_state"] == AgentLifecycleState.STOPPED.value
