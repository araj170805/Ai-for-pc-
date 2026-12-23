"""Reproducible benchmark for Phase 5 four-loop Orchestrator coordination.

Measures real ``time.perf_counter_ns()`` latencies on mocked four-loop components:
- Event delivery latency (AsyncEventBus publish -> get)
- Queue coalescing & batch pruning latency
- Mocked four-loop throughput (frame -> instruction -> mocked Gemini -> mocked execution)
- Shutdown & cancellation response latency

Real Windows hardware capture, live Whisper STT, live Gemini network latency, and
real OS mouse/keyboard dispatch are NOT MEASURED here.

Usage:
    .venv\\Scripts\\python.exe benchmarks/orchestrator_benchmark.py --iterations 50
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import time
from datetime import UTC, datetime
from typing import Any

from app.core.config import AppSettings
from app.core.events import (
    AgentEvent,
    AsyncEventBus,
    ChangeLevel,
    EventType,
    InferenceRequest,
    LatestInferenceQueue,
    LoopName,
    ScreenFrame,
)
from app.core.orchestrator import Orchestrator
from app.execution.controller import ExecutionController
from app.intelligence.gemini import GeminiClient
from PIL import Image


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "avg": round(statistics.fmean(ordered), 4),
        "p50": round(_percentile(ordered, 50.0), 4),
        "p95": round(_percentile(ordered, 95.0), 4),
        "max": round(ordered[-1], 4),
    }


class _MockSDK:
    def __init__(self) -> None:
        self.aio = type("_Aio", (), {"models": self})()
        self._payload = json.dumps(
            {
                "status": "ready",
                "explanation": "Click benchmark target",
                "commands": [
                    {
                        "action": "click",
                        "coordinates": {"x": 100, "y": 100},
                        "reasoning_summary": "Click",
                    }
                ],
            }
        )

    async def generate_content(self, **kwargs: Any) -> Any:
        del kwargs
        return type("_R", (), {"text": self._payload, "parsed": None, "usage_metadata": None})()


class _NoOpGui:
    FAILSAFE = True
    PAUSE = 0.0

    def click(self, **kwargs: Any) -> None:
        del kwargs


async def run_benchmark(*, iterations: int) -> dict[str, object]:
    """Run synthetic four-loop orchestration latency and throughput benchmarks."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    # 1. Event bus & inference queue delivery latency
    bus = AsyncEventBus(maxsize=64)
    iq = LatestInferenceQueue()
    event_delivery_ms: list[float] = []
    queue_ops_ms: list[float] = []

    for idx in range(iterations):
        t0 = time.perf_counter_ns()
        bus.publish(AgentEvent(LoopName.OBSERVE, EventType.SCREEN_FRAME_UPDATED.value, idx))
        _ = await bus.get()
        event_delivery_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        t1 = time.perf_counter_ns()
        iq.put(InferenceRequest(intent_version=idx + 1, reason="user_instruction", frame_id=idx))
        _ = await iq.get()
        queue_ops_ms.append((time.perf_counter_ns() - t1) / 1_000_000.0)

    # 2. Mocked 4-loop end-to-end throughput + cancellation/shutdown latency
    img = Image.new("RGB", (640, 360), color=(30, 90, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyOrchBenchmarkMockKey1234567890",
        gemini_model="mock-model",
        ai_max_calls_per_minute=min(120, max(60, iterations + 10)),
        ai_max_calls_per_session=max(100, iterations + 10),
        ai_min_request_interval_seconds=0.0,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
        frame_max_age_ms=60000,
    )
    orch = Orchestrator(settings=settings, enable_screen_loop=False)
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=lambda *a: _MockSDK(),
    )
    orch.execution_controller = ExecutionController(
        settings=settings,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        backend_factory=lambda: _NoOpGui(),
    )

    await orch.start()
    throughput_start_ns = time.perf_counter_ns()

    for idx in range(1, iterations + 1):
        frame = ScreenFrame(
            frame_id=idx,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=100.0,
            image_hash=f"bench-frame-{idx}",
            image_bytes=png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
        )
        await orch._handle_observed_frame(frame)
        await orch.submit_instruction(f"Click item {idx}")
        while orch.metrics.get_counter("actions_executed") < idx:
            await asyncio.sleep(0.001)

    throughput_s = max(1e-9, (time.perf_counter_ns() - throughput_start_ns) / 1_000_000_000.0)

    cancel_start_ns = time.perf_counter_ns()
    orch.request_shutdown("benchmark_complete")
    await orch.stop()
    shutdown_ms = (time.perf_counter_ns() - cancel_start_ns) / 1_000_000.0

    return {
        "benchmark_mode": "mocked_four_loop_orchestrator",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "iterations": iterations,
        "event_delivery_latency_ms": _summary(event_delivery_ms),
        "queue_processing_latency_ms": _summary(queue_ops_ms),
        "mocked_cycles_per_second": round(iterations / throughput_s, 2),
        "actions_executed": orch.metrics.get_counter("actions_executed"),
        "shutdown_and_cancel_latency_ms": round(shutdown_ms, 4),
        "real_hardware_pipeline_latency_ms": "NOT MEASURED (mocked capture/STT/Gemini/PyAutoGUI)",
    }


def main() -> int:
    """Parse CLI args and execute the mocked orchestrator benchmark."""
    parser = argparse.ArgumentParser(description="SkyPilot AI Phase 5 Orchestrator Benchmark")
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_benchmark(iterations=args.iterations)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
