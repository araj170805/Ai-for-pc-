"""Reproducible benchmark for Phase 4 ExecutionController validation and mocked dispatch.

Measures real ``time.perf_counter_ns()`` latencies for ActionValidator,
CoordinateMapper, mocked PyAutoGUI dispatch, and end-to-end ExecutionController
command processing without touching the real Windows desktop.

Usage:
    .venv\\Scripts\\python.exe benchmarks/execution_benchmark.py --iterations 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import UTC, datetime

from app.core.config import ActionType, AppSettings
from app.execution.controller import ExecutionController
from app.execution.results import ExecutionStatus
from app.intelligence.commands import ComputerCommand, Coordinates
from app.monitoring.metrics import MetricsCollector


class _NoOpPyAutoGUI:
    FAILSAFE = True
    PAUSE = 0.0

    def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        del x, y, button

    def doubleClick(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        del x, y, button

    def scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
        del clicks, x, y

    def write(self, message: str) -> None:
        del message

    def press(self, key: str) -> None:
        del key

    def keyDown(self, key: str) -> None:
        del key

    def keyUp(self, key: str) -> None:
        del key

    def mouseUp(self, button: str = "left") -> None:
        del button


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


async def run_benchmark(*, iterations: int) -> dict[str, object]:
    """Measure validation, mocked dispatch, and end-to-end execution latencies."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
        max_command_age_ms=10000,
    )
    metrics = MetricsCollector(enabled=True)
    controller = ExecutionController(
        settings=settings,
        metrics=metrics,
        backend_factory=lambda: _NoOpPyAutoGUI(),
    )

    val_ms: list[float] = []
    disp_ms: list[float] = []
    e2e_ms: list[float] = []

    try:
        for idx in range(iterations):
            cmd = ComputerCommand(
                action=ActionType.CLICK,
                coordinates=Coordinates(x=100 + (idx % 500), y=200),
                reasoning_summary="Benchmark click",
                intent_version=1,
            )
            res = await controller.execute_command(
                cmd,
                current_intent_version=1,
                screen_dimensions=(1920, 1080),
            )
            assert res.status == ExecutionStatus.EXECUTED
            val_ms.append(res.validation_latency_ms)
            disp_ms.append(res.dispatch_latency_ms)
            e2e_ms.append(res.execution_duration_ms)
    finally:
        controller.close()

    return {
        "benchmark_mode": "mocked_execution_pipeline",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "iterations": iterations,
        "actions_executed": metrics.get_counter("actions_executed"),
        "actions_failed": metrics.get_counter("actions_failed"),
        "actions_rejected": metrics.get_counter("actions_rejected"),
        "validation_latency_ms": _summary(val_ms),
        "mocked_dispatch_latency_ms": _summary(disp_ms),
        "end_to_end_latency_ms": _summary(e2e_ms),
        "real_os_automation_latency_ms": "NOT MEASURED (mocked PyAutoGUI used)",
    }


def main() -> int:
    """Parse CLI arguments and run the mocked Phase 4 execution benchmark."""
    parser = argparse.ArgumentParser(description="SkyPilot AI Phase 4 Execution Benchmark")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_benchmark(iterations=args.iterations)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
