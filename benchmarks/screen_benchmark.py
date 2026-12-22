"""Reproducible benchmark script for the SkyPilot AI Screen Perception Engine.

Separates deterministic synthetic/mock benchmarks (`--mode mock`) from real
Windows display capture benchmarks (`--mode hardware`). Never fabricates numbers.

Usage:
    .venv\\Scripts\\python.exe benchmarks/screen_benchmark.py --mode mock --iterations 100
    .venv\\Scripts\\python.exe benchmarks/screen_benchmark.py --mode hardware --iterations 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from app.core.config import AppSettings
from app.core.events import LatestFrameBuffer
from app.perception.screen import ScreenCaptureError, ScreenObserver


class _BenchmarkFakeMSS:
    """Deterministic in-memory MSS stub for synthetic pipeline overhead benchmarks."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": width, "height": height},
            {"left": 0, "top": 0, "width": width, "height": height},
        ]
        self._frame_a = np.full((height, width, 4), 40, dtype=np.uint8)
        self._frame_a[:, :, 3] = 255
        self._frame_b = self._frame_a.copy()
        self._frame_b[100:500, 100:600, :3] = 220
        self._toggle = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self._toggle = not self._toggle
        return self._frame_a if self._toggle else self._frame_b

    def close(self) -> None:
        return None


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


async def run_benchmark(
    *,
    mode: str,
    iterations: int,
    fps: int,
    monitor_index: int,
    encode_format: str,
) -> dict[str, object]:
    """Execute the requested screen perception benchmark and collect real timings."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    settings = AppSettings(
        _env_file=None,
        screen_monitor_index=monitor_index,
        screen_capture_fps=fps,
        screen_change_threshold=2.0,
    )
    buffer = LatestFrameBuffer()
    mss_factory = (lambda: _BenchmarkFakeMSS()) if mode == "mock" else None
    observer = ScreenObserver(
        settings=settings,
        frame_buffer=buffer,
        mss_factory=mss_factory,
        encode_format=encode_format,
    )

    capture_latencies_ms: list[float] = []
    process_latencies_ms: list[float] = []

    await observer.initialize()
    wall_start_ns = time.perf_counter_ns()
    cpu_start_ns = time.process_time_ns()

    try:
        for _ in range(iterations):
            frame = await observer.capture_once(publish=True)
            capture_latencies_ms.append(frame.capture_latency_ms)
            process_latencies_ms.append(frame.processing_latency_ms)
    finally:
        await observer.close()

    wall_elapsed_s = max(1e-9, (time.perf_counter_ns() - wall_start_ns) / 1_000_000_000.0)
    cpu_elapsed_s = max(0.0, (time.process_time_ns() - cpu_start_ns) / 1_000_000_000.0)

    sorted_cap = sorted(capture_latencies_ms)
    sorted_proc = sorted(process_latencies_ms)
    effective_fps = iterations / wall_elapsed_s

    return {
        "benchmark_mode": mode,
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "iterations": iterations,
        "monitor_index": monitor_index,
        "encode_format": encode_format,
        "resolution": (
            f"{observer.latest_frame.width}x{observer.latest_frame.height}"
            if observer.latest_frame is not None
            else "unknown"
        ),
        "wall_elapsed_s": round(wall_elapsed_s, 4),
        "cpu_elapsed_s": round(cpu_elapsed_s, 4),
        "effective_fps": round(effective_fps, 2),
        "capture_latency_ms": {
            "avg": round(statistics.fmean(sorted_cap), 3),
            "p50": round(_percentile(sorted_cap, 50.0), 3),
            "p95": round(_percentile(sorted_cap, 95.0), 3),
            "max": round(sorted_cap[-1], 3),
        },
        "processing_latency_ms": {
            "avg": round(statistics.fmean(sorted_proc), 3),
            "p50": round(_percentile(sorted_proc, 50.0), 3),
            "p95": round(_percentile(sorted_proc, 95.0), 3),
            "max": round(sorted_proc[-1], 3),
        },
        "frame_replacements": buffer.dropped_frames,
        "total_published": buffer.total_received,
    }


def main() -> int:
    """Parse CLI args, run the benchmark, and optionally persist real results."""
    parser = argparse.ArgumentParser(description="SkyPilot AI Screen Perception Benchmark")
    parser.add_argument(
        "--mode",
        choices=("mock", "hardware"),
        default="mock",
        help="Benchmark mode: 'mock' (synthetic in-memory) or 'hardware' (real MSS capture).",
    )
    parser.add_argument("--iterations", type=int, default=60, help="Frames to capture.")
    parser.add_argument("--fps", type=int, default=30, help="Configured observer FPS.")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (1 = primary).")
    parser.add_argument(
        "--encode-format",
        choices=("jpeg", "png", "none"),
        default="jpeg",
        help="Encoding format for published frames.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save measured results to artifacts/screen_benchmark_<mode>.json.",
    )
    args = parser.parse_args()

    try:
        result = asyncio.run(
            run_benchmark(
                mode=args.mode,
                iterations=args.iterations,
                fps=args.fps,
                monitor_index=args.monitor,
                encode_format=args.encode_format,
            )
        )
    except ScreenCaptureError as exc:
        print(f"Benchmark failed ({args.mode}): {exc}")
        return 1

    print(json.dumps(result, indent=2))

    if args.save_json:
        out_path = Path("artifacts") / f"screen_benchmark_{args.mode}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved real benchmark output to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
