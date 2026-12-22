"""SkyPilot AI command-line entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence

from app.core.config import AppSettings, ConfigurationError, load_settings
from app.core.events import LatestFrameBuffer, ScreenFrame
from app.core.orchestrator import Orchestrator
from app.monitoring.logger import configure_logging
from app.monitoring.metrics import MetricsCollector
from app.perception.screen import ScreenCaptureError, ScreenObserver


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for SkyPilot AI."""
    parser = argparse.ArgumentParser(
        prog="skypilot-ai",
        description="SkyPilot AI — Real-time Multimodal Computer-Use AI Agent.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to the .env configuration file (default: .env).",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration, print redacted summary, and exit.",
    )
    parser.add_argument(
        "--observe-demo",
        action="store_true",
        help="Run local ScreenObserver live demo until Ctrl+C (no Gemini, no execution).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds for --observe-demo (default: run until Ctrl+C).",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Override SCREEN_MONITOR_INDEX for --observe-demo.",
    )
    parser.add_argument(
        "--json-logs",
        action="store_true",
        help="Emit structured JSON log lines to stdout/stderr.",
    )
    return parser


async def _run_foundation(settings: AppSettings, *, json_logs: bool) -> int:
    logger = configure_logging(
        level=settings.log_level.value,
        json_format=json_logs,
        secrets=settings.secret_values(),
    )
    orchestrator = Orchestrator(settings=settings, logger=logger)
    await orchestrator.start_dry_run()
    return 0


async def _run_observe_demo(settings: AppSettings, *, duration_seconds: float | None) -> int:
    """Run local screen observation demo safely without AI or desktop control."""
    metrics = MetricsCollector(enabled=True)
    buffer = LatestFrameBuffer()
    observer = ScreenObserver(settings=settings, metrics=metrics, frame_buffer=buffer)
    start_ns = time.perf_counter_ns()

    def _on_frame(frame: ScreenFrame) -> None:
        elapsed_s = max(1e-9, (time.perf_counter_ns() - start_ns) / 1_000_000_000.0)
        effective_fps = frame.frame_id / elapsed_s
        changed_label = "CHANGED" if frame.change_level.value == "significant" else "FILTERED"
        print(
            f"[frame={frame.frame_id:04d}] "
            f"{frame.width}x{frame.height} mon={frame.monitor_index} | "
            f"fps={effective_fps:5.2f} | "
            f"{changed_label:<8s} ({frame.change_level.value:<11s}, {frame.change_score:6.2f}%) | "
            f"cap={frame.capture_latency_ms:6.2f}ms proc={frame.processing_latency_ms:6.2f}ms | "
            f"replaced={buffer.dropped_frames}",
            flush=True,
        )

    print(
        "Starting SkyPilot AI local screen observation demo "
        f"(monitor={settings.screen_monitor_index}, target_fps={settings.screen_capture_fps}, "
        f"threshold={settings.screen_change_threshold}%). Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        stats = await observer.run(duration_seconds=duration_seconds, on_frame=_on_frame)
    except ScreenCaptureError as exc:
        print(f"Screen capture error: {exc}", file=sys.stderr)
        return 1

    print(
        "\nObservation summary: "
        f"captured={stats.frames_captured}, published={stats.frames_published}, "
        f"unchanged={stats.frames_unchanged}, minor={stats.frames_minor_change}, "
        f"significant={stats.frames_significant_change}, replaced={stats.frames_replaced}, "
        f"effective_fps={stats.effective_fps:.2f}, "
        f"avg_cap={stats.avg_capture_latency_ms:.2f}ms, "
        f"avg_proc={stats.avg_processing_latency_ms:.2f}ms",
        flush=True,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Load configuration, validate safety boundaries, and dispatch CLI command."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        settings = load_settings(env_file=args.env_file)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.monitor is not None:
        settings = settings.model_copy(update={"screen_monitor_index": args.monitor})

    if args.check_config:
        print(json.dumps(settings.safe_summary(), indent=2))
        return 0

    if args.observe_demo:
        try:
            return asyncio.run(_run_observe_demo(settings, duration_seconds=args.duration))
        except KeyboardInterrupt:
            print("\nScreen observation demo interrupted by user; resources released.")
            return 0

    return asyncio.run(_run_foundation(settings, json_logs=args.json_logs))


if __name__ == "__main__":
    raise SystemExit(main())
