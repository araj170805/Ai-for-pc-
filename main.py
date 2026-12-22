"""SkyPilot AI command-line entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence

from app.core.config import ActionType, AppSettings, ConfigurationError, load_settings
from app.core.events import AsyncEventBus, LatestFrameBuffer, ScreenFrame, TranscriptEvent
from app.core.orchestrator import Orchestrator
from app.core.state import SessionBudgetLimiter, SharedState
from app.execution.controller import ExecutionController
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates, ScrollDirection
from app.intelligence.intent import IntentManager
from app.monitoring.logger import configure_logging
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import (
    AudioCaptureError,
    AudioObserver,
    AudioTranscriptionError,
    list_input_devices,
)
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
        "--list-audio-devices",
        action="store_true",
        help="List local microphone input devices and exit.",
    )
    parser.add_argument(
        "--listen-demo",
        action="store_true",
        help="Run local AudioObserver live demo (prompts for explicit mic activation).",
    )
    parser.add_argument(
        "--execute-dry-run",
        action="store_true",
        help="Validate a sample CommandBatch through ExecutionController in dry-run mode.",
    )
    parser.add_argument(
        "--activate-mic",
        action="store_true",
        help="Explicitly activate microphone for --listen-demo without prompt.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds for --observe-demo or --listen-demo.",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Override SCREEN_MONITOR_INDEX for --observe-demo.",
    )
    parser.add_argument(
        "--audio-device",
        default=None,
        help="Override AUDIO_DEVICE_ID (index or name substring) for --listen-demo.",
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


def _list_audio_devices_cli() -> int:
    try:
        devices = list_input_devices()
    except AudioCaptureError as exc:
        print(f"Audio device discovery error: {exc}", file=sys.stderr)
        return 1

    if not devices:
        print("No input audio devices found.")
        return 0

    print("Available local input audio devices:")
    for dev in devices:
        marker = " (default)" if dev.is_default else ""
        print(
            f"  [{dev.index}] {dev.name} | channels={dev.max_input_channels} | "
            f"default_sr={int(dev.default_samplerate)} Hz{marker}"
        )
    return 0


async def _run_listen_demo(
    settings: AppSettings,
    *,
    duration_seconds: float | None,
    explicit_opt_in: bool,
) -> int:
    """Run local voice perception demo safely without Gemini or desktop execution."""
    if not settings.audio_enabled and not explicit_opt_in:
        if not sys.stdin.isatty():
            print(
                "Microphone activation denied: AUDIO_ENABLED=false and no explicit opt-in "
                "(--activate-mic) provided in non-interactive mode.",
                file=sys.stderr,
            )
            return 2
        answer = input(
            "SkyPilot AI wants to activate your local microphone for --listen-demo "
            "(local VAD + faster-whisper only; no cloud upload or desktop execution). "
            "Proceed? [y/N]: "
        )
        if answer.strip().lower() not in ("y", "yes"):
            print("Microphone activation cancelled by user.")
            return 0
        explicit_opt_in = True

    budget_limiter = SessionBudgetLimiter(
        max_calls_per_minute=settings.ai_max_calls_per_minute,
        max_calls_per_session=settings.ai_max_calls_per_session,
        min_request_interval_seconds=settings.ai_min_request_interval_seconds,
    )
    shared_state = SharedState(budget_limiter=budget_limiter)
    intent_manager = IntentManager(state=shared_state)
    event_bus = AsyncEventBus(maxsize=64)
    metrics = MetricsCollector(enabled=True)

    observer = AudioObserver(
        settings=settings,
        intent_manager=intent_manager,
        event_bus=event_bus,
        metrics=metrics,
        allow_activation=explicit_opt_in,
    )

    def _on_transcript(event: TranscriptEvent) -> None:
        print(
            f"[intent_v={event.intent_version}] "
            f"lang={event.language or 'unknown'} | "
            f"seg={event.segment_duration_ms:.0f}ms | "
            f"stt={event.transcription_latency_ms:.1f}ms | "
            f"text={event.text!r}",
            flush=True,
        )

    print(
        "Starting SkyPilot AI local voice perception demo "
        f"(model={settings.whisper_model}, device={settings.whisper_device.value}, "
        f"vad={settings.vad_backend.value}, mic_status=activating). "
        "Note: non-cached Whisper models download locally on first speech segment. "
        "Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        stats = await observer.run(
            duration_seconds=duration_seconds,
            on_transcript=_on_transcript,
        )
    except (AudioCaptureError, AudioTranscriptionError) as exc:
        print(f"Voice perception error: {exc}", file=sys.stderr)
        return 1

    print(
        "\nListen summary: "
        f"mic_status={observer.microphone_status}, "
        f"blocks={stats.blocks_captured}, dropped={stats.blocks_dropped}, "
        f"segments={stats.segments_detected}, noise_discarded={stats.segments_discarded_noise}, "
        f"accepted={stats.transcripts_accepted}, rejected={stats.transcripts_rejected}, "
        f"duplicate={stats.transcripts_duplicate}, "
        f"avg_stt={stats.avg_transcription_latency_ms:.1f}ms",
        flush=True,
    )
    return 0


async def _run_execute_dry_run(settings: AppSettings) -> int:
    """Validate sample desktop commands in dry-run mode without moving mouse/keyboard."""
    metrics = MetricsCollector(enabled=True)
    controller = ExecutionController(settings=settings, metrics=metrics)
    try:
        sample_batch = CommandBatch(
            intent_version=1,
            explanation="Dry-run verification batch (no OS input).",
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=200, y=200),
                    reasoning_summary="Dry-run pointer bounds check",
                    intent_version=1,
                ),
                ComputerCommand(
                    action=ActionType.SCROLL,
                    scroll_direction=ScrollDirection.DOWN,
                    scroll_amount=120,
                    reasoning_summary="Dry-run scroll bounds check",
                    intent_version=1,
                ),
            ],
        )
        report = await controller.execute_batch(
            sample_batch,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            confirmed=True,
            dry_run=True,
        )
        print(
            json.dumps(
                {
                    "mode": "execute_dry_run",
                    "execution_enabled": settings.execution_enabled,
                    "dry_run_count": report.dry_run_count,
                    "rejected_count": report.rejected_count,
                    "executed_count": report.executed_count,
                    "results": [
                        {
                            "command_id": r.command_id,
                            "action": r.action.value,
                            "status": r.status.value,
                            "mapped_x": r.mapped_x,
                            "mapped_y": r.mapped_y,
                            "validation_latency_ms": round(r.validation_latency_ms, 4),
                        }
                        for r in report.results
                    ],
                },
                indent=2,
            )
        )
        return 0
    finally:
        controller.close()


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
    if args.audio_device is not None:
        parsed_dev: int | str = (
            int(args.audio_device)
            if args.audio_device.strip().isdigit()
            else args.audio_device.strip()
        )
        settings = settings.model_copy(update={"audio_device_id": parsed_dev})

    if args.check_config:
        print(json.dumps(settings.safe_summary(), indent=2))
        return 0

    if args.list_audio_devices:
        return _list_audio_devices_cli()

    if args.observe_demo:
        try:
            return asyncio.run(_run_observe_demo(settings, duration_seconds=args.duration))
        except KeyboardInterrupt:
            print("\nScreen observation demo interrupted by user; resources released.")
            return 0

    if args.listen_demo:
        try:
            return asyncio.run(
                _run_listen_demo(
                    settings,
                    duration_seconds=args.duration,
                    explicit_opt_in=args.activate_mic,
                )
            )
        except KeyboardInterrupt:
            print("\nVoice perception demo interrupted by user; microphone disabled.")
            return 0

    if args.execute_dry_run:
        return asyncio.run(_run_execute_dry_run(settings))

    return asyncio.run(_run_foundation(settings, json_logs=args.json_logs))


if __name__ == "__main__":
    raise SystemExit(main())
