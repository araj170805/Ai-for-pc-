"""SkyPilot AI command-line entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from app.core.config import (
    _PLACEHOLDER_VALUES,
    ActionType,
    AppSettings,
    ConfigurationError,
    load_settings,
)
from app.core.events import (
    AsyncEventBus,
    EventType,
    LatestFrameBuffer,
    ScreenFrame,
    TranscriptEvent,
)
from app.core.orchestrator import Orchestrator
from app.core.state import SessionBudgetLimiter, SharedState
from app.execution.controller import ConfirmationCallback, ExecutionController
from app.execution.coordinates import (
    MonitorGeometry,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
)
from app.execution.emergency import EmergencyStopController
from app.execution.results import VerificationStatus
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates, ScrollDirection
from app.intelligence.gemini import GeminiClient
from app.intelligence.intent import IntentManager
from app.monitoring.logger import configure_logging, redact_text
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import (
    AudioCaptureError,
    AudioObserver,
    AudioTranscriptionError,
    _default_input_stream_factory,
    list_input_devices,
    resolve_input_device,
)
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate, WindowTextObservation
from app.perception.screen import ScreenCaptureError, ScreenObserver
from pydantic import SecretStr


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
        "--listen-diagnostic",
        action="store_true",
        help="Run read-only live audio/VAD telemetry diagnostic (45s default; no AI/execution).",
    )
    parser.add_argument(
        "--execute-dry-run",
        action="store_true",
        help="Validate a sample CommandBatch through ExecutionController in dry-run mode.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run the unified interactive four-loop Orchestrator with safe defaults.",
    )
    parser.add_argument(
        "--enable-screen",
        action="store_true",
        help="Request explicit screen observation activation in --interactive mode.",
    )
    parser.add_argument(
        "--enable-audio",
        action="store_true",
        help="Request explicit microphone activation in --interactive mode.",
    )
    parser.add_argument(
        "--enable-ai",
        action="store_true",
        help="Request explicit Gemini inference activation in --interactive mode.",
    )
    parser.add_argument(
        "--enable-execution",
        action="store_true",
        help="Request explicit live desktop execution opt-in in --interactive mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run --interactive execution loop in dry-run mode (no real desktop input).",
    )
    parser.add_argument(
        "--instruction",
        default=None,
        help="Optional initial instruction to submit once in --interactive mode.",
    )
    parser.add_argument(
        "--demo-mock",
        action="store_true",
        help="Run offline Notepad 4-loop demonstration using mocked hardware/SDK (zero OS/API IO).",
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
        help="Optional duration in seconds for demos or --interactive.",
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
        # Warm up Whisper and VAD before opening the timed capture stream so model load
        # time never counts against --duration.
        await observer.transcriber.initialize()
        observer.vad._ensure_runner()
        active_dev = await observer.initialize()
        first_frame = await observer.audio_buffer.get(timeout=2.0)
        if first_frame is None:
            raise AudioCaptureError(
                f"Microphone stream '{active_dev.name}' opened but produced no audio blocks."
            )
        await observer.process_frame(first_frame, on_transcript=_on_transcript)
        print(
            f"MICROPHONE ACTIVE — SPEAK NOW "
            f"(device=[{active_dev.index}] {active_dev.name}, "
            f"capture_sr={observer._capture_sample_rate}Hz, "
            f"process_sr={settings.audio_sample_rate}Hz)",
            flush=True,
        )
        stats = await observer.run(
            duration_seconds=duration_seconds,
            on_transcript=_on_transcript,
        )
    except (AudioCaptureError, AudioTranscriptionError) as exc:
        print(f"Voice perception error: {exc}", file=sys.stderr)
        return 1
    finally:
        await observer.close()

    print(
        "\nListen summary: "
        f"stream_was_active={observer._stream_activated_during_run}, "
        f"mic_status_after_close={observer.microphone_status}, "
        f"blocks={stats.blocks_captured}, dropped={stats.blocks_dropped}, "
        f"segments={stats.segments_detected}, noise_discarded={stats.segments_discarded_noise}, "
        f"accepted={stats.transcripts_accepted}, rejected={stats.transcripts_rejected}, "
        f"duplicate={stats.transcripts_duplicate}, "
        f"avg_cap={stats.avg_capture_latency_ms:.2f}ms, "
        f"avg_vad={stats.avg_processing_latency_ms:.2f}ms, "
        f"avg_stt={stats.avg_transcription_latency_ms:.1f}ms",
        flush=True,
    )
    return 0


async def _run_listen_diagnostic(
    settings: AppSettings,
    *,
    duration_seconds: float | None,
    explicit_opt_in: bool,
    observer: AudioObserver | None = None,
    startup_timeout_seconds: float = 30.0,
    first_frame_timeout_seconds: float = 3.0,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run read-only 45-second audio, resampling, and VAD diagnostic without Gemini/OS IO."""
    if not settings.audio_enabled and not explicit_opt_in:
        if not sys.stdin.isatty():
            print(
                "Microphone activation denied: AUDIO_ENABLED=false and no explicit opt-in "
                "(--activate-mic) provided in non-interactive mode.",
                file=sys.stderr,
            )
            return 2
        answer = input(
            "SkyPilot AI wants to activate your local microphone for --listen-diagnostic "
            "(in-memory only; no audio saved, no Gemini, no desktop execution). Proceed? [y/N]: "
        )
        if answer.strip().lower() not in ("y", "yes"):
            output_fn("Audio diagnostic cancelled by user.")
            return 0
        explicit_opt_in = True

    safe_settings = settings.model_copy(update={"ai_enabled": False, "execution_enabled": False})
    effective_duration = 45.0 if duration_seconds is None else duration_seconds
    if observer is None:
        budget_limiter = SessionBudgetLimiter(
            max_calls_per_minute=safe_settings.ai_max_calls_per_minute,
            max_calls_per_session=safe_settings.ai_max_calls_per_session,
            min_request_interval_seconds=safe_settings.ai_min_request_interval_seconds,
        )
        shared_state = SharedState(budget_limiter=budget_limiter)
        intent_manager = IntentManager(state=shared_state)
        event_bus = AsyncEventBus(maxsize=64)
        metrics = MetricsCollector(enabled=True)
        observer = AudioObserver(
            settings=safe_settings,
            intent_manager=intent_manager,
            event_bus=event_bus,
            metrics=metrics,
            allow_activation=explicit_opt_in,
        )

    startup_t0 = time.perf_counter()

    def _log_step(msg: str) -> None:
        wall = time.strftime("%H:%M:%S")
        delta_ms = (time.perf_counter() - startup_t0) * 1000.0
        output_fn(f"[{wall} +{delta_ms:7.1f}ms] {msg}")

    def _on_transcript(event: TranscriptEvent) -> None:
        output_fn(
            f"[transcript intent_v={event.intent_version}] "
            f"lang={event.language or 'unknown'} | seg={event.segment_duration_ms:.0f}ms | "
            f"stt={event.transcription_latency_ms:.1f}ms | text={event.text!r}"
        )

    output_fn(
        f"Preparing audio diagnostic (model={safe_settings.whisper_model}, "
        f"device={safe_settings.whisper_device.value}, vad={safe_settings.vad_backend.value}, "
        f"vad_threshold={safe_settings.vad_threshold}, ai_enabled=False, execution_enabled=False)"
    )
    done_event = asyncio.Event()
    reporter_task: asyncio.Task[None] | None = None
    try:
        _log_step("START Whisper initialization")
        try:
            dev_name, compute = await asyncio.wait_for(
                observer.transcriber.initialize(),
                timeout=startup_timeout_seconds,
            )
        except TimeoutError as exc:
            raise AudioTranscriptionError(
                f"Whisper initialization timed out after {startup_timeout_seconds:.1f}s."
            ) from exc
        _log_step(f"DONE  Whisper initialization (runtime={dev_name}/{compute})")

        _log_step("START Whisper warmup")
        try:
            warm_ms = await asyncio.wait_for(
                observer.transcriber.warmup(),
                timeout=startup_timeout_seconds,
            )
        except TimeoutError as exc:
            raise AudioTranscriptionError(
                f"Whisper warmup timed out after {startup_timeout_seconds:.1f}s."
            ) from exc
        _log_step(f"DONE  Whisper warmup ({warm_ms:.1f}ms)")

        _log_step("START Silero VAD initialization")
        try:
            await asyncio.wait_for(
                asyncio.to_thread(observer.vad._ensure_runner),
                timeout=startup_timeout_seconds,
            )
        except TimeoutError as exc:
            raise AudioCaptureError(
                f"VAD initialization timed out after {startup_timeout_seconds:.1f}s."
            ) from exc
        _log_step(f"DONE  Silero VAD initialization (backend={observer.vad.backend_name})")

        _log_step(f"START Audio device resolution (requested={safe_settings.audio_device_id!r})")
        if (
            observer._stream_factory is _default_input_stream_factory
            or observer._sounddevice_module is not None
        ):
            resolved_dev = await asyncio.wait_for(
                asyncio.to_thread(
                    resolve_input_device,
                    safe_settings.audio_device_id,
                    sounddevice_module=observer._sounddevice_module,
                ),
                timeout=startup_timeout_seconds,
            )
            _log_step(f"DONE  Audio device resolution ([{resolved_dev.index}] {resolved_dev.name})")
        else:
            _log_step("DONE  Audio device resolution (injected test stream factory)")

        _log_step("START PortAudio stream opening")
        try:
            active_dev = await asyncio.wait_for(
                observer.initialize(),
                timeout=startup_timeout_seconds,
            )
        except TimeoutError as exc:
            raise AudioCaptureError(
                f"PortAudio stream opening timed out after {startup_timeout_seconds:.1f}s."
            ) from exc
        _log_step(
            f"DONE  PortAudio stream opening (device=[{active_dev.index}] {active_dev.name}, "
            f"capture_sr={observer._capture_sample_rate}Hz)"
        )

        _log_step(
            f"START Waiting for first AudioFrame (timeout={first_frame_timeout_seconds:.1f}s)"
        )
        try:
            first_frame = await asyncio.wait_for(
                observer.audio_buffer.get(timeout=first_frame_timeout_seconds),
                timeout=first_frame_timeout_seconds + 0.5,
            )
        except TimeoutError:
            first_frame = None
        if first_frame is None:
            raise AudioCaptureError(
                f"Microphone stream '{active_dev.name}' opened but delivered no audio blocks "
                f"within {first_frame_timeout_seconds:.1f}s."
            )
        _log_step(
            f"DONE  First AudioFrame arrived (frame_id={first_frame.frame_id}, "
            f"samples={first_frame.samples.shape[0]}@{first_frame.sample_rate}Hz)"
        )

        await observer.process_frame(first_frame, on_transcript=_on_transcript)
        started_ns = time.perf_counter_ns()
        output_fn(
            f"MICROPHONE ACTIVE — SPEAK NOW "
            f"(device=[{active_dev.index}] {active_dev.name}, "
            f"capture_sr={observer._capture_sample_rate}Hz, "
            f"process_sr={safe_settings.audio_sample_rate}Hz, "
            f"window={effective_duration:.0f}s)"
        )

        async def _periodic_reporter() -> None:
            while not done_event.is_set():
                try:
                    await asyncio.wait_for(done_event.wait(), timeout=5.0)
                    break
                except TimeoutError:
                    elapsed_s = (time.perf_counter_ns() - started_ns) / 1_000_000_000.0
                    diag_snap = observer.get_diagnostic_summary()
                    output_fn(
                        f"[diag t={elapsed_s:4.1f}s] blocks={diag_snap.blocks_captured} "
                        f"drops={diag_snap.blocks_dropped} "
                        f"raw_rms_max={diag_snap.raw_rms_max:.6f} "
                        f"raw_peak_max={diag_snap.raw_peak_max:.6f} "
                        f"proc_rms_max={diag_snap.processed_rms_max:.6f} "
                        f"proc_peak_max={diag_snap.processed_peak_max:.6f} "
                        f"max_vad={diag_snap.max_vad_probability:.3f} "
                        f"speech_blocks={diag_snap.speech_blocks} "
                        f"non_finite={diag_snap.non_finite_samples} "
                        f"clip={diag_snap.clipped_samples}"
                    )

        reporter_task = asyncio.create_task(_periodic_reporter(), name="audio-diag-reporter")
        stats = await observer.run(
            duration_seconds=effective_duration,
            on_transcript=_on_transcript,
        )
        diag = observer.get_diagnostic_summary()
    except (AudioCaptureError, AudioTranscriptionError) as exc:
        _log_step(f"ERROR Audio diagnostic aborted: {exc}")
        print(f"Audio diagnostic error: {exc}", file=sys.stderr)
        return 1
    finally:
        done_event.set()
        if reporter_task is not None and not reporter_task.done():
            reporter_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reporter_task
        await asyncio.shield(observer.close())

    print("\n=== Audio Diagnostic Summary (In-Memory Only, AI=OFF, EXECUTE=OFF) ===", flush=True)
    print(
        json.dumps(
            {
                "device_name": diag.device_name,
                "capture_sample_rate": diag.capture_sample_rate,
                "process_sample_rate": diag.process_sample_rate,
                "stream_activated_during_run": diag.stream_activated_during_run,
                "post_close_mic_status": diag.post_close_mic_status,
                "non_silent_audio_detected": diag.non_silent_audio_detected,
                "blocks_captured": diag.blocks_captured,
                "blocks_dropped": diag.blocks_dropped,
                "raw_rms_avg": round(diag.raw_rms_avg, 6),
                "raw_rms_max": round(diag.raw_rms_max, 6),
                "raw_peak_max": round(diag.raw_peak_max, 6),
                "processed_rms_avg": round(diag.processed_rms_avg, 6),
                "processed_rms_max": round(diag.processed_rms_max, 6),
                "processed_peak_max": round(diag.processed_peak_max, 6),
                "max_vad_probability": round(diag.max_vad_probability, 4),
                "vad_threshold": diag.vad_threshold,
                "speech_blocks": diag.speech_blocks,
                "vad_blocks_evaluated": diag.vad_blocks_evaluated,
                "non_finite_samples": diag.non_finite_samples,
                "clipped_samples": diag.clipped_samples,
                "segments_detected": stats.segments_detected,
                "segments_discarded_noise": stats.segments_discarded_noise,
                "transcripts_accepted": stats.transcripts_accepted,
                "transcripts_rejected": stats.transcripts_rejected,
                "avg_capture_latency_ms": round(stats.avg_capture_latency_ms, 3),
                "avg_vad_latency_ms": round(stats.avg_processing_latency_ms, 3),
                "avg_stt_latency_ms": round(stats.avg_transcription_latency_ms, 2),
                "diagnosis_code": diag.diagnosis_code,
                "diagnosis_detail": diag.diagnosis_detail,
            },
            indent=2,
        ),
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

    if args.listen_diagnostic:
        try:
            return asyncio.run(
                _run_listen_diagnostic(
                    settings,
                    duration_seconds=args.duration,
                    explicit_opt_in=args.activate_mic,
                )
            )
        except KeyboardInterrupt:
            print("\nAudio diagnostic interrupted by user; microphone disabled.")
            return 0

    if args.execute_dry_run:
        return asyncio.run(_run_execute_dry_run(settings))

    if args.demo_mock:
        try:
            return asyncio.run(run_mock_demo(settings, json_logs=args.json_logs))
        except KeyboardInterrupt:
            print("\nMocked demonstration interrupted by user; resources released.")
            return 0

    if args.interactive:
        try:
            return asyncio.run(
                run_interactive_session(
                    settings,
                    enable_screen=args.enable_screen,
                    enable_audio=args.enable_audio,
                    enable_ai=args.enable_ai,
                    enable_execution=args.enable_execution,
                    dry_run=args.dry_run,
                    duration_seconds=args.duration,
                    instruction=args.instruction,
                    json_logs=args.json_logs,
                )
            )
        except KeyboardInterrupt:
            print("\nInteractive session interrupted by user; resources released.")
            return 0
        except ConfigurationError as exc:
            print(f"Interactive configuration error: {exc}", file=sys.stderr)
            return 2

    return asyncio.run(_run_foundation(settings, json_logs=args.json_logs))


def _read_win_tty_line_cancellable(
    prompt: str,
    *,
    cancel_event: threading.Event,
    timeout_seconds: float | None = None,
) -> str:
    """Read a line from Windows interactive console without blocking shutdown indefinitely."""
    import msvcrt

    sys.stdout.write(prompt)
    sys.stdout.flush()
    chars: list[str] = []
    deadline = time.perf_counter() + timeout_seconds if timeout_seconds is not None else None
    while not cancel_event.is_set():
        if deadline is not None and time.perf_counter() >= deadline:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return ""
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(chars)
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch in ("\x08", "\x7f"):
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            chars.append(ch)
            sys.stdout.write(ch)
            sys.stdout.flush()
        time.sleep(0.05)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return ""


def _prompt_yes_no(
    prompt: str,
    *,
    input_fn: Callable[[str], str],
    cancel_event: threading.Event | None = None,
    timeout_seconds: float | None = None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return False
    try:
        if (
            cancel_event is not None
            and input_fn is input
            and sys.platform == "win32"
            and sys.stdin.isatty()
        ):
            answer = _read_win_tty_line_cancellable(
                prompt,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )
        else:
            answer = input_fn(prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def resolve_interactive_settings(
    base_settings: AppSettings,
    *,
    enable_screen: bool = False,
    enable_audio: bool = False,
    enable_ai: bool = False,
    enable_execution: bool = False,
    dry_run: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[AppSettings, bool]:
    """Return safe interactive AppSettings + screen_enabled after explicit opt-in prompts.

    Every capability starts DISABLED regardless of ambient `.env` values and is enabled
    only if both requested via explicit flag and confirmed interactively by the user.
    Enabling AI never enables desktop execution automatically.
    """
    screen_active = False
    if enable_screen:
        screen_active = _prompt_yes_no(
            "Confirm enabling Screen Observation (OBSERVE)? [y/N]: ",
            input_fn=input_fn,
        )
        if not screen_active:
            output_fn("Screen observation kept DISABLED by user choice.")

    audio_active = False
    if enable_audio:
        audio_active = _prompt_yes_no(
            "Confirm activating local Microphone capture (LISTEN; no cloud upload)? [y/N]: ",
            input_fn=input_fn,
        )
        if not audio_active:
            output_fn("Microphone capture kept DISABLED by user choice.")

    ai_active = False
    if enable_ai:
        key_val = (base_settings.get_gemini_api_key_value() or "").strip()
        if not key_val or key_val.lower() in _PLACEHOLDER_VALUES:
            raise ConfigurationError(
                "AI activation requested (--enable-ai), but GEMINI_API_KEY is missing or "
                "contains a placeholder value."
            )
        if not base_settings.gemini_model.strip():
            raise ConfigurationError(
                "AI activation requested (--enable-ai), but GEMINI_MODEL is empty."
            )
        ai_active = _prompt_yes_no(
            "Confirm enabling Gemini API inference "
            f"(model={base_settings.gemini_model}, "
            f"session_cap={base_settings.ai_max_calls_per_session}, "
            f"max_rpm={base_settings.ai_max_calls_per_minute})? [y/N]: ",
            input_fn=input_fn,
        )
        if not ai_active:
            output_fn("Gemini API inference kept DISABLED by user choice.")

    execution_active = False
    if enable_execution and not dry_run:
        try:
            answer = input_fn(
                "SECURITY WARNING: Live Windows mouse/keyboard execution requested.\n"
                "Execution will still require per-action approval.\n"
                "Type 'ENABLE EXECUTION' to confirm (anything else keeps execution DISABLED): "
            )
        except (EOFError, KeyboardInterrupt):
            answer = ""
        execution_active = answer.strip() == "ENABLE EXECUTION"
        if not execution_active:
            output_fn("Desktop execution kept DISABLED by user choice.")

    effective = base_settings.model_copy(
        update={
            "audio_enabled": audio_active,
            "ai_enabled": ai_active,
            "execution_enabled": execution_active,
            "require_action_confirmation": True,
        }
    )
    return effective, screen_active


def build_interactive_confirmation_handler(
    *,
    settings: AppSettings,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> ConfirmationCallback:
    """Create an async non-blocking per-action confirmation callback for interactive runs."""
    prompt_lock = asyncio.Lock()
    secrets = settings.secret_values()

    async def _confirm(command: ComputerCommand) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        async with prompt_lock:
            if cancel_event is not None and cancel_event.is_set():
                return False
            details: list[str] = [f"action={command.action.value}"]
            if command.x is not None and command.y is not None:
                details.append(f"coords=({command.x}, {command.y})")
            if command.text is not None:
                safe_preview = redact_text(command.text, secrets=secrets)
                if len(safe_preview) > 40:
                    safe_preview = f"{safe_preview[:40]}..."
                details.append(f"text_len={len(command.text)} preview={safe_preview!r}")
            if command.key is not None:
                details.append(f"key={command.key!r}")
            if command.scroll_direction is not None and command.scroll_amount is not None:
                details.append(f"scroll={command.scroll_direction.value}:{command.scroll_amount}")
            if command.wait_ms is not None:
                details.append(f"wait_ms={command.wait_ms}")
            if command.app_id is not None:
                details.append(f"app_id={command.app_id!r}")
            safe_reason = redact_text(command.reasoning_summary, secrets=secrets)
            output_fn(
                "\n[PROPOSED ACTION] "
                + ", ".join(details)
                + f" | v={command.intent_version} | reason={safe_reason!r}"
            )
            return await asyncio.to_thread(
                _prompt_yes_no,
                "Approve executing this action? [y/N]: ",
                input_fn=input_fn,
                cancel_event=cancel_event,
                timeout_seconds=settings.confirmation_timeout_seconds,
            )

    return _confirm


async def run_interactive_session(
    base_settings: AppSettings,
    *,
    enable_screen: bool = False,
    enable_audio: bool = False,
    enable_ai: bool = False,
    enable_execution: bool = False,
    dry_run: bool = False,
    duration_seconds: float | None = None,
    instruction: str | None = None,
    json_logs: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    screen_observer: ScreenObserver | None = None,
    audio_observer: AudioObserver | None = None,
    gemini_client: GeminiClient | None = None,
    execution_controller: ExecutionController | None = None,
    emergency_controller: EmergencyStopController | None = None,
    privacy_gate: PrivacyGate | None = None,
    monitor_discovery: WindowsMonitorDiscovery | None = None,
    text_inspector: Callable[[], WindowTextObservation] | None = None,
    mss_factory: Callable[[], Any] | None = None,
    gemini_client_factory: Callable[[str, float], Any] | None = None,
    pyautogui_factory: Callable[[], Any] | None = None,
) -> int:
    """Run SkyPilot AI interactively using the existing Orchestrator with safe defaults."""
    if duration_seconds is not None and (
        not math.isfinite(duration_seconds) or duration_seconds <= 0.0
    ):
        raise ConfigurationError("duration_seconds must be a finite number greater than 0.")

    settings, screen_active = resolve_interactive_settings(
        base_settings,
        enable_screen=enable_screen,
        enable_audio=enable_audio,
        enable_ai=enable_ai,
        enable_execution=enable_execution,
        dry_run=dry_run,
        input_fn=input_fn,
        output_fn=output_fn,
    )
    logger = configure_logging(
        level=settings.log_level,
        json_format=json_logs,
        secrets=settings.secret_values(),
    )

    output_fn("=== SkyPilot AI Interactive Session (Safe Defaults Enforced) ===")
    output_fn(json.dumps(settings.safe_summary(), indent=2))
    exec_label = "DRY-RUN" if dry_run else ("ENABLED" if settings.execution_enabled else "DISABLED")
    output_fn(
        "Engines -> "
        f"OBSERVE={'ENABLED' if screen_active else 'DISABLED'} | "
        f"LISTEN={'ENABLED' if settings.audio_enabled else 'DISABLED'} | "
        f"INFER={'ENABLED' if settings.ai_enabled else 'DISABLED'} | "
        f"EXECUTE={exec_label} | "
        f"PRIVACY_GATE={'ENABLED' if settings.privacy_gate_enabled else 'DISABLED'}"
    )
    output_fn(
        f"EMERGENCY STOP: Press '{settings.execution_emergency_hotkey}' or Ctrl+C at any time "
        "to halt execution and release held inputs."
    )

    confirm_cancel_event = threading.Event()
    confirmation_handler = build_interactive_confirmation_handler(
        settings=settings,
        input_fn=input_fn,
        output_fn=output_fn,
        cancel_event=confirm_cancel_event,
    )
    orchestrator = Orchestrator(
        settings,
        logger=logger,
        screen_observer=screen_observer,
        audio_observer=audio_observer,
        gemini_client=gemini_client,
        execution_controller=execution_controller,
        emergency_controller=emergency_controller,
        confirmation_handler=confirmation_handler,
        dry_run_execution=dry_run,
        enable_hotkey_monitor=settings.execution_enabled and not dry_run,
        enable_screen_loop=screen_active,
        privacy_gate=privacy_gate,
        monitor_discovery=monitor_discovery or WindowsMonitorDiscovery(),
        text_inspector=text_inspector,
    )
    orchestrator.emergency_controller.register_trigger_callback(
        lambda _reason: confirm_cancel_event.set()
    )
    if mss_factory is not None and screen_observer is None:
        orchestrator.screen_observer = ScreenObserver(
            settings=settings,
            metrics=orchestrator.metrics,
            frame_buffer=orchestrator.frame_buffer,
            mss_factory=mss_factory,
            privacy_gate=orchestrator.privacy_gate,
        )
    if gemini_client_factory is not None and gemini_client is None:
        orchestrator.gemini_client = GeminiClient(
            settings=settings,
            budget_limiter=orchestrator.budget_limiter,
            intent_manager=orchestrator.intent_manager,
            metrics=orchestrator.metrics,
            logger=logger,
            client_factory=gemini_client_factory,
            privacy_gate=orchestrator.privacy_gate,
        )
    if pyautogui_factory is not None and execution_controller is None:
        orchestrator.execution_controller.mouse_executor._backend_factory = pyautogui_factory
        orchestrator.execution_controller.keyboard_executor._backend_factory = pyautogui_factory

    if settings.audio_enabled and orchestrator.audio_observer is not None:
        orchestrator.audio_observer._allow_activation = True

    pre_exec_frame_id: int | None = None
    pre_exec_frame_hash: str | None = None
    outcome_verified: bool | None = None
    verify_status: VerificationStatus | None = None
    exec_done_event = asyncio.Event()

    async def _watch_events() -> None:
        nonlocal pre_exec_frame_id, pre_exec_frame_hash, outcome_verified, verify_status
        while not orchestrator._stop_event.is_set():
            try:
                event = await asyncio.wait_for(orchestrator.event_bus.get(), timeout=0.25)
            except TimeoutError:
                continue
            payload: Any = event.payload if isinstance(event.payload, dict) else {}

            if event.event_type == EventType.PRIVACY_PAUSE_DETECTED.value:
                output_fn(
                    f"[PRIVACY] Paused frame inference ({payload.get('reason')}: "
                    f"{payload.get('label')})."
                )
            elif event.event_type == EventType.PRIVACY_RESUMED.value:
                output_fn(f"[PRIVACY] Resumed on safe window ({payload.get('label')}).")
            elif event.event_type == EventType.SPEECH_TRANSCRIBED.value:
                intent_v = payload.get("intent_version")
                output_fn(f"[LISTEN] Voice transcript accepted (intent_v={intent_v}).")
            elif event.event_type == EventType.INFERENCE_COMPLETED.value:
                batch_status = str(payload.get("status") or "")
                cmd_count = int(payload.get("command_count", 0))
                explanation = str(payload.get("explanation") or "").strip()
                output_fn(
                    f"[INFER] batch intent_v={payload.get('intent_version')} "
                    f"status={batch_status} commands={cmd_count}"
                )
                if (batch_status != "ready" or cmd_count == 0) and explanation:
                    safe_expl = redact_text(explanation, secrets=settings.secret_values())
                    output_fn(f"[INFER] explanation={safe_expl}")
                if cmd_count == 0:
                    exec_done_event.set()
            elif event.event_type == EventType.INFERENCE_BUDGET_EXHAUSTED.value:
                reason = payload.get("failure_reason")
                used = payload.get("session_calls")
                cap = payload.get("max_calls_per_session")
                detail = f" | failure_reason={reason}" if reason else ""
                output_fn(f"[INFER] Session inference budget exhausted ({used}/{cap}){detail}.")
                if (
                    reason
                    and orchestrator.batch_queue.qsize() == 0
                    and not orchestrator._execution_in_flight
                ):
                    exec_done_event.set()
            elif event.event_type == EventType.COMMAND_EXECUTION_STARTED.value:
                actions_list = payload.get("actions") or []
                if len(actions_list) > 1:
                    output_fn(
                        f"[PROPOSED BATCH] intent_v={payload.get('intent_version')} "
                        f"count={len(actions_list)} actions={', '.join(actions_list)}"
                    )
                if payload.get("pre_exec_frame_id") is not None:
                    pre_exec_frame_id = payload.get("pre_exec_frame_id")
                    pre_exec_frame_hash = payload.get("pre_exec_frame_hash")
                else:
                    latest = orchestrator.state.latest_screen_frame
                    if latest is not None:
                        pre_exec_frame_id = latest.frame_id
                        pre_exec_frame_hash = latest.image_hash
            elif event.event_type == EventType.COMMAND_EXECUTION_COMPLETED.value:
                executed = int(payload.get("executed", 0))
                stop_reason = payload.get("stop_reason")
                summary_line_exec = (
                    f"[EXECUTE] executed={executed}, dry_run={payload.get('dry_run', 0)}, "
                    f"rejected={payload.get('rejected', 0)}, failed={payload.get('failed', 0)}, "
                    f"stale={payload.get('stale', 0)}"
                )
                if stop_reason:
                    safe_stop = redact_text(str(stop_reason), secrets=settings.secret_values())
                    summary_line_exec += f", stop_reason={safe_stop}"
                output_fn(summary_line_exec)
                for item in payload.get("rejected_details") or []:
                    if isinstance(item, dict):
                        safe_item_reason = redact_text(
                            str(item.get("reason") or "rejected"),
                            secrets=settings.secret_values(),
                        )
                        safe_stop_reason = redact_text(
                            str(stop_reason or safe_item_reason),
                            secrets=settings.secret_values(),
                        )
                        output_fn(
                            f"[EXECUTE REJECTED] index={item.get('index')} "
                            f"action={item.get('action')} "
                            f"reason={safe_item_reason} | "
                            f"batch_stop_reason={safe_stop_reason}"
                        )
                if payload.get("launch_process_verified") is not None:
                    output_fn(
                        f"[LAUNCH] process_verified={payload.get('launch_process_verified')} "
                        f"foreground_verified={payload.get('launch_foreground_verified')}"
                    )
                if executed > 0 and screen_active:
                    baseline_fid = payload.get("baseline_frame_id")
                    if baseline_fid is None:
                        baseline_fid = pre_exec_frame_id
                    baseline_hash = payload.get("pre_exec_frame_hash") or pre_exec_frame_hash
                    final_completed_at = payload.get("final_completed_at_monotonic")
                    expected_typed = payload.get("expected_typed_text")
                    expected_target = payload.get("expected_target_process")

                    verify_res = await orchestrator.verify_action_outcome(
                        previous_frame_id=baseline_fid,
                        previous_image_hash=baseline_hash,
                        min_captured_at_monotonic=final_completed_at,
                        expected_typed_text=expected_typed,
                        expected_target_process=expected_target,
                        launch_process_verified=payload.get("launch_process_verified"),
                        launch_foreground_verified=payload.get("launch_foreground_verified"),
                        timeout_seconds=1.5,
                    )
                    verify_status = verify_res.status
                    outcome_verified = verify_res.is_verified
                    orchestrator.record_outcome_verification(
                        verified=verify_res.is_verified,
                        intent_version=payload.get("intent_version"),
                        frame_id=verify_res.frame_id,
                        verification_result=verify_res,
                    )
                    if verify_res.status == VerificationStatus.CONTENT_VERIFIED:
                        output_fn(
                            "[VERIFY] Outcome content verified "
                            f"(status={verify_res.status.value}, frame_id={verify_res.frame_id})."
                        )
                    elif verify_res.status == VerificationStatus.SCREEN_CHANGED:
                        if verify_res.expected_content_requested:
                            output_fn(
                                "[VERIFY] Screen changed, but typed text could not be verified "
                                f"(status={verify_res.status.value}, "
                                f"outcome_verified={outcome_verified}, "
                                f"frame_id={verify_res.frame_id})."
                            )
                        else:
                            output_fn(
                                "[VERIFY] Post-execution screen change observed "
                                f"(status={verify_res.status.value}, "
                                f"frame_id={verify_res.frame_id})."
                            )
                    elif verify_res.status == VerificationStatus.CONTENT_MISMATCH:
                        output_fn(
                            "[VERIFY] Expected content mismatch in target control "
                            f"(status={verify_res.status.value}, frame_id={verify_res.frame_id})."
                        )
                    elif verify_res.status == VerificationStatus.FAILED:
                        output_fn(
                            "[VERIFY] Target verification failed "
                            f"(status={verify_res.status.value}, reason={verify_res.reason})."
                        )
                    else:
                        output_fn(
                            "[VERIFY] No fresh post-execution verification evidence observed "
                            f"(status={verify_res.status.value})."
                        )
                exec_done_event.set()
            elif event.event_type == EventType.COMMAND_EXECUTION_CANCELLED.value:
                outcome_verified = False
                verify_status = VerificationStatus.FAILED
                output_fn(
                    f"[EXECUTE CANCELLED] executed={payload.get('executed', 0)}, "
                    f"cancelled={payload.get('cancelled', 0)}, "
                    f"uncertain={payload.get('uncertain', 0)}, "
                    f"partial={payload.get('partial_execution', False)}, "
                    f"emergency_stop={payload.get('emergency_stop', False)}, "
                    f"reason={payload.get('stop_reason')}"
                )
                exec_done_event.set()
            elif event.event_type == EventType.EMERGENCY_STOP_TRIGGERED.value:
                confirm_cancel_event.set()
                output_fn(f"[EMERGENCY STOP] Triggered ({payload.get('reason')}).")
                exec_done_event.set()

    if settings.audio_enabled and orchestrator.audio_observer is not None:
        with contextlib.suppress(Exception):
            await orchestrator.audio_observer.transcriber.initialize()
            await orchestrator.audio_observer.transcriber.warmup()
            await asyncio.to_thread(orchestrator.audio_observer.vad._ensure_runner)

    await orchestrator.start()
    event_task = asyncio.create_task(_watch_events(), name="interactive-event-watcher")

    try:
        if settings.audio_enabled and orchestrator.audio_observer is not None:
            max_wait_s = min(3.0, duration_seconds) if duration_seconds is not None else 3.0
            deadline = time.perf_counter() + max(0.05, max_wait_s)
            while time.perf_counter() < deadline and not orchestrator._stop_event.is_set():
                buf = orchestrator.audio_observer.audio_buffer
                if orchestrator.audio_observer.is_active and (
                    buf.total_received > 0 or orchestrator.audio_observer._blocks_captured > 0
                ):
                    break
                await asyncio.sleep(0.02)
            if orchestrator.audio_observer.is_active:
                dev = orchestrator.audio_observer.active_device
                dev_label = f"[{dev.index}] {dev.name}" if dev is not None else "active"
                output_fn(
                    f"MICROPHONE ACTIVE — SPEAK NOW "
                    f"(device={dev_label}, "
                    f"capture_sr={orchestrator.audio_observer._capture_sample_rate}Hz, "
                    f"process_sr={settings.audio_sample_rate}Hz)"
                )

        has_initial_instruction = instruction is not None and bool(instruction.strip())
        session_deadline = (
            time.perf_counter() + duration_seconds if duration_seconds is not None else None
        )

        if has_initial_instruction:
            assert instruction is not None
            if screen_active and orchestrator.state.latest_screen_frame is None:
                frame_wait_timeout = (
                    min(2.0, max(0.05, session_deadline - time.perf_counter()))
                    if session_deadline is not None
                    else 2.0
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        orchestrator.state.frame_updated_event.wait(),
                        timeout=frame_wait_timeout,
                    )
            await orchestrator.submit_instruction(instruction.strip(), source="cli")

        async def _wait_for_session_signal(timeout_seconds: float | None) -> None:
            stop_wait = asyncio.create_task(
                orchestrator._stop_event.wait(),
                name="interactive-wait-stop",
            )
            watched: list[asyncio.Task[Any]] = [stop_wait]
            if settings.ai_enabled:
                done_wait = asyncio.create_task(
                    exec_done_event.wait(),
                    name="interactive-wait-done",
                )
                watched.append(done_wait)
            try:
                _, pending = await asyncio.wait(
                    watched,
                    timeout=timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            except BaseException:
                for t in watched:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*watched, return_exceptions=True)
                raise

        if duration_seconds is not None:
            assert session_deadline is not None
            remaining_seconds = max(0.0, session_deadline - time.perf_counter())
            await _wait_for_session_signal(remaining_seconds)

            if (
                settings.audio_enabled
                and not orchestrator._stop_event.is_set()
                and not exec_done_event.is_set()
            ):
                has_intent = await orchestrator.stop_audio_capture(drain_timeout_seconds=10.0)
                if has_intent and settings.ai_enabled and not exec_done_event.is_set():
                    tail_timeout = max(settings.ai_request_timeout_seconds + 15.0, 20.0)
                    await _wait_for_session_signal(tail_timeout)
        elif has_initial_instruction and settings.ai_enabled:
            margin_seconds = min(10.0, max(0.5, settings.ai_request_timeout_seconds * 0.5))
            completion_timeout = settings.ai_request_timeout_seconds + margin_seconds
            await _wait_for_session_signal(completion_timeout)
        elif not has_initial_instruction:
            output_fn("Interactive session active. Press Ctrl+C to stop.")
            await orchestrator._stop_event.wait()
    finally:
        confirm_cancel_event.set()
        orchestrator.request_shutdown("interactive_complete")
        await orchestrator.stop()
        event_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await event_task

    summary = orchestrator.snapshot_metrics()
    failure_reason = summary.get("inference_failure_reason")
    last_infer_status = summary.get("last_inference_status")
    infer_status = summary.get("inference_stop_reason") or (
        "idle" if summary.get("session_calls", 0) == 0 and failure_reason is None else "ok"
    )
    summary_line = (
        "Interactive summary: "
        f"state={summary.get('lifecycle_state')} | "
        f"intent_v={summary.get('intent_version')} | "
        f"outcome_verified={outcome_verified}"
    )
    if verify_status is not None:
        summary_line += f" | verify_status={verify_status.value}"
    summary_line += (
        f" | infer_budget={summary.get('session_calls')}/{summary.get('session_budget_limit')} | "
        f"infer_status={infer_status}"
    )
    if last_infer_status:
        summary_line += f" | last_infer={last_infer_status}"
    summary_line += (
        f" | emergency_stopped={summary.get('emergency_stopped')} | "
        f"partial_exec={summary.get('partial_execution')} | "
        f"uncertain_worker={summary.get('execution_uncertain_in_flight')}"
    )
    if summary.get("emergency_reason"):
        summary_line += f" | emergency_reason={summary.get('emergency_reason')}"
    if failure_reason:
        summary_line += f" | failure_reason={failure_reason}"
    output_fn(summary_line)
    return 0


async def run_mock_demo(
    base_settings: AppSettings,
    *,
    interactive_prompts: bool | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
    json_logs: bool = False,
) -> int:
    """Run the 9-step Notepad demo offline using mocked Screen, Gemini, and PyAutoGUI."""
    import numpy as np

    visual_state = {"typed": False}

    class _MockMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, monitor: dict[str, int]) -> Any:
            val = 225 if visual_state["typed"] else 45
            arr = np.full((monitor["height"], monitor["width"], 4), val, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    class _MockGUI:
        FAILSAFE = True
        PAUSE = 0.0

        def write(self, text: str) -> None:
            visual_state["typed"] = True

        def keyUp(self, key: str) -> None:
            return None

        def mouseUp(self, button: str = "left") -> None:
            return None

    class _MockUsage:
        prompt_token_count = 64
        candidates_token_count = 16
        total_token_count = 80

    class _MockResp:
        def __init__(self, text: str) -> None:
            self.text = text
            self.usage_metadata = _MockUsage()

    class _MockAioModels:
        async def generate_content(self, **kwargs: Any) -> _MockResp:
            payload = {
                "status": "ready",
                "explanation": "Type greeting into mocked Notepad.",
                "commands": [
                    {
                        "action": ActionType.TYPE.value,
                        "text": "Hello from SkyPilot",
                        "confidence": 0.98,
                        "reasoning_summary": "Type greeting into Notepad (offline mock).",
                    }
                ],
            }
            return _MockResp(json.dumps(payload))

    class _MockSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            self.aio = type("_Aio", (), {"models": _MockAioModels()})()

        def close(self) -> None:
            return None

    demo_settings = base_settings.model_copy(
        update={
            "gemini_api_key": SecretStr("AIzaMockDemoOnlyKey1234567890"),
            "gemini_model": "gemini-mock-demo",
            "ai_min_request_interval_seconds": 0.0,
            "screen_capture_fps": 30,
            "screen_change_threshold": 1.0,
        }
    )
    mon = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=640,
        height=360,
        dpi_scale=1.0,
        dpi_x=96,
        dpi_y=96,
        is_primary=True,
    )
    topo_discovery = WindowsMonitorDiscovery(
        probe_fn=lambda: build_topology_snapshot([mon], process_dpi_awareness=2)
    )
    privacy = PrivacyGate(
        settings=demo_settings,
        window_inspector=lambda: ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="Untitled - Notepad",
        ),
    )

    use_tty = interactive_prompts if interactive_prompts is not None else sys.stdin.isatty()
    if input_fn is not None:
        chosen_input = input_fn
    elif use_tty:
        output_fn(
            "Running OFFLINE Mocked Notepad Demo (hints: answer 'y', 'y', 'ENABLE EXECUTION', 'y')."
        )
        chosen_input = input
    else:
        scripted = iter(["y", "y", "ENABLE EXECUTION", "y"])
        chosen_input = lambda prompt: (output_fn(f"{prompt}[auto-mock]"), next(scripted))[1]  # noqa: E731

    output_fn("=== SkyPilot AI Offline Mocked End-to-End Demo (Zero Real Hardware/API IO) ===")
    return await run_interactive_session(
        demo_settings,
        enable_screen=True,
        enable_ai=True,
        enable_execution=True,
        instruction="Open the existing Notepad window and type Hello from SkyPilot.",
        json_logs=json_logs,
        input_fn=chosen_input,
        output_fn=output_fn,
        mss_factory=_MockMSS,
        gemini_client_factory=_MockSDK,
        pyautogui_factory=_MockGUI,
        privacy_gate=privacy,
        monitor_discovery=topo_discovery,
        text_inspector=lambda: WindowTextObservation(
            available=True,
            text="Hello from SkyPilot" if visual_state["typed"] else "",
            hwnd=1,
            control_class="Edit",
            reason="mock_control_text",
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
