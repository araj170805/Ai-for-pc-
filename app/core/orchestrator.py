"""Four-loop concurrent orchestrator for OBSERVE, LISTEN, INFER, and EXECUTE."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Callable
from typing import Any

from app.core.config import ActionType, AppSettings
from app.core.events import (
    AgentEvent,
    AsyncEventBus,
    BoundedBatchQueue,
    ChangeLevel,
    EventType,
    InferenceRequest,
    LatestFrameBuffer,
    LatestInferenceQueue,
    LoopName,
    ScreenFrame,
    TranscriptEvent,
)
from app.core.state import ActiveIntent, AgentLifecycleState, SessionBudgetLimiter, SharedState
from app.execution.controller import ConfirmationCallback, ExecutionController
from app.execution.coordinates import (
    MonitorGeometry,
    MonitorTopologySnapshot,
    WindowsMonitorDiscovery,
)
from app.execution.emergency import EmergencyStopController
from app.execution.results import OutcomeVerificationResult, VerificationStatus
from app.intelligence.commands import BatchStatus, CommandBatch, ComputerCommand
from app.intelligence.gemini import (
    EmptyInstructionError,
    GeminiApiError,
    GeminiClient,
    GeminiInferenceBlockedError,
    GeminiResponse,
    GeminiResponseParseError,
    MalformedScreenshotError,
    MissingScreenshotError,
    StaleIntentError,
)
from app.intelligence.intent import IntentManager
from app.monitoring.audit import AuditLogger
from app.monitoring.logger import REDACTED_PLACEHOLDER, redact_text
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import (
    AudioCaptureError,
    AudioObserver,
    AudioTranscriptionError,
    VoiceListener,
)
from app.perception.privacy import (
    PrivacyDecision,
    PrivacyGate,
    WindowTextObservation,
    inspect_win32_foreground_text,
    target_process_matches,
)
from app.perception.screen import ScreenCaptureError, ScreenObserver

_EXPLANATION_SECRET_RE = re.compile(
    r"(?i)\b(password|passcode|passphrase|secret|token|credential|otp|pin|authorization|x-goog-api-key|api_key)\b\s*[:=]\s*([^\s,;\"']+)"
)
_BEARER_SECRET_RE = re.compile(r"(?i)\bbearer\s+([^\s,;\"']+)")


class Orchestrator:
    """Coordinates OBSERVE, LISTEN, INFER, and EXECUTE loops concurrently and safely."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        logger: logging.Logger | None = None,
        metrics: MetricsCollector | None = None,
        screen_observer: ScreenObserver | None = None,
        audio_observer: AudioObserver | None = None,
        gemini_client: GeminiClient | None = None,
        execution_controller: ExecutionController | None = None,
        emergency_controller: EmergencyStopController | None = None,
        confirmation_handler: ConfirmationCallback | None = None,
        dry_run_execution: bool = False,
        enable_hotkey_monitor: bool = False,
        enable_screen_loop: bool = True,
        privacy_gate: PrivacyGate | None = None,
        monitor_discovery: WindowsMonitorDiscovery | None = None,
        allow_mixed_dpi: bool = False,
        audit_logger: AuditLogger | None = None,
        text_inspector: Callable[[], WindowTextObservation] | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger("skypilot.orchestrator")
        self.metrics = metrics or MetricsCollector(enabled=settings.benchmark_enabled)
        self.audit_logger = audit_logger or AuditLogger(
            log_path=settings.audit_log_path,
            max_bytes=settings.audit_log_max_bytes,
            backup_count=settings.audit_log_backup_count,
            enabled=settings.audit_logging_enabled,
            secrets=settings.secret_values(),
        )
        self._dry_run_execution = dry_run_execution
        self._enable_hotkey_monitor = enable_hotkey_monitor
        self._enable_screen_loop = enable_screen_loop
        self._allow_mixed_dpi = allow_mixed_dpi

        self.budget_limiter = SessionBudgetLimiter(
            max_calls_per_minute=settings.ai_max_calls_per_minute,
            max_calls_per_session=settings.ai_max_calls_per_session,
            min_request_interval_seconds=settings.ai_min_request_interval_seconds,
        )
        self.state = SharedState(budget_limiter=self.budget_limiter)
        self.frame_buffer = LatestFrameBuffer()
        self.event_bus = AsyncEventBus(maxsize=64)
        self.inference_queue = LatestInferenceQueue()
        self.batch_queue = BoundedBatchQueue(maxsize=4)
        # Kept for backward-compatible single-command injection tests.
        self.command_queue: asyncio.Queue[ComputerCommand] = asyncio.Queue(maxsize=8)

        self.intent_manager = IntentManager(state=self.state)
        self.screen_observer = screen_observer or ScreenObserver(
            settings=settings,
            metrics=self.metrics,
            frame_buffer=self.frame_buffer,
        )

        if audio_observer is not None:
            self.audio_observer = audio_observer
            if self.audio_observer.intent_manager is None:
                self.audio_observer.intent_manager = self.intent_manager
            if self.audio_observer.event_bus is None:
                self.audio_observer.event_bus = self.event_bus
            if self.audio_observer.metrics is None:
                self.audio_observer.metrics = self.metrics
            self.voice_listener = VoiceListener(
                settings=settings,
                metrics=self.metrics,
                intent_manager=self.intent_manager,
                event_bus=self.event_bus,
            )
            self.voice_listener.observer = audio_observer
        else:
            self.voice_listener = VoiceListener(
                settings=settings,
                metrics=self.metrics,
                intent_manager=self.intent_manager,
                event_bus=self.event_bus,
            )
            self.audio_observer = self.voice_listener.observer

        self.gemini_client = gemini_client or GeminiClient(
            settings=settings,
            budget_limiter=self.budget_limiter,
            intent_manager=self.intent_manager,
            metrics=self.metrics,
            logger=self.logger,
        )
        self.privacy_gate = privacy_gate or PrivacyGate(settings=settings)
        if getattr(self.screen_observer, "_privacy_gate", None) is None:
            self.screen_observer._privacy_gate = self.privacy_gate
        if getattr(self.gemini_client, "_privacy_gate", None) is None:
            self.gemini_client._privacy_gate = self.privacy_gate
        self.monitor_discovery = monitor_discovery
        self._baseline_topology: MonitorTopologySnapshot | None = None
        self._privacy_paused = False
        self._privacy_verified_frame_id: int | None = None
        self._text_inspector: Callable[[], WindowTextObservation] = (
            text_inspector or inspect_win32_foreground_text
        )

        self.execution_controller = execution_controller or ExecutionController(
            settings=settings,
            intent_manager=self.intent_manager,
            metrics=self.metrics,
            logger=self.logger,
            confirmation_handler=confirmation_handler,
            emergency_controller=emergency_controller,
            privacy_gate=self.privacy_gate,
            audit_logger=self.audit_logger,
        )
        if getattr(self.execution_controller, "privacy_gate", None) is None:
            self.execution_controller.privacy_gate = self.privacy_gate
        if getattr(self.execution_controller, "audit_logger", None) is None:
            self.execution_controller.audit_logger = self.audit_logger
        self.action_validator = self.execution_controller.validator
        self.mouse_executor = self.execution_controller.mouse_executor
        self.keyboard_executor = self.execution_controller.keyboard_executor
        self.emergency_controller = self.execution_controller.emergency_controller
        if self.emergency_controller._shared_state is None:
            self.emergency_controller._shared_state = self.state
        self.emergency_controller.register_trigger_callback(self._on_emergency_triggered)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = asyncio.Event()
        self._listen_stop_event = asyncio.Event()
        self._stop_lock = asyncio.Lock()
        self._tasks: dict[LoopName, asyncio.Task[None]] = {}
        self._inflight_infer_task: asyncio.Task[GeminiResponse] | None = None
        self._awaiting_first_frame_version: int | None = None
        self._execution_in_flight = False
        self._execution_uncertain_in_flight = False
        self._emergency_triggered = False
        self._emergency_event_published = False
        self._shutdown_reason: str | None = None
        self._inference_budget_exhausted: bool = self.budget_limiter.is_session_budget_exhausted
        self._inference_stop_reason: str | None = (
            "session_budget_exhausted" if self._inference_budget_exhausted else None
        )
        self._inference_failure_reason: str | None = None
        self._last_inference_status: str | None = None
        self._last_inference_ms: float | None = None
        self._audited_failed_request_ids: set[str] = set()

    @property
    def is_running(self) -> bool:
        """Return True while the orchestrator has active supervised loop tasks."""
        return self.state.lifecycle_state == AgentLifecycleState.RUNNING and any(
            not task.done() for task in self._tasks.values()
        )

    @property
    def execution_uncertain_in_flight(self) -> bool:
        """Return True if EXECUTE was cancelled while a worker-thread call was active."""
        return self._execution_uncertain_in_flight

    @property
    def inference_budget_exhausted(self) -> bool:
        """Return True once session inference budget is exhausted for this session."""
        return self._inference_budget_exhausted or self.budget_limiter.is_session_budget_exhausted

    @property
    def inference_failure_reason(self) -> str | None:
        """Return sanitized inference failure reason recorded in this session, if any."""
        return self._inference_failure_reason

    def _latch_inference_budget_exhausted(self, *, failure_reason: str | None = None) -> None:
        """Mark session inference budget terminally exhausted and log/emit at most once."""
        if failure_reason:
            self._inference_failure_reason = self._sanitize(failure_reason)
        self._inference_stop_reason = "session_budget_exhausted"
        if self._inference_budget_exhausted:
            return

        self._inference_budget_exhausted = True
        self.inference_queue.clear()
        self.metrics.increment("ai_session_budget_exhausted")
        if self._inference_failure_reason:
            self.logger.warning(
                "Session inference budget exhausted (%d/%d) after error (%s); "
                "halting further inference for this session.",
                self.budget_limiter.session_calls,
                self.budget_limiter.max_calls_per_session,
                self._inference_failure_reason,
            )
        else:
            self.logger.warning(
                "Session inference budget exhausted (%d/%d); "
                "halting further inference for this session.",
                self.budget_limiter.session_calls,
                self.budget_limiter.max_calls_per_session,
            )
        self._publish_event(
            LoopName.INFER,
            EventType.INFERENCE_BUDGET_EXHAUSTED,
            {
                "session_calls": self.budget_limiter.session_calls,
                "max_calls_per_session": self.budget_limiter.max_calls_per_session,
                "failure_reason": self._inference_failure_reason,
            },
        )

    def _publish_event(self, loop: LoopName, event_type: EventType, payload: object) -> None:
        evicted = self.event_bus.publish(
            AgentEvent(loop=loop, event_type=event_type.value, payload=payload)
        )
        if evicted:
            self.metrics.increment("event_bus_dropped")

    def _sanitize(self, text: str) -> str:
        return redact_text(text, secrets=self.settings.secret_values())

    def _sanitize_explanation(self, text: str | None, *, max_length: int = 240) -> str:
        """Sanitize and bound model explanations for safe console and audit output."""
        if not text:
            return ""
        collapsed = " ".join(str(text).split())
        if not collapsed:
            return ""
        redacted = _BEARER_SECRET_RE.sub(
            f"Bearer {REDACTED_PLACEHOLDER}",
            collapsed,
        )
        redacted = self._sanitize(redacted)
        redacted = _EXPLANATION_SECRET_RE.sub(
            lambda match: f"{match.group(1)}={REDACTED_PLACEHOLDER}",
            redacted,
        )
        if len(redacted) > max_length:
            return f"{redacted[: max_length - 3].rstrip()}..."
        return redacted

    def _on_emergency_triggered(self, reason: str) -> None:
        """Thread-safe emergency callback ensuring hotkey stops wake loops distinctly."""
        self._emergency_triggered = True
        self._shutdown_reason = f"emergency_stop:{reason}"
        self.audit_logger.record(
            "emergency_stop_triggered",
            intent_version=self.state.intent_version,
            reason=reason,
            emergency_stop=True,
        )
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self.request_shutdown, f"emergency_stop:{reason}")
        else:
            self._stop_event.set()
            self._listen_stop_event.set()

    def record_outcome_verification(
        self,
        *,
        verified: bool,
        intent_version: int | None = None,
        frame_id: int | None = None,
        verification_result: OutcomeVerificationResult | None = None,
    ) -> None:
        """Record post-execution outcome verification status and timing in the audit log."""
        details: dict[str, Any] = {"frame_id": frame_id}
        if verification_result is not None:
            details.update(
                {
                    "verification_status": verification_result.status.value,
                    "verification_method": verification_result.method,
                    "verification_ms": round(verification_result.verification_ms, 3),
                    "screen_capture_wait_ms": round(verification_result.screen_capture_wait_ms, 3),
                    "baseline_frame_id": verification_result.baseline_frame_id,
                    "screen_changed": verification_result.screen_changed,
                    "expected_content_requested": verification_result.expected_content_requested,
                }
            )
            if verification_result.expected_target_process:
                details["expected_target_process"] = verification_result.expected_target_process
            if verification_result.actual_target_process:
                details["actual_target_process"] = verification_result.actual_target_process
            if verification_result.captured_at_monotonic is not None:
                details["captured_at_monotonic"] = round(
                    verification_result.captured_at_monotonic, 6
                )
            if verification_result.reason:
                details["reason"] = verification_result.reason
                if not verified:
                    details["failure_reason"] = verification_result.reason
        self.audit_logger.record(
            "outcome_verification",
            intent_version=(
                intent_version if intent_version is not None else self.state.intent_version
            ),
            outcome_verified=verified,
            details=details,
        )

    async def start_dry_run(self) -> None:
        """Verify initialization boundaries and shutdown cleanly without AI or desktop IO."""
        await self.state.set_lifecycle_state(AgentLifecycleState.STARTING)
        self.logger.info(
            "SkyPilot AI foundation initialized (AI_ENABLED=%s, EXECUTION_ENABLED=%s).",
            self.settings.ai_enabled,
            self.settings.execution_enabled,
        )
        await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

    def request_shutdown(self, reason: str = "shutdown_requested") -> None:
        """Request non-blocking shutdown and wake all loops immediately."""
        self._shutdown_reason = reason.strip() or "shutdown_requested"
        self._stop_event.set()
        self._listen_stop_event.set()
        audio_buffer = getattr(self.audio_observer, "audio_buffer", None)
        if audio_buffer is not None and hasattr(audio_buffer, "wake"):
            audio_buffer.wake()
        self.state.intent_changed_event.set()
        self.state.frame_updated_event.set()
        self.inference_queue.wake()
        self.batch_queue.wake()

    async def stop_audio_capture(self, *, drain_timeout_seconds: float = 10.0) -> bool:
        """Stop microphone intake cleanly while letting LISTEN flush any active utterance.

        Keeps INFER and EXECUTE running so a newly flushed segment can complete Whisper
        transcription and submit a live intent. Returns True when an active intent exists.
        """
        self._listen_stop_event.set()
        audio_buffer = getattr(self.audio_observer, "audio_buffer", None)
        if audio_buffer is not None and hasattr(audio_buffer, "wake"):
            audio_buffer.wake()

        listen_task = self._tasks.get(LoopName.LISTEN)
        if listen_task is not None and not listen_task.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(listen_task), timeout=drain_timeout_seconds)
        return self.state.intent_version > 0 and self.state.active_intent is not None

    async def start(self) -> None:
        """Start all four concurrent loops and transition lifecycle state to RUNNING."""
        if self.is_running:
            raise RuntimeError("Orchestrator is already running.")
        if self.emergency_controller.is_stopped or self.state.emergency_stop_event.is_set():
            raise RuntimeError("Cannot start Orchestrator while emergency stop is active.")

        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()
        self._listen_stop_event.clear()
        self._shutdown_reason = None
        self._execution_uncertain_in_flight = False
        self._emergency_triggered = False
        self._emergency_event_published = False
        self._privacy_paused = False
        self._privacy_verified_frame_id = None
        self._awaiting_first_frame_version = None
        self._last_inference_status = None
        self._last_inference_ms = None
        self.execution_controller._is_shutting_down = False
        if self.budget_limiter.is_session_budget_exhausted:
            self._latch_inference_budget_exhausted()
        else:
            self._inference_budget_exhausted = False
            self._inference_stop_reason = None
            self._inference_failure_reason = None
        if self.settings.execution_enabled and not self._dry_run_execution:
            # Ensure PyAutoGUI initializes Win32 process DPI awareness before taking the
            # baseline MonitorTopologySnapshot so awareness doesn't flip mid-session (0 -> 1).
            with contextlib.suppress(Exception):
                self.mouse_executor._ensure_backend()
        if self.monitor_discovery is not None:
            self._baseline_topology = self.monitor_discovery.snapshot()
        else:
            self._baseline_topology = None
        await self.state.set_lifecycle_state(AgentLifecycleState.STARTING)

        try:
            if self._enable_hotkey_monitor:
                self.emergency_controller.start_hotkey_monitor()

            self._tasks = {
                LoopName.OBSERVE: asyncio.create_task(self._observe_loop(), name="loop-observe"),
                LoopName.LISTEN: asyncio.create_task(self._listen_loop(), name="loop-listen"),
                LoopName.INFER: asyncio.create_task(self._infer_loop(), name="loop-infer"),
                LoopName.EXECUTE: asyncio.create_task(self._execute_loop(), name="loop-execute"),
            }
            for task in self._tasks.values():
                self.emergency_controller.register_task(task)
            await self.state.set_lifecycle_state(AgentLifecycleState.RUNNING)
        except Exception:
            await self.state.set_lifecycle_state(AgentLifecycleState.ERROR)
            await self.stop()
            raise

    async def run(self, *, duration_seconds: float | None = None) -> None:
        """Start and supervise all four loops until stopped, duration expires, or fatal error."""
        await self.start()
        tasks = list(self._tasks.values())

        try:
            if duration_seconds is not None:
                stop_task = asyncio.create_task(self._stop_event.wait(), name="orchestrator-stop")
                all_watched = [*tasks, stop_task]
                done, pending = await asyncio.wait(
                    all_watched,
                    timeout=duration_seconds,
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                stop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_task
                for task in done:
                    if task is not stop_task and not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            await self.state.set_lifecycle_state(AgentLifecycleState.ERROR)
                            raise exc
                del pending
            else:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            await self.state.set_lifecycle_state(AgentLifecycleState.ERROR)
                            raise exc
        except asyncio.CancelledError:
            raise
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Gracefully cancel loops, await task completion, and release all subsystem resources."""
        async with self._stop_lock:
            if (
                self.state.lifecycle_state
                in (AgentLifecycleState.STOPPED, AgentLifecycleState.EMERGENCY_STOPPED)
                and not self._tasks
            ):
                return

            shutdown_start_ns = time.perf_counter_ns()
            if self.state.lifecycle_state not in (
                AgentLifecycleState.EMERGENCY_STOPPED,
                AgentLifecycleState.ERROR,
            ):
                await self.state.set_lifecycle_state(AgentLifecycleState.STOPPING)

            self.execution_controller.mark_shutting_down()
            self.request_shutdown(self._shutdown_reason or "orchestrator_stop")

            if self._inflight_infer_task is not None and not self._inflight_infer_task.done():
                self._inflight_infer_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._inflight_infer_task
            self._inflight_infer_task = None

            tasks = list(self._tasks.values())
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.clear()

            # Release subsystem resources safely even after task cancellation.
            await asyncio.shield(self._close_subsystems())

            self.frame_buffer.clear()
            self.inference_queue.clear()
            self.batch_queue.clear()
            await self.state.clear_screen_frame()
            self._privacy_verified_frame_id = None
            self._awaiting_first_frame_version = None

            is_emergency = (
                self._emergency_triggered
                or self.emergency_controller.is_stopped
                or self.state.emergency_stop_event.is_set()
            )
            if is_emergency:
                reason = (
                    self.emergency_controller.reason
                    or self.state.emergency_stop_reason
                    or "emergency_stop_triggered"
                )
                self._shutdown_reason = f"emergency_stop:{reason}"
                if not self._emergency_event_published:
                    self._emergency_event_published = True
                    self._publish_event(
                        LoopName.EXECUTE,
                        EventType.EMERGENCY_STOP_TRIGGERED,
                        {"reason": reason},
                    )
                if self.state.lifecycle_state != AgentLifecycleState.ERROR:
                    await self.state.set_lifecycle_state(AgentLifecycleState.EMERGENCY_STOPPED)

            shutdown_ms = (time.perf_counter_ns() - shutdown_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("orchestrator_shutdown", shutdown_ms)
            self.audit_logger.record(
                "orchestrator_shutdown",
                intent_version=self.state.intent_version,
                reason=self._shutdown_reason or "orchestrator_stop",
                emergency_stop=is_emergency,
                worker_completed=self.execution_controller.worker_completed,
                uncertain=self._execution_uncertain_in_flight,
                details={"shutdown_ms": round(shutdown_ms, 3)},
            )
            self._publish_event(
                LoopName.EXECUTE,
                EventType.SYSTEM_SHUTDOWN,
                {
                    "reason": self._shutdown_reason or "orchestrator_stop",
                    "shutdown_ms": shutdown_ms,
                    "emergency_stop": is_emergency,
                },
            )

            if self.state.lifecycle_state not in (
                AgentLifecycleState.EMERGENCY_STOPPED,
                AgentLifecycleState.ERROR,
            ):
                await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

            self.audit_logger.close()

    async def _close_subsystems(self) -> None:
        with contextlib.suppress(Exception):
            await self.screen_observer.close()
        with contextlib.suppress(Exception):
            await self.audio_observer.close()
        with contextlib.suppress(Exception):
            await self.gemini_client.close()
        with contextlib.suppress(Exception):
            self.execution_controller.close()

    async def emergency_stop(self, reason: str = "operator_requested") -> None:
        """Immediately latch emergency stop, release inputs, and halt all four loops."""
        self._emergency_triggered = True
        await self.state.trigger_emergency_stop(reason)
        self.emergency_controller.trigger_sync(reason)
        self.mouse_executor.emergency_release()
        self.keyboard_executor.emergency_release()
        if not self._emergency_event_published:
            self._emergency_event_published = True
            self._publish_event(
                LoopName.EXECUTE,
                EventType.EMERGENCY_STOP_TRIGGERED,
                {"reason": reason},
            )
        self.request_shutdown(f"emergency_stop:{reason}")
        await self.stop()

    async def submit_instruction(
        self,
        instruction: str,
        *,
        source: str = "text",
    ) -> ActiveIntent:
        """Submit a user instruction into IntentManager and wake INFER immediately."""
        intent = await self.intent_manager.submit_instruction(instruction, source=source)
        self.metrics.increment("audio_transcription_events")
        await self._on_new_intent_version(intent.version, source=source)
        return intent

    async def _on_new_intent_version(self, intent_version: int, *, source: str) -> None:
        self._publish_event(
            LoopName.LISTEN,
            EventType.USER_INSTRUCTION_UPDATED,
            {"intent_version": intent_version, "source": source},
        )

        # Invalidate any older pending inference or command batches immediately.
        if self._inflight_infer_task is not None and not self._inflight_infer_task.done():
            self._inflight_infer_task.cancel()

        self._prune_stale_batches(current_version=intent_version)
        if self.inference_budget_exhausted:
            self._latch_inference_budget_exhausted()
            return

        frame = self.state.latest_screen_frame
        self.inference_queue.put(
            InferenceRequest(
                intent_version=intent_version,
                reason="user_instruction",
                frame_id=frame.frame_id if frame is not None else None,
            )
        )
        self.metrics.record_latency_ms("inference_queue_depth", float(self.inference_queue.qsize()))

    def _prune_stale_batches(self, *, current_version: int) -> None:
        kept: list[CommandBatch] = []
        while True:
            item = self.batch_queue.get_nowait()
            if item is None:
                break
            if isinstance(item, CommandBatch) and item.intent_version == current_version:
                kept.append(item)
            else:
                self.metrics.increment("stale_batches_pruned")
        for batch in kept:
            self.batch_queue.put(batch)

    def _check_privacy(self) -> PrivacyDecision:
        """Evaluate active window privacy and emit pause/resume events on transitions."""
        decision = self.privacy_gate.evaluate()
        if not decision.allowed:
            if not self._privacy_paused:
                self._privacy_paused = True
                self._publish_event(
                    LoopName.OBSERVE,
                    EventType.PRIVACY_PAUSE_DETECTED,
                    {
                        "reason": decision.reason,
                        "category": decision.category,
                        "label": decision.redacted_label,
                        "uncertain": decision.is_uncertain,
                    },
                )
                self.logger.warning(
                    "Privacy gate paused inference (%s: %s).",
                    decision.reason,
                    decision.redacted_label,
                )
        elif self._privacy_paused:
            self._privacy_paused = False
            self._publish_event(
                LoopName.OBSERVE,
                EventType.PRIVACY_RESUMED,
                {
                    "reason": decision.reason,
                    "label": decision.redacted_label,
                },
            )
            self.logger.info("Privacy gate resumed inference (%s).", decision.redacted_label)
        return decision

    async def verify_screen_change_since(
        self,
        *,
        previous_frame_id: int | None,
        previous_image_hash: str | None,
        timeout_seconds: float = 2.0,
        min_captured_at_monotonic: float | None = None,
    ) -> tuple[bool, ScreenFrame | None]:
        """Wait briefly for a newer non-blocked post-action frame and report visual change."""
        deadline = time.perf_counter() + max(0.05, timeout_seconds)

        def _is_changed(candidate: ScreenFrame | None) -> bool:
            if candidate is None:
                return False
            if candidate.privacy_checked and not candidate.privacy_allowed:
                return False
            if previous_frame_id is not None and candidate.frame_id <= previous_frame_id:
                return False
            if (
                min_captured_at_monotonic is not None
                and candidate.captured_at_monotonic <= min_captured_at_monotonic
            ):
                return False
            return not (
                previous_image_hash is not None and candidate.image_hash == previous_image_hash
            )

        if not self._check_privacy().allowed:
            return False, None

        latest = self.state.latest_screen_frame
        if _is_changed(latest):
            return True, latest
        obs_latest = self.screen_observer.latest_frame
        if _is_changed(obs_latest):
            return True, obs_latest

        capture_attempted = False
        while time.perf_counter() < deadline and not self._stop_event.is_set():
            self.state.frame_updated_event.clear()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            wait_step = min(remaining, 0.15)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.state.frame_updated_event.wait(), timeout=wait_step)
            if not self._check_privacy().allowed:
                return False, None
            latest = self.state.latest_screen_frame
            if _is_changed(latest):
                return True, latest
            obs_latest = self.screen_observer.latest_frame
            if _is_changed(obs_latest):
                return True, obs_latest
            if (
                self._enable_screen_loop
                and not capture_attempted
                and not self._stop_event.is_set()
                and (
                    min_captured_at_monotonic is None
                    or time.perf_counter() > min_captured_at_monotonic
                )
            ):
                capture_attempted = True
                with contextlib.suppress(ScreenCaptureError):
                    fresh = await self.screen_observer.capture_once(
                        publish=False,
                        force_encode=False,
                    )
                    if _is_changed(fresh):
                        return True, fresh

        if (
            self._enable_screen_loop
            and not capture_attempted
            and not self._stop_event.is_set()
            and self._check_privacy().allowed
            and (
                min_captured_at_monotonic is None or time.perf_counter() > min_captured_at_monotonic
            )
        ):
            with contextlib.suppress(ScreenCaptureError):
                fresh = await self.screen_observer.capture_once(publish=False, force_encode=False)
                if _is_changed(fresh):
                    return True, fresh
        return False, None

    async def verify_action_outcome(
        self,
        *,
        previous_frame_id: int | None,
        previous_image_hash: str | None,
        min_captured_at_monotonic: float | None,
        expected_typed_text: str | None = None,
        expected_target_process: str | None = None,
        launch_process_verified: bool | None = None,
        launch_foreground_verified: bool | None = None,
        timeout_seconds: float = 1.5,
    ) -> OutcomeVerificationResult:
        """Verify outcome strictly from post-completion frames and optional local text control."""
        verify_start_ns = time.perf_counter_ns()
        expected_content = bool(expected_typed_text)
        if not self._check_privacy().allowed:
            elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
            return OutcomeVerificationResult(
                status=VerificationStatus.UNKNOWN,
                screen_changed=False,
                baseline_frame_id=previous_frame_id,
                verification_ms=elapsed_ms,
                screen_capture_wait_ms=0.0,
                method="privacy_gate",
                reason="privacy_blocked",
                expected_content_requested=expected_content,
                expected_target_process=expected_target_process,
            )

        cap_start_ns = time.perf_counter_ns()
        changed, post_frame = await self.verify_screen_change_since(
            previous_frame_id=previous_frame_id,
            previous_image_hash=previous_image_hash,
            timeout_seconds=timeout_seconds,
            min_captured_at_monotonic=min_captured_at_monotonic,
        )
        capture_wait_ms = (time.perf_counter_ns() - cap_start_ns) / 1_000_000.0
        self.metrics.record_latency_ms("screen_capture_wait", capture_wait_ms)

        if not self._check_privacy().allowed:
            elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
            return OutcomeVerificationResult(
                status=VerificationStatus.UNKNOWN,
                screen_changed=False,
                baseline_frame_id=previous_frame_id,
                verification_ms=elapsed_ms,
                screen_capture_wait_ms=capture_wait_ms,
                method="privacy_gate",
                reason="privacy_blocked",
                expected_content_requested=expected_content,
                expected_target_process=expected_target_process,
            )

        frame_id = post_frame.frame_id if post_frame is not None else None
        captured_ts = post_frame.captured_at_monotonic if post_frame is not None else None
        fg_info = self.privacy_gate._window_inspector()
        fg_proc = fg_info.process_name if fg_info.is_available and fg_info.process_name else ""

        if expected_typed_text:
            text_obs = WindowTextObservation(available=False, reason="inspector_error")
            with contextlib.suppress(Exception):
                text_obs = await asyncio.to_thread(self._text_inspector)
            if not self._check_privacy().allowed:
                text_obs = WindowTextObservation(available=False, reason="privacy_blocked")
            actual_proc = text_obs.process_name or fg_proc or None
            if (
                expected_target_process
                and actual_proc
                and not target_process_matches(expected_target_process, actual_proc)
            ):
                elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
                self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
                return OutcomeVerificationResult(
                    status=VerificationStatus.FAILED,
                    screen_changed=changed,
                    frame_id=frame_id,
                    baseline_frame_id=previous_frame_id,
                    captured_at_monotonic=captured_ts,
                    verification_ms=elapsed_ms,
                    screen_capture_wait_ms=capture_wait_ms,
                    method=text_obs.reason or "target_window_guard",
                    reason="target_window_mismatch",
                    expected_content_requested=True,
                    expected_target_process=expected_target_process,
                    actual_target_process=actual_proc,
                )
            if text_obs.available:
                matched = expected_typed_text in text_obs.text
                status = (
                    VerificationStatus.CONTENT_VERIFIED
                    if matched
                    else VerificationStatus.CONTENT_MISMATCH
                )
                reason = "typed_text_verified" if matched else "expected_text_not_found"
                elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
                self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
                return OutcomeVerificationResult(
                    status=status,
                    screen_changed=changed,
                    frame_id=frame_id,
                    baseline_frame_id=previous_frame_id,
                    captured_at_monotonic=captured_ts,
                    verification_ms=elapsed_ms,
                    screen_capture_wait_ms=capture_wait_ms,
                    method=text_obs.reason or "win32_control_text",
                    reason=reason,
                    expected_content_requested=True,
                    expected_target_process=expected_target_process,
                    actual_target_process=actual_proc,
                )

        if (
            launch_process_verified is True
            and not expected_typed_text
            and not (
                launch_foreground_verified
                or (
                    fg_proc
                    and expected_target_process
                    and target_process_matches(expected_target_process, fg_proc)
                )
            )
        ):
            elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
            return OutcomeVerificationResult(
                status=VerificationStatus.UNKNOWN,
                screen_changed=changed,
                frame_id=frame_id,
                baseline_frame_id=previous_frame_id,
                captured_at_monotonic=captured_ts,
                verification_ms=elapsed_ms,
                screen_capture_wait_ms=capture_wait_ms,
                method="process_launch",
                reason="launched_process_not_foreground",
                expected_content_requested=False,
                expected_target_process=expected_target_process,
                actual_target_process=fg_proc or None,
            )

        if (
            expected_target_process
            and fg_proc
            and not target_process_matches(expected_target_process, fg_proc)
        ):
            elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
            return OutcomeVerificationResult(
                status=VerificationStatus.FAILED,
                screen_changed=changed,
                frame_id=frame_id,
                baseline_frame_id=previous_frame_id,
                captured_at_monotonic=captured_ts,
                verification_ms=elapsed_ms,
                screen_capture_wait_ms=capture_wait_ms,
                method="target_window_guard",
                reason="target_window_mismatch",
                expected_content_requested=expected_content,
                expected_target_process=expected_target_process,
                actual_target_process=fg_proc,
            )

        if changed and post_frame is not None:
            status = VerificationStatus.SCREEN_CHANGED
            reason = (
                "screen_changed_text_unverified"
                if expected_typed_text
                else "post_execution_screen_changed"
            )
        else:
            status = VerificationStatus.UNKNOWN
            reason = (
                "text_verification_unavailable"
                if expected_typed_text
                else "no_post_execution_change"
            )

        elapsed_ms = (time.perf_counter_ns() - verify_start_ns) / 1_000_000.0
        self.metrics.record_latency_ms("outcome_verification", elapsed_ms)
        return OutcomeVerificationResult(
            status=status,
            screen_changed=changed,
            frame_id=frame_id,
            baseline_frame_id=previous_frame_id,
            captured_at_monotonic=captured_ts,
            verification_ms=elapsed_ms,
            screen_capture_wait_ms=capture_wait_ms,
            method="screen_hash",
            reason=reason,
            expected_content_requested=expected_content,
            expected_target_process=expected_target_process,
            actual_target_process=fg_proc or None,
        )

    async def _handle_observed_frame(self, frame: ScreenFrame) -> None:
        if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
            return

        if frame.privacy_checked and not frame.privacy_allowed:
            self._check_privacy()
            self.metrics.increment("privacy_frames_blocked")
            self._privacy_verified_frame_id = None
            await self.state.clear_screen_frame()
            if self.state.active_intent is not None:
                self._awaiting_first_frame_version = self.state.active_intent.version
            return

        privacy = self._check_privacy()
        if not privacy.allowed:
            self.metrics.increment("privacy_frames_blocked")
            self._privacy_verified_frame_id = None
            await self.state.clear_screen_frame()
            if self.state.active_intent is not None:
                self._awaiting_first_frame_version = self.state.active_intent.version
            return

        if frame.change_level == ChangeLevel.SIGNIFICANT or self.state.latest_screen_frame is None:
            if not frame.image_bytes:
                if not self._enable_screen_loop:
                    return
                refreshed: ScreenFrame | None = None
                with contextlib.suppress(ScreenCaptureError):
                    refreshed = await self.screen_observer.capture_once(
                        publish=False,
                        force_encode=True,
                    )
                if refreshed is None or not refreshed.image_bytes:
                    return
                if refreshed.privacy_checked and not refreshed.privacy_allowed:
                    self._check_privacy()
                    self.metrics.increment("privacy_frames_blocked")
                    self._privacy_verified_frame_id = None
                    await self.state.clear_screen_frame()
                    return
                if not self._check_privacy().allowed:
                    self.metrics.increment("privacy_frames_blocked")
                    self._privacy_verified_frame_id = None
                    await self.state.clear_screen_frame()
                    return
                frame = refreshed

            if (
                self.monitor_discovery is not None
                and self._baseline_topology is not None
                and self._baseline_topology.process_dpi_awareness == 0
            ):
                # Refresh baseline once capture initializes Windows DPI awareness (0 -> 1/2).
                refreshed = self.monitor_discovery.snapshot()
                if refreshed.process_dpi_awareness > 0:
                    self._baseline_topology = refreshed
            self._privacy_verified_frame_id = frame.frame_id
            await self.state.update_screen_frame(frame)
            self._publish_event(
                LoopName.OBSERVE,
                EventType.SCREEN_FRAME_UPDATED,
                {
                    "frame_id": frame.frame_id,
                    "width": frame.width,
                    "height": frame.height,
                    "change_score": frame.change_score,
                },
            )

            active_intent = self.state.active_intent
            if active_intent is not None:
                if self.inference_budget_exhausted:
                    self._latch_inference_budget_exhausted()
                    return
                reason = (
                    "user_instruction"
                    if self._awaiting_first_frame_version == active_intent.version
                    else "screen_updated"
                )
                self._awaiting_first_frame_version = None
                replaced = self.inference_queue.put(
                    InferenceRequest(
                        intent_version=active_intent.version,
                        reason=reason,
                        frame_id=frame.frame_id,
                    )
                )
                if replaced:
                    self.metrics.increment("inference_requests_replaced")
                self.metrics.record_latency_ms(
                    "inference_queue_depth", float(self.inference_queue.qsize())
                )

    async def _handle_transcript(self, event: TranscriptEvent) -> None:
        if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
            return

        self.metrics.increment("audio_transcription_events")
        self._publish_event(
            LoopName.LISTEN,
            EventType.SPEECH_TRANSCRIBED,
            {
                "intent_version": event.intent_version,
                "language": event.language,
                "segment_duration_ms": event.segment_duration_ms,
                "transcription_latency_ms": event.transcription_latency_ms,
            },
        )
        await self._on_new_intent_version(event.intent_version, source=event.source)

    async def _observe_loop(self) -> None:
        if not self._enable_screen_loop:
            await self._stop_event.wait()
            return

        backoff_s = 0.25
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            try:
                await self.screen_observer.run(
                    stop_event=self._stop_event,
                    on_frame=self._handle_observed_frame,
                )
                break
            except asyncio.CancelledError:
                raise
            except ScreenCaptureError as exc:
                self.metrics.increment("loop_failures")
                self.metrics.increment("observe_loop_restarts")
                self.logger.warning(
                    "Recoverable screen capture error (%s); restarting observer.",
                    self._sanitize(str(exc)),
                )
                with contextlib.suppress(Exception):
                    await self.screen_observer.close()
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff_s)
                    break
                except TimeoutError:
                    continue

    async def _listen_loop(self) -> None:
        if not self.settings.audio_enabled and not self.audio_observer._allow_activation:
            self.logger.info("LISTEN loop idle: microphone disabled (AUDIO_ENABLED=false).")
            await self._stop_event.wait()
            return

        while (
            not self._stop_event.is_set()
            and not self._listen_stop_event.is_set()
            and not self.state.emergency_stop_event.is_set()
        ):
            try:
                await self.audio_observer.run(
                    stop_event=self._listen_stop_event,
                    on_transcript=self._handle_transcript,
                )
                break
            except asyncio.CancelledError:
                raise
            except (AudioCaptureError, AudioTranscriptionError) as exc:
                self.metrics.increment("loop_failures")
                self.logger.warning(
                    "LISTEN loop stopped after audio error (%s); other loops remain active.",
                    self._sanitize(str(exc)),
                )
                await self._stop_event.wait()
                break

    async def _infer_loop(self) -> None:
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            if self.inference_budget_exhausted:
                self._latch_inference_budget_exhausted()
                await self._stop_event.wait()
                break

            request = await self.inference_queue.get()
            if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
                break
            if request is None:
                continue

            if self.inference_budget_exhausted:
                self._latch_inference_budget_exhausted()
                await self._stop_event.wait()
                break

            if not self.settings.ai_enabled:
                self.metrics.increment("ai_requests_blocked_disabled")
                continue

            intent = self.state.active_intent
            if intent is None or not intent.instruction.strip():
                continue

            frame = self.state.latest_screen_frame
            if frame is None:
                self._awaiting_first_frame_version = intent.version
                continue

            needs_refresh = (
                not frame.image_bytes
                or frame.is_expired(self.settings.frame_max_age_ms)
                or (
                    request.reason == "user_instruction"
                    and self._enable_screen_loop
                    and frame.age_ms() > 250.0
                )
            )
            if needs_refresh:
                # A static desktop produces UNCHANGED frames (or MINOR sub-threshold diffs)
                # that are filtered from latest_screen_frame; capture one fresh encoded frame
                # on demand instead of sending stale pixels or empty image_bytes to Gemini.
                refreshed: ScreenFrame | None = None
                if self._enable_screen_loop:
                    with contextlib.suppress(ScreenCaptureError):
                        refreshed = await self.screen_observer.capture_once(
                            publish=False,
                            force_encode=True,
                        )
                if refreshed is not None:
                    if refreshed.privacy_checked and not refreshed.privacy_allowed:
                        self._check_privacy()
                        self.metrics.increment("ai_requests_blocked_privacy")
                        self._privacy_verified_frame_id = None
                        await self.state.clear_screen_frame()
                        self._awaiting_first_frame_version = intent.version
                        continue
                    if not refreshed.image_bytes or refreshed.is_expired(
                        self.settings.frame_max_age_ms
                    ):
                        self.metrics.increment("ai_requests_blocked_stale_frame")
                        continue
                    self._privacy_verified_frame_id = refreshed.frame_id
                    await self.state.update_screen_frame(refreshed)
                    frame = refreshed
                elif not frame.image_bytes or frame.is_expired(self.settings.frame_max_age_ms):
                    self.metrics.increment("ai_requests_blocked_stale_frame")
                    continue

            if (frame.privacy_checked and not frame.privacy_allowed) or (
                self._privacy_verified_frame_id != frame.frame_id
            ):
                self.metrics.increment("ai_requests_blocked_privacy")
                self._privacy_verified_frame_id = None
                await self.state.clear_screen_frame()
                self._awaiting_first_frame_version = intent.version
                continue

            privacy = self._check_privacy()
            if not privacy.allowed:
                self.metrics.increment("ai_requests_blocked_privacy")
                self._privacy_verified_frame_id = None
                await self.state.clear_screen_frame()
                self._awaiting_first_frame_version = intent.version
                continue

            self._publish_event(
                LoopName.INFER,
                EventType.INFERENCE_REQUESTED,
                {
                    "intent_version": intent.version,
                    "frame_id": frame.frame_id,
                    "reason": request.reason,
                },
            )

            self._inflight_infer_task = asyncio.create_task(
                self.gemini_client.infer_actions(
                    frame=frame,
                    intent=intent,
                    context={"source": intent.source, "frame_id": frame.frame_id},
                ),
                name=f"infer-v{intent.version}",
            )
            try:
                resp = await self._inflight_infer_task
            except asyncio.CancelledError:
                if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
                    raise
                self.metrics.increment("stale_inference_count")
                if self.budget_limiter.is_session_budget_exhausted:
                    self._latch_inference_budget_exhausted()
                    await self._stop_event.wait()
                    break
                continue
            except GeminiInferenceBlockedError as exc:
                self.metrics.increment("loop_failures")
                safe_err = self._sanitize(str(exc))
                if (
                    self.budget_limiter.is_session_budget_exhausted
                    or "session_budget_exhausted" in safe_err
                ):
                    self._latch_inference_budget_exhausted(
                        failure_reason=self._inference_failure_reason or safe_err
                    )
                    await self._stop_event.wait()
                    break
                self._inference_failure_reason = safe_err
                self.logger.warning("INFER error handled safely: %s", safe_err)
                continue
            except GeminiApiError as exc:
                self.metrics.increment("loop_failures")
                safe_err = self._sanitize_explanation(str(exc), max_length=320)
                self._inference_failure_reason = safe_err
                req_id = getattr(exc, "request_id", None)
                if req_id is None or req_id not in self._audited_failed_request_ids:
                    if req_id:
                        self._audited_failed_request_ids.add(req_id)
                    status_code = getattr(exc, "status_code", None)
                    cat = getattr(exc, "category", None)
                    cat_value = cat.value if hasattr(cat, "value") else str(cat or "unknown")
                    self.audit_logger.record(
                        "inference_failed",
                        intent_version=intent.version,
                        reason=safe_err,
                        details={
                            "request_id": req_id,
                            "session_id": self.audit_logger.session_id,
                            "model": self.settings.gemini_model,
                            "status_code": status_code,
                            "error_category": cat_value,
                            "error_description": safe_err,
                        },
                    )
                self.logger.warning("INFER error handled safely: %s", safe_err)
                if self.budget_limiter.is_session_budget_exhausted:
                    self._latch_inference_budget_exhausted(failure_reason=safe_err)
                    await self._stop_event.wait()
                    break
                continue
            except (
                GeminiResponseParseError,
                StaleIntentError,
                MissingScreenshotError,
                MalformedScreenshotError,
                EmptyInstructionError,
            ) as exc:
                self.metrics.increment("loop_failures")
                safe_err = self._sanitize(str(exc))
                self._inference_failure_reason = safe_err
                self.logger.warning("INFER error handled safely: %s", safe_err)
                if self.budget_limiter.is_session_budget_exhausted:
                    self._latch_inference_budget_exhausted(failure_reason=safe_err)
                    await self._stop_event.wait()
                    break
                continue
            finally:
                self._inflight_infer_task = None

            if (
                resp.is_stale
                or resp.batch.status == BatchStatus.STALE
                or not await self.intent_manager.is_current(resp.batch.intent_version)
            ):
                self.metrics.increment("stale_inference_count")
                if self.budget_limiter.is_session_budget_exhausted:
                    self._latch_inference_budget_exhausted()
                    await self._stop_event.wait()
                    break
                continue

            self._inference_failure_reason = None
            self._inference_stop_reason = None
            status_val = resp.batch.status.value
            self._last_inference_status = status_val
            self._last_inference_ms = round(resp.inference_latency_ms, 3)
            command_count = len(resp.batch.commands)
            safe_explanation = self._sanitize_explanation(resp.batch.explanation)
            image_diag = getattr(resp, "image_diagnostics", None) or {}
            event_payload = {
                "request_id": resp.request_id,
                "intent_version": resp.batch.intent_version,
                "status": status_val,
                "command_count": command_count,
                "explanation": safe_explanation,
                "prompt_tokens": resp.prompt_tokens,
                "output_tokens": resp.output_tokens,
                "total_tokens": resp.total_tokens,
                "inference_ms": self._last_inference_ms,
            }
            if image_diag:
                event_payload["frame_id"] = image_diag.get("frame_id")
                event_payload["monitor_index"] = image_diag.get("monitor_index")
            self._publish_event(
                LoopName.INFER,
                EventType.INFERENCE_COMPLETED,
                event_payload,
            )
            audit_details = {
                "request_id": resp.request_id,
                "status": status_val,
                "command_count": command_count,
                "explanation": safe_explanation,
                "prompt_tokens": resp.prompt_tokens,
                "output_tokens": resp.output_tokens,
                "total_tokens": resp.total_tokens,
                "inference_ms": self._last_inference_ms,
            }
            if image_diag:
                audit_details.update(image_diag)
            self.audit_logger.record(
                "inference_completed",
                intent_version=resp.batch.intent_version,
                details=audit_details,
            )

            if resp.batch.status == BatchStatus.READY and resp.batch.commands:
                evicted = self.batch_queue.put(resp.batch)
                if evicted:
                    self.metrics.increment("command_batches_dropped")
                self.metrics.record_latency_ms(
                    "command_queue_depth", float(self.batch_queue.qsize())
                )
                self._publish_event(
                    LoopName.INFER,
                    EventType.COMMAND_BATCH_READY,
                    {
                        "request_id": resp.request_id,
                        "intent_version": resp.batch.intent_version,
                        "command_count": len(resp.batch.commands),
                    },
                )

            if self.budget_limiter.is_session_budget_exhausted:
                self._latch_inference_budget_exhausted()
                await self._stop_event.wait()
                break

    async def _next_batch_or_legacy_command(self) -> CommandBatch | None:
        if not self.command_queue.empty():
            cmd = self.command_queue.get_nowait()
            self.command_queue.task_done()
            return CommandBatch(
                intent_version=cmd.intent_version,
                commands=[cmd],
                explanation=cmd.reasoning_summary,
            )

        batch_task = asyncio.create_task(self.batch_queue.get(), name="wait-batch-queue")
        cmd_task = asyncio.create_task(self.command_queue.get(), name="wait-legacy-queue")
        try:
            done, pending = await asyncio.wait(
                {batch_task, cmd_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            for task in (batch_task, cmd_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(batch_task, cmd_task, return_exceptions=True)
            raise

        if batch_task in done:
            item = batch_task.result()
            return item if isinstance(item, CommandBatch) else None

        cmd = cmd_task.result()
        self.command_queue.task_done()
        return CommandBatch(
            intent_version=cmd.intent_version,
            commands=[cmd],
            explanation=cmd.reasoning_summary,
        )

    async def _execute_loop(self) -> None:
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            batch = await self._next_batch_or_legacy_command()
            if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
                break
            if batch is None:
                continue

            if self.emergency_controller.is_stopped or self._execution_uncertain_in_flight:
                self.metrics.increment("actions_rejected", len(batch.commands))
                continue

            if not await self.intent_manager.is_current(batch.intent_version):
                self.metrics.increment("actions_rejected", len(batch.commands))
                self.metrics.increment("stale_batches_rejected")
                continue

            pre_exec_frame = self.state.latest_screen_frame or self.screen_observer.latest_frame
            pre_exec_frame_id = pre_exec_frame.frame_id if pre_exec_frame is not None else None
            pre_exec_frame_hash = pre_exec_frame.image_hash if pre_exec_frame is not None else None

            self._publish_event(
                LoopName.EXECUTE,
                EventType.COMMAND_EXECUTION_STARTED,
                {
                    "request_id": batch.request_id,
                    "intent_version": batch.intent_version,
                    "command_count": len(batch.commands),
                    "actions": [cmd.action.value for cmd in batch.commands],
                    "pre_exec_frame_id": pre_exec_frame_id,
                    "pre_exec_frame_hash": pre_exec_frame_hash,
                },
            )

            topology: MonitorTopologySnapshot | None = None
            monitor_geometry: MonitorGeometry | None = None
            if self.monitor_discovery is not None:
                topology = self.monitor_discovery.snapshot()
                monitor_geometry = topology.get_monitor(self.settings.screen_monitor_index)

            if getattr(self.execution_controller, "privacy_gate", None) is None:
                self.execution_controller.privacy_gate = self.privacy_gate
            if getattr(self.execution_controller, "audit_logger", None) is None:
                self.execution_controller.audit_logger = self.audit_logger

            self._execution_in_flight = True
            try:
                report = await self.execution_controller.execute_batch(
                    batch,
                    current_intent_version=self.state.intent_version,
                    screen_dimensions=self.state.screen_dimensions,
                    monitor_geometry=monitor_geometry,
                    dry_run=self._dry_run_execution,
                    topology=topology,
                    previous_topology=self._baseline_topology,
                    allow_mixed_dpi=self._allow_mixed_dpi,
                )
            except asyncio.CancelledError:
                was_worker_active = getattr(
                    self.execution_controller, "worker_dispatch_in_flight", True
                )
                if was_worker_active:
                    self._execution_uncertain_in_flight = True
                    self.logger.warning(
                        "EXECUTE cancelled while worker operation may still be in flight; "
                        "input release triggered and further dispatch blocked."
                    )
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                self.audit_logger.record(
                    "execution_loop_cancelled",
                    intent_version=batch.intent_version,
                    reason=(
                        f"emergency_stop:{self.emergency_controller.reason}"
                        if self.emergency_controller.is_stopped
                        else "execute_task_cancelled"
                    ),
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=not was_worker_active,
                    uncertain=was_worker_active,
                )
                raise
            finally:
                self._execution_in_flight = False

            if report.uncertain_count > 0:
                self._execution_uncertain_in_flight = True
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                self.logger.warning(
                    "EXECUTE cancelled while worker operation may still be in flight; "
                    "input release triggered and further dispatch blocked."
                )

            if report.cancelled_count > 0 or report.uncertain_count > 0:
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                self.audit_logger.record(
                    "batch_execution_cancelled",
                    intent_version=report.intent_version,
                    reason=report.stop_reason or "execution_cancelled",
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=self.execution_controller.worker_completed,
                    partial_execution=report.partial_execution,
                    uncertain=report.uncertain_count > 0,
                    details={
                        "executed": report.executed_count,
                        "cancelled": report.cancelled_count,
                        "uncertain": report.uncertain_count,
                    },
                )
                self._publish_event(
                    LoopName.EXECUTE,
                    EventType.COMMAND_EXECUTION_CANCELLED,
                    {
                        "request_id": report.request_id,
                        "intent_version": report.intent_version,
                        "executed": report.executed_count,
                        "cancelled": report.cancelled_count,
                        "uncertain": report.uncertain_count,
                        "partial_execution": report.partial_execution,
                        "emergency_stop": self.emergency_controller.is_stopped,
                        "stop_reason": report.stop_reason,
                        "worker_completed": self.execution_controller.worker_completed,
                    },
                )
                break

            post_exec_snapshot = self.screen_observer.latest_frame or self.state.latest_screen_frame
            baseline_frame_id = max(
                pre_exec_frame_id or 0,
                post_exec_snapshot.frame_id if post_exec_snapshot is not None else 0,
            )
            expected_typed_text: str | None = None
            launch_proc_verified: bool | None = None
            launch_fg_verified: bool | None = None
            for res, cmd in zip(report.results, batch.commands, strict=False):
                if res.status.value == "executed" and cmd.action == ActionType.TYPE and cmd.text:
                    expected_typed_text = cmd.text
                if res.status.value == "executed" and cmd.action == ActionType.LAUNCH_APP:
                    launch_proc_verified = res.launch_process_verified
                    launch_fg_verified = res.launch_foreground_verified

            self._publish_event(
                LoopName.EXECUTE,
                EventType.COMMAND_EXECUTION_COMPLETED,
                {
                    "request_id": report.request_id,
                    "intent_version": report.intent_version,
                    "executed": report.executed_count,
                    "dry_run": report.dry_run_count,
                    "rejected": report.rejected_count,
                    "failed": report.failed_count,
                    "stale": report.stale_count,
                    "cancelled": report.cancelled_count,
                    "uncertain": report.uncertain_count,
                    "partial_execution": report.partial_execution,
                    "stopped_early": report.stopped_early,
                    "stop_reason": report.stop_reason,
                    "rejected_details": list(report.rejected_details),
                    "final_completed_at_monotonic": report.final_executed_completed_at,
                    "baseline_frame_id": baseline_frame_id if baseline_frame_id > 0 else None,
                    "pre_exec_frame_hash": pre_exec_frame_hash,
                    "expected_typed_text": expected_typed_text,
                    "expected_target_process": batch.expected_target_process,
                    "launch_process_verified": launch_proc_verified,
                    "launch_foreground_verified": launch_fg_verified,
                    "source_image_dimensions": (
                        list(batch.source_image_dimensions)
                        if batch.source_image_dimensions is not None
                        else None
                    ),
                    "original_screen_dimensions": (
                        list(batch.original_screen_dimensions)
                        if batch.original_screen_dimensions is not None
                        else None
                    ),
                    "confirmation_wait_ms": round(report.confirmation_wait_ms, 3),
                    "action_dispatch_ms": round(report.action_dispatch_ms, 3),
                    "action_total_ms": round(report.action_total_ms, 3),
                },
            )

    def snapshot_metrics(self) -> dict[str, Any]:
        """Return observed metrics snapshot merged with current queue depths."""
        snap = self.metrics.snapshot()
        snap["queues"] = {
            "inference_queue_depth": self.inference_queue.qsize(),
            "inference_requests_replaced": self.inference_queue.replaced_requests,
            "batch_queue_depth": self.batch_queue.qsize(),
            "batch_queue_dropped": self.batch_queue.dropped_batches,
            "event_bus_depth": self.event_bus.qsize(),
            "event_bus_dropped": self.event_bus.dropped_events,
            "frame_buffer_dropped": self.frame_buffer.dropped_frames,
        }
        last_report = self.execution_controller.last_batch_report
        snap["lifecycle_state"] = self.state.lifecycle_state.value
        snap["intent_version"] = self.state.intent_version
        snap["inference_budget_exhausted"] = self.inference_budget_exhausted
        snap["inference_stop_reason"] = self._inference_stop_reason
        snap["inference_failure_reason"] = self._inference_failure_reason
        snap["last_inference_status"] = self._last_inference_status
        snap["last_inference_ms"] = self._last_inference_ms
        snap["session_calls"] = self.budget_limiter.session_calls
        snap["session_budget_limit"] = self.budget_limiter.max_calls_per_session
        snap["emergency_stopped"] = (
            self._emergency_triggered or self.emergency_controller.is_stopped
        )
        snap["emergency_reason"] = (
            self.emergency_controller.reason or self.state.emergency_stop_reason
        )
        snap["execution_uncertain_in_flight"] = self._execution_uncertain_in_flight
        snap["worker_completed"] = self.execution_controller.worker_completed
        snap["partial_execution"] = (
            last_report.partial_execution if last_report is not None else False
        )
        snap["audit_log_path"] = (
            str(self.audit_logger.log_path) if self.audit_logger.enabled else None
        )
        return snap
