"""Four-loop concurrent orchestrator for OBSERVE, LISTEN, INFER, and EXECUTE."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from app.core.config import AppSettings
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
from app.monitoring.logger import redact_text
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import (
    AudioCaptureError,
    AudioObserver,
    AudioTranscriptionError,
    VoiceListener,
)
from app.perception.privacy import PrivacyDecision, PrivacyGate
from app.perception.screen import ScreenCaptureError, ScreenObserver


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
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger("skypilot.orchestrator")
        self.metrics = metrics or MetricsCollector(enabled=settings.benchmark_enabled)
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

        self.execution_controller = execution_controller or ExecutionController(
            settings=settings,
            intent_manager=self.intent_manager,
            metrics=self.metrics,
            logger=self.logger,
            confirmation_handler=confirmation_handler,
            emergency_controller=emergency_controller,
        )
        self.action_validator = self.execution_controller.validator
        self.mouse_executor = self.execution_controller.mouse_executor
        self.keyboard_executor = self.execution_controller.keyboard_executor
        self.emergency_controller = self.execution_controller.emergency_controller
        if self.emergency_controller._shared_state is None:
            self.emergency_controller._shared_state = self.state

        self._stop_event = asyncio.Event()
        self._stop_lock = asyncio.Lock()
        self._tasks: dict[LoopName, asyncio.Task[None]] = {}
        self._inflight_infer_task: asyncio.Task[GeminiResponse] | None = None
        self._awaiting_first_frame_version: int | None = None
        self._execution_in_flight = False
        self._execution_uncertain_in_flight = False
        self._shutdown_reason: str | None = None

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

    def _publish_event(self, loop: LoopName, event_type: EventType, payload: object) -> None:
        evicted = self.event_bus.publish(
            AgentEvent(loop=loop, event_type=event_type.value, payload=payload)
        )
        if evicted:
            self.metrics.increment("event_bus_dropped")

    def _sanitize(self, text: str) -> str:
        return redact_text(text, secrets=self.settings.secret_values())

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
        self.state.intent_changed_event.set()
        self.state.frame_updated_event.set()
        self.inference_queue.wake()
        self.batch_queue.wake()

    async def start(self) -> None:
        """Start all four concurrent loops and transition lifecycle state to RUNNING."""
        if self.is_running:
            raise RuntimeError("Orchestrator is already running.")
        if self.emergency_controller.is_stopped or self.state.emergency_stop_event.is_set():
            raise RuntimeError("Cannot start Orchestrator while emergency stop is active.")

        self._stop_event.clear()
        self._shutdown_reason = None
        self._execution_uncertain_in_flight = False
        self._privacy_paused = False
        self._privacy_verified_frame_id = None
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

            shutdown_ms = (time.perf_counter_ns() - shutdown_start_ns) / 1_000_000.0
            self.metrics.record_latency_ms("orchestrator_shutdown", shutdown_ms)
            self._publish_event(
                LoopName.EXECUTE,
                EventType.SYSTEM_SHUTDOWN,
                {
                    "reason": self._shutdown_reason or "orchestrator_stop",
                    "shutdown_ms": shutdown_ms,
                },
            )

            if self.state.lifecycle_state not in (
                AgentLifecycleState.EMERGENCY_STOPPED,
                AgentLifecycleState.ERROR,
            ):
                await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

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
        await self.state.trigger_emergency_stop(reason)
        self.emergency_controller.trigger_sync(reason)
        self.mouse_executor.emergency_release()
        self.keyboard_executor.emergency_release()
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
    ) -> tuple[bool, ScreenFrame | None]:
        """Wait briefly for a newer non-blocked ScreenFrame and report visual change."""
        deadline = time.perf_counter() + max(0.05, timeout_seconds)
        latest = self.state.latest_screen_frame
        if (
            latest is not None
            and (previous_frame_id is None or latest.frame_id > previous_frame_id)
            and (previous_image_hash is None or latest.image_hash != previous_image_hash)
        ):
            return True, latest

        while time.perf_counter() < deadline and not self._stop_event.is_set():
            self.state.frame_updated_event.clear()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(self.state.frame_updated_event.wait(), timeout=remaining)
            except TimeoutError:
                break
            latest = self.state.latest_screen_frame
            if latest is None:
                continue
            if (previous_frame_id is None or latest.frame_id > previous_frame_id) and (
                previous_image_hash is None or latest.image_hash != previous_image_hash
            ):
                return True, latest
        return False, self.state.latest_screen_frame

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

        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            try:
                await self.audio_observer.run(
                    stop_event=self._stop_event,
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
            request = await self.inference_queue.get()
            if self._stop_event.is_set() or self.state.emergency_stop_event.is_set():
                break
            if request is None:
                continue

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

            if frame.is_expired(self.settings.frame_max_age_ms):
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
                continue
            except (
                GeminiInferenceBlockedError,
                GeminiApiError,
                GeminiResponseParseError,
                StaleIntentError,
                MissingScreenshotError,
                MalformedScreenshotError,
                EmptyInstructionError,
            ) as exc:
                self.metrics.increment("loop_failures")
                self.logger.warning("INFER error handled safely: %s", self._sanitize(str(exc)))
                continue
            finally:
                self._inflight_infer_task = None

            if (
                resp.is_stale
                or resp.batch.status == BatchStatus.STALE
                or not await self.intent_manager.is_current(resp.batch.intent_version)
            ):
                self.metrics.increment("stale_inference_count")
                continue

            self._publish_event(
                LoopName.INFER,
                EventType.INFERENCE_COMPLETED,
                {
                    "request_id": resp.request_id,
                    "intent_version": resp.batch.intent_version,
                    "status": resp.batch.status.value,
                    "command_count": len(resp.batch.commands),
                },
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

            self._publish_event(
                LoopName.EXECUTE,
                EventType.COMMAND_EXECUTION_STARTED,
                {
                    "request_id": batch.request_id,
                    "intent_version": batch.intent_version,
                    "command_count": len(batch.commands),
                },
            )

            topology: MonitorTopologySnapshot | None = None
            monitor_geometry: MonitorGeometry | None = None
            if self.monitor_discovery is not None:
                topology = self.monitor_discovery.snapshot()
                monitor_geometry = topology.get_monitor(self.settings.screen_monitor_index)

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
                self._execution_uncertain_in_flight = True
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                self.logger.warning(
                    "EXECUTE cancelled while worker operation may still be in flight; "
                    "input release triggered and further dispatch blocked."
                )
                raise
            finally:
                self._execution_in_flight = False

            if report.cancelled_count > 0:
                self._execution_uncertain_in_flight = True
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()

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
        snap["lifecycle_state"] = self.state.lifecycle_state.value
        snap["intent_version"] = self.state.intent_version
        return snap
