"""Four-loop asynchronous coordinator for OBSERVE, LISTEN, INFER, and EXECUTE."""

from __future__ import annotations

import asyncio
import logging

from app.core.config import AppSettings
from app.core.events import AsyncEventBus, LatestFrameBuffer, LoopName
from app.core.state import AgentLifecycleState, SessionBudgetLimiter, SharedState
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import MouseExecutor
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand
from app.intelligence.gemini import GeminiClient
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import VoiceListener
from app.perception.screen import ScreenObserver


class Orchestrator:
    """Manages lifecycle, backpressure, cancellation, and safety across the 4 loops."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        logger: logging.Logger | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger("skypilot.orchestrator")
        self.metrics = metrics or MetricsCollector(enabled=settings.benchmark_enabled)

        self.budget_limiter = SessionBudgetLimiter(
            max_calls_per_minute=settings.ai_max_calls_per_minute,
            max_calls_per_session=settings.ai_max_calls_per_session,
            min_request_interval_seconds=settings.ai_min_request_interval_seconds,
        )
        self.state = SharedState(budget_limiter=self.budget_limiter)
        self.frame_buffer = LatestFrameBuffer()
        self.event_bus = AsyncEventBus(maxsize=64)
        self.command_queue: asyncio.Queue[ComputerCommand] = asyncio.Queue(maxsize=8)

        self.screen_observer = ScreenObserver(
            settings=settings,
            metrics=self.metrics,
            frame_buffer=self.frame_buffer,
        )
        self.intent_manager = IntentManager(state=self.state)
        self.voice_listener = VoiceListener(
            settings=settings,
            metrics=self.metrics,
            intent_manager=self.intent_manager,
            event_bus=self.event_bus,
        )
        self.audio_observer = self.voice_listener.observer
        self.gemini_client = GeminiClient(
            settings=settings,
            budget_limiter=self.budget_limiter,
            intent_manager=self.intent_manager,
            metrics=self.metrics,
            logger=self.logger,
        )
        self.action_validator = ActionValidator(settings=settings)
        self.mouse_executor = MouseExecutor(settings=settings, validator=self.action_validator)
        self.keyboard_executor = KeyboardExecutor(
            settings=settings, validator=self.action_validator
        )

        self._stop_event = asyncio.Event()
        self._tasks: dict[LoopName, asyncio.Task[None]] = {}

    async def start_dry_run(self) -> None:
        """Verify initialization boundaries and shutdown cleanly without AI or desktop IO."""
        await self.state.set_lifecycle_state(AgentLifecycleState.STARTING)
        self.logger.info(
            "SkyPilot AI foundation initialized (AI_ENABLED=%s, EXECUTION_ENABLED=%s).",
            self.settings.ai_enabled,
            self.settings.execution_enabled,
        )
        await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

    async def run(self, *, duration_seconds: float | None = None) -> None:
        """Launch all four concurrent loops until stopped or duration expires."""
        self._stop_event.clear()
        await self.state.set_lifecycle_state(AgentLifecycleState.RUNNING)

        self._tasks = {
            LoopName.OBSERVE: asyncio.create_task(self._observe_loop(), name="loop-observe"),
            LoopName.LISTEN: asyncio.create_task(self._listen_loop(), name="loop-listen"),
            LoopName.INFER: asyncio.create_task(self._infer_loop(), name="loop-infer"),
            LoopName.EXECUTE: asyncio.create_task(self._execute_loop(), name="loop-execute"),
        }

        try:
            if duration_seconds is not None:
                await asyncio.sleep(duration_seconds)
                await self.stop()
            else:
                await asyncio.gather(*self._tasks.values())
        except asyncio.CancelledError:
            await self.stop()
            raise
        finally:
            if self.state.lifecycle_state not in (
                AgentLifecycleState.EMERGENCY_STOPPED,
                AgentLifecycleState.ERROR,
            ):
                await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

    async def stop(self) -> None:
        """Request graceful cancellation of all four concurrent loops."""
        if self.state.lifecycle_state != AgentLifecycleState.EMERGENCY_STOPPED:
            await self.state.set_lifecycle_state(AgentLifecycleState.STOPPING)
        self._stop_event.set()
        self.state.intent_changed_event.set()

        tasks = list(self._tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

        if self.state.lifecycle_state != AgentLifecycleState.EMERGENCY_STOPPED:
            await self.state.set_lifecycle_state(AgentLifecycleState.STOPPED)

    async def emergency_stop(self, reason: str = "operator_requested") -> None:
        """Immediately latch emergency stop, release inputs, and cancel all loops."""
        await self.state.trigger_emergency_stop(reason)
        self.mouse_executor.emergency_release()
        self.keyboard_executor.emergency_release()
        self.frame_buffer.clear()
        await self.audio_observer.close()
        await self.stop()

    async def _observe_loop(self) -> None:
        # TODO(milestone-perception): Integrate ScreenObserver.capture_loop() using MSS + OpenCV.
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            await asyncio.sleep(0.05)

    async def _listen_loop(self) -> None:
        # TODO(milestone-voice): Integrate VoiceListener using sounddevice + faster-whisper.
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            await asyncio.sleep(0.05)

    async def _infer_loop(self) -> None:
        # TODO(milestone-intelligence): Wake on frame/intent events, check AI_ENABLED & budget,
        # invoke GeminiClient, and enqueue validated commands with current intent_version.
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            try:
                await asyncio.wait_for(self.state.intent_changed_event.wait(), timeout=0.1)
                self.state.intent_changed_event.clear()
            except TimeoutError:
                continue

    async def _execute_loop(self) -> None:
        # TODO(milestone-execution): Consume commands, validate age/version/bounds/allowlist,
        # require confirmation when enabled, and dispatch to mouse/keyboard executors.
        while not self._stop_event.is_set() and not self.state.emergency_stop_event.is_set():
            try:
                command = await asyncio.wait_for(self.command_queue.get(), timeout=0.1)
            except TimeoutError:
                continue

            validation = self.action_validator.validate(
                command=command,
                current_intent_version=self.state.intent_version,
                screen_dimensions=self.state.screen_dimensions,
                emergency_stopped=self.state.emergency_stop_event.is_set(),
            )
            if not validation.is_valid:
                self.metrics.increment("commands_rejected")
                self.logger.warning("Rejected command: %s", validation.rejection_reason)
            self.command_queue.task_done()
