"""Sequential desktop execution controller coordinating safety, dispatch, and reporting."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.core.config import ActionType, AppSettings
from app.execution.coordinates import (
    CoordinateMapper,
    MonitorGeometry,
    MonitorTopologySnapshot,
)
from app.execution.emergency import EmergencyStopController
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import (
    ExecutionBlockedError,
    ExecutionDispatchError,
    MouseExecutor,
)
from app.execution.results import BatchExecutionReport, ExecutionResult, ExecutionStatus
from app.execution.validator import ActionValidator
from app.intelligence.commands import BatchStatus, CommandBatch, ComputerCommand
from app.intelligence.intent import IntentManager
from app.monitoring.logger import redact_text
from app.monitoring.metrics import MetricsCollector

ConfirmationCallback = Callable[[ComputerCommand], Awaitable[bool] | bool]


class ExecutionController:
    """Executes validated CommandBatches sequentially without blocking asyncio."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        validator: ActionValidator | None = None,
        mouse_executor: MouseExecutor | None = None,
        keyboard_executor: KeyboardExecutor | None = None,
        emergency_controller: EmergencyStopController | None = None,
        intent_manager: IntentManager | None = None,
        metrics: MetricsCollector | None = None,
        logger: logging.Logger | None = None,
        confirmation_handler: ConfirmationCallback | None = None,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self.logger = logger or logging.getLogger("skypilot.execution")
        self.intent_manager = intent_manager
        self._confirmation_handler = confirmation_handler

        # Single shared worker ensures mouse and keyboard actions never race.
        self._worker_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="skypilot-exec",
        )
        self.validator = validator or ActionValidator(
            settings=settings,
            coordinate_mapper=CoordinateMapper(),
        )
        self.mouse_executor = mouse_executor or MouseExecutor(
            settings=settings,
            validator=self.validator,
            backend_factory=backend_factory,
            executor=self._worker_executor,
        )
        self.keyboard_executor = keyboard_executor or KeyboardExecutor(
            settings=settings,
            validator=self.validator,
            backend_factory=backend_factory,
            executor=self._worker_executor,
        )
        self.emergency_controller = emergency_controller or EmergencyStopController(
            mouse_executor=self.mouse_executor,
            keyboard_executor=self.keyboard_executor,
            hotkey_spec=settings.execution_emergency_hotkey,
        )
        self._execution_lock = asyncio.Lock()

    def _sanitize(self, message: str) -> str:
        return redact_text(message, secrets=self.settings.secret_values())

    async def _resolve_confirmation(
        self,
        command: ComputerCommand,
        *,
        confirmed: bool,
    ) -> bool:
        if confirmed:
            return True
        needs_confirm = self.settings.require_action_confirmation or command.requires_confirmation
        if not needs_confirm:
            return True
        if self._confirmation_handler is None:
            return False
        decision = self._confirmation_handler(command)
        if asyncio.iscoroutine(decision):
            return bool(await decision)
        return bool(decision)

    async def execute_command(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        monitor_geometry: MonitorGeometry | None = None,
        confirmed: bool = False,
        dry_run: bool = False,
        command_id: str | None = None,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
    ) -> ExecutionResult:
        """Validate, authorize, and dispatch one command sequentially."""
        cmd_id = command_id or uuid.uuid4().hex[:12]
        async with self._execution_lock:
            current_task = asyncio.current_task()
            if current_task is not None:
                self.emergency_controller.register_task(current_task)

            started_at = time.perf_counter()
            val_start_ns = time.perf_counter_ns()

            if self.emergency_controller.is_stopped:
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.REJECTED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="emergency_stop",
                    error_description="emergency_stop_active",
                )

            if self.intent_manager is not None and not await self.intent_manager.is_current(
                command.intent_version
            ):
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.STALE,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="stale_intent",
                    error_description="stale_intent_version",
                )

            effective_confirmed = await self._resolve_confirmation(command, confirmed=confirmed)
            validation = self.validator.validate(
                command=command,
                current_intent_version=current_intent_version,
                screen_dimensions=screen_dimensions,
                emergency_stopped=self.emergency_controller.is_stopped,
                confirmed=effective_confirmed,
                dry_run=dry_run,
                monitor_geometry=monitor_geometry,
                topology=topology,
                previous_topology=previous_topology,
                allow_mixed_dpi=allow_mixed_dpi,
            )
            val_ms = (time.perf_counter_ns() - val_start_ns) / 1_000_000.0
            if self.metrics:
                self.metrics.record_latency_ms("execution_validation", val_ms)

            if not validation.is_valid:
                completed_at = time.perf_counter()
                reason = validation.rejection_reason or "validation_rejected"
                status = (
                    ExecutionStatus.STALE
                    if reason == "stale_intent_version"
                    else ExecutionStatus.REJECTED
                )
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=status,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="validation",
                    error_description=self._sanitize(reason),
                    validation_latency_ms=val_ms,
                )

            mapped_x = (
                validation.mapped_coordinates.x if validation.mapped_coordinates else command.x
            )
            mapped_y = (
                validation.mapped_coordinates.y if validation.mapped_coordinates else command.y
            )

            if dry_run:
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_dry_run")
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.DRY_RUN,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    mapped_x=mapped_x,
                    mapped_y=mapped_y,
                    validation_latency_ms=val_ms,
                )

            dispatch_start_ns = time.perf_counter_ns()
            try:
                if command.action in MouseExecutor.SUPPORTED_ACTIONS:
                    mapped_x, mapped_y = await self.mouse_executor.execute(
                        command,
                        current_intent_version=current_intent_version,
                        screen_dimensions=screen_dimensions,
                        emergency_stopped=self.emergency_controller.is_stopped,
                        confirmed=effective_confirmed,
                        dry_run=False,
                        monitor_geometry=monitor_geometry,
                        topology=topology,
                        previous_topology=previous_topology,
                        allow_mixed_dpi=allow_mixed_dpi,
                    )
                elif command.action in KeyboardExecutor.SUPPORTED_ACTIONS:
                    await self.keyboard_executor.execute(
                        command,
                        current_intent_version=current_intent_version,
                        screen_dimensions=screen_dimensions,
                        emergency_stopped=self.emergency_controller.is_stopped,
                        confirmed=effective_confirmed,
                        dry_run=False,
                    )
                elif command.action == ActionType.WAIT:
                    assert command.wait_ms is not None
                    await asyncio.sleep(command.wait_ms / 1000.0)
                else:
                    raise ExecutionBlockedError(f"Unsupported action: {command.action.value}")

                dispatch_ms = (time.perf_counter_ns() - dispatch_start_ns) / 1_000_000.0
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.record_latency_ms("execution_dispatch", dispatch_ms)
                    self.metrics.record_latency_ms(
                        "execution_end_to_end",
                        (completed_at - started_at) * 1000.0,
                    )
                    self.metrics.increment("actions_executed")

                self.logger.info(
                    "Executed desktop action %s (intent_v=%d, duration=%.2fms)",
                    command.action.value,
                    command.intent_version,
                    (completed_at - started_at) * 1000.0,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.EXECUTED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    mapped_x=mapped_x,
                    mapped_y=mapped_y,
                    validation_latency_ms=val_ms,
                    dispatch_latency_ms=dispatch_ms,
                )
            except asyncio.CancelledError:
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_cancelled")
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.CANCELLED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="cancelled",
                    error_description="command_cancelled",
                    validation_latency_ms=val_ms,
                )
            except (ExecutionBlockedError, ExecutionDispatchError, ValueError) as exc:
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_failed")
                safe_err = self._sanitize(f"{type(exc).__name__}: {exc}")
                self.logger.warning("Execution failed for %s: %s", command.action.value, safe_err)
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.FAILED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="dispatch_failure",
                    error_description=safe_err,
                    validation_latency_ms=val_ms,
                    dispatch_latency_ms=(time.perf_counter_ns() - dispatch_start_ns) / 1_000_000.0,
                )

    async def execute_batch(
        self,
        batch: CommandBatch,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        monitor_geometry: MonitorGeometry | None = None,
        confirmed: bool = False,
        dry_run: bool = False,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
    ) -> BatchExecutionReport:
        """Execute all commands in a CommandBatch sequentially, stopping on failure/stop."""
        if batch.status == BatchStatus.STALE or (
            current_intent_version <= 0 or batch.intent_version != current_intent_version
        ):
            now = time.perf_counter()
            stale_results = tuple(
                ExecutionResult(
                    command_id=f"{batch.request_id[:8]}-{idx}",
                    action=cmd.action,
                    status=ExecutionStatus.STALE,
                    started_at=now,
                    completed_at=now,
                    execution_duration=0.0,
                    intent_version=cmd.intent_version,
                    error_category="stale_intent",
                    error_description="stale_intent_version",
                )
                for idx, cmd in enumerate(batch.commands)
            )
            if self.metrics and stale_results:
                self.metrics.increment("actions_rejected", len(stale_results))
            return BatchExecutionReport(
                request_id=batch.request_id,
                intent_version=batch.intent_version,
                results=stale_results,
                stopped_early=True,
                stop_reason="stale_batch_intent_version",
            )

        results: list[ExecutionResult] = []
        stopped_early = False
        stop_reason: str | None = None

        for idx, cmd in enumerate(batch.commands):
            effective_ver = (
                self.intent_manager.current_version
                if self.intent_manager is not None
                else current_intent_version
            )
            res = await self.execute_command(
                cmd,
                current_intent_version=effective_ver,
                screen_dimensions=screen_dimensions,
                monitor_geometry=monitor_geometry,
                confirmed=confirmed,
                dry_run=dry_run,
                command_id=f"{batch.request_id[:8]}-{idx}",
                topology=topology,
                previous_topology=previous_topology,
                allow_mixed_dpi=allow_mixed_dpi,
            )
            results.append(res)
            if res.status in (
                ExecutionStatus.FAILED,
                ExecutionStatus.REJECTED,
                ExecutionStatus.CANCELLED,
                ExecutionStatus.STALE,
            ):
                stopped_early = True
                stop_reason = res.error_description or res.status.value
                break

        return BatchExecutionReport(
            request_id=batch.request_id,
            intent_version=batch.intent_version,
            results=tuple(results),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
        )

    def close(self) -> None:
        """Stop hotkey monitor, release inputs, and shut down automation worker."""
        self.emergency_controller.stop_hotkey_monitor()
        self.mouse_executor.emergency_release()
        self.keyboard_executor.emergency_release()
        self._worker_executor.shutdown(wait=True, cancel_futures=False)
