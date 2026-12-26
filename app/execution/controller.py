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
from app.execution.results import (
    BatchExecutionReport,
    ExecutionLifecycleState,
    ExecutionResult,
    ExecutionStatus,
)
from app.execution.validator import ActionValidator
from app.intelligence.commands import BatchStatus, CommandBatch, ComputerCommand
from app.intelligence.intent import IntentManager
from app.monitoring.audit import AuditLogger
from app.monitoring.logger import redact_text
from app.monitoring.metrics import MetricsCollector
from app.perception.privacy import PrivacyGate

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
        privacy_gate: PrivacyGate | None = None,
        audit_logger: AuditLogger | None = None,
        confirmation_timeout_seconds: float | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self.logger = logger or logging.getLogger("skypilot.execution")
        self.intent_manager = intent_manager
        self._confirmation_handler = confirmation_handler
        self.privacy_gate = privacy_gate
        self.audit_logger = audit_logger
        self._confirmation_timeout_seconds = (
            confirmation_timeout_seconds
            if confirmation_timeout_seconds is not None
            else settings.confirmation_timeout_seconds
        )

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
        if self.emergency_controller._mouse_executor is None:
            self.emergency_controller._mouse_executor = self.mouse_executor
        if self.emergency_controller._keyboard_executor is None:
            self.emergency_controller._keyboard_executor = self.keyboard_executor
        self._execution_lock = asyncio.Lock()
        self._lifecycle_state: ExecutionLifecycleState = ExecutionLifecycleState.COMPLETED
        self._awaiting_confirmation = False
        self._worker_dispatch_in_flight = False
        self._worker_completed = True
        self._is_shutting_down = False
        self._executed_command_ids: set[str] = set()
        self._consumed_confirmation_tokens: set[str] = set()
        self._last_batch_report: BatchExecutionReport | None = None

    @property
    def lifecycle_state(self) -> ExecutionLifecycleState:
        """Current fine-grained state of the execution controller."""
        return self._lifecycle_state

    @property
    def awaiting_confirmation(self) -> bool:
        """Return True while blocked awaiting operator confirmation."""
        return self._awaiting_confirmation

    @property
    def worker_dispatch_in_flight(self) -> bool:
        """Return True only while synchronous desktop worker dispatch or wait is active."""
        return self._worker_dispatch_in_flight

    @property
    def worker_completed(self) -> bool:
        """Return True when no worker thread dispatch remains uncompleted."""
        return self._worker_completed

    @property
    def last_batch_report(self) -> BatchExecutionReport | None:
        """Return the latest batch report (including partial/cancelled/uncertain outcomes)."""
        return self._last_batch_report

    def mark_shutting_down(self) -> None:
        """Prevent new actions from starting once orchestrator shutdown begins."""
        self._is_shutting_down = True

    def _audit(self, event_type: str, **kwargs: Any) -> None:
        if self.audit_logger is not None:
            self.audit_logger.record(event_type, **kwargs)

    def _sanitize(self, message: str) -> str:
        return redact_text(message, secrets=self.settings.secret_values())

    async def _resolve_confirmation(
        self,
        command: ComputerCommand,
        *,
        command_id: str,
        confirmed: bool,
        confirmation_token: str,
    ) -> tuple[bool, str | None]:
        """Bind single-use confirmation strictly to (command_id, action, intent_version)."""
        if confirmed:
            return True, None
        needs_confirm = self.settings.require_action_confirmation or command.requires_confirmation
        if not needs_confirm:
            return True, None
        if self._confirmation_handler is None or self._is_shutting_down:
            return False, "confirmation_required"
        if confirmation_token in self._consumed_confirmation_tokens:
            return False, "confirmation_token_reused"

        expected_action = command.action
        expected_version = command.intent_version
        self._awaiting_confirmation = True
        self._lifecycle_state = ExecutionLifecycleState.AWAITING_CONFIRMATION
        self._audit(
            "confirmation_requested",
            intent_version=expected_version,
            command_id=command_id,
            action=expected_action.value,
            lifecycle_state=ExecutionLifecycleState.AWAITING_CONFIRMATION.value,
            details={"confirmation_token": confirmation_token},
        )
        try:
            decision = self._confirmation_handler(command)
            if asyncio.iscoroutine(decision):
                approved = bool(
                    await asyncio.wait_for(
                        decision,
                        timeout=self._confirmation_timeout_seconds,
                    )
                )
            else:
                approved = bool(decision)
        except TimeoutError:
            self._consumed_confirmation_tokens.add(confirmation_token)
            return False, "confirmation_timeout"
        finally:
            self._awaiting_confirmation = False

        self._consumed_confirmation_tokens.add(confirmation_token)
        if not approved:
            return False, "confirmation_required"

        # Verify confirmation was not invalidated by action mutation, shutdown, or new intent.
        if command.action != expected_action or command.intent_version != expected_version:
            return False, "confirmation_binding_mismatch"
        if self._is_shutting_down:
            return False, "shutdown_in_progress"
        return True, None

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
        confirmation_token = f"{cmd_id}:{command.action.value}:{command.intent_version}"

        async with self._execution_lock:
            current_task = asyncio.current_task()
            if current_task is not None:
                self.emergency_controller.register_task(current_task)

            started_at = time.perf_counter()
            val_start_ns = time.perf_counter_ns()
            self._lifecycle_state = ExecutionLifecycleState.PROPOSED
            self._audit(
                "execution_proposed",
                intent_version=command.intent_version,
                command_id=cmd_id,
                action=command.action.value,
                lifecycle_state=ExecutionLifecycleState.PROPOSED.value,
                details={
                    "dry_run": dry_run,
                    "has_coords": command.x is not None and command.y is not None,
                    "text_len": len(command.text) if command.text is not None else None,
                },
            )

            def _reject(
                reason: str,
                *,
                status: ExecutionStatus = ExecutionStatus.REJECTED,
                lifecycle: ExecutionLifecycleState = ExecutionLifecycleState.REJECTED,
                category: str = "validation",
                approved: bool | None = None,
                val_ms_val: float = 0.0,
            ) -> ExecutionResult:
                completed_at = time.perf_counter()
                self._lifecycle_state = lifecycle
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                safe_reason = self._sanitize(reason)
                self._audit(
                    "execution_rejected",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=lifecycle.value,
                    approved=approved,
                    reason=safe_reason,
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=self._worker_completed,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=status,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category=category,
                    error_description=safe_reason,
                    validation_latency_ms=val_ms_val,
                    lifecycle_state=lifecycle,
                    confirmed=approved,
                    worker_completed=self._worker_completed,
                    confirmation_token=confirmation_token,
                )

            if self._is_shutting_down:
                return _reject(
                    "shutdown_in_progress",
                    status=ExecutionStatus.CANCELLED,
                    lifecycle=ExecutionLifecycleState.CANCELLED,
                    category="shutdown",
                )

            if cmd_id in self._executed_command_ids:
                return _reject("duplicate_command_id", category="duplicate")

            if self.emergency_controller.is_stopped:
                return _reject(
                    "emergency_stop_active",
                    category="emergency_stop",
                )

            if self.intent_manager is not None and not await self.intent_manager.is_current(
                command.intent_version
            ):
                return _reject(
                    "stale_intent_version",
                    status=ExecutionStatus.STALE,
                    category="stale_intent",
                )

            if self.privacy_gate is not None:
                pre_privacy = self.privacy_gate.evaluate()
                if not pre_privacy.allowed:
                    return _reject(
                        f"privacy_gate:{pre_privacy.reason}",
                        category="privacy_gate",
                    )

            # Pre-validate technical/bounds rules before prompting user for confirmation.
            pre_validation = self.validator.validate(
                command=command,
                current_intent_version=current_intent_version,
                screen_dimensions=screen_dimensions,
                emergency_stopped=self.emergency_controller.is_stopped,
                confirmed=True,
                dry_run=dry_run,
                monitor_geometry=monitor_geometry,
                topology=topology,
                previous_topology=previous_topology,
                allow_mixed_dpi=allow_mixed_dpi,
            )
            if not pre_validation.is_valid:
                val_ms = (time.perf_counter_ns() - val_start_ns) / 1_000_000.0
                if self.metrics:
                    self.metrics.record_latency_ms("execution_validation", val_ms)
                reason = pre_validation.rejection_reason or "validation_rejected"
                status = (
                    ExecutionStatus.STALE
                    if reason == "stale_intent_version"
                    else ExecutionStatus.REJECTED
                )
                return _reject(reason, status=status, val_ms_val=val_ms)

            try:
                effective_confirmed, confirm_err = await self._resolve_confirmation(
                    command,
                    command_id=cmd_id,
                    confirmed=confirmed,
                    confirmation_token=confirmation_token,
                )
            except asyncio.CancelledError:
                self._awaiting_confirmation = False
                self._lifecycle_state = ExecutionLifecycleState.CANCELLED
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_cancelled")
                cancel_reason = (
                    f"emergency_stop:{self.emergency_controller.reason}"
                    if self.emergency_controller.is_stopped
                    else "cancelled_during_confirmation"
                )
                self._audit(
                    "execution_cancelled",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.CANCELLED.value,
                    approved=False,
                    reason=cancel_reason,
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=True,
                    uncertain=False,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.CANCELLED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="cancelled",
                    error_description=cancel_reason,
                    validation_latency_ms=(time.perf_counter_ns() - val_start_ns) / 1_000_000.0,
                    lifecycle_state=ExecutionLifecycleState.CANCELLED,
                    confirmed=False,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                )

            if not effective_confirmed:
                val_ms = (time.perf_counter_ns() - val_start_ns) / 1_000_000.0
                if self.metrics:
                    self.metrics.record_latency_ms("execution_validation", val_ms)
                reject_reason = confirm_err or "confirmation_required"
                if reject_reason == "shutdown_in_progress":
                    return _reject(
                        reject_reason,
                        status=ExecutionStatus.CANCELLED,
                        lifecycle=ExecutionLifecycleState.CANCELLED,
                        category="shutdown",
                        approved=False,
                        val_ms_val=val_ms,
                    )
                return _reject(
                    reject_reason,
                    approved=False,
                    val_ms_val=val_ms,
                )

            self._lifecycle_state = ExecutionLifecycleState.APPROVED
            self._audit(
                "confirmation_approved",
                intent_version=command.intent_version,
                command_id=cmd_id,
                action=command.action.value,
                lifecycle_state=ExecutionLifecycleState.APPROVED.value,
                approved=True,
                details={"confirmation_token": confirmation_token},
            )

            # Re-verify runtime state right before dispatch in case time passed during prompt.
            if self._is_shutting_down:
                return _reject(
                    "shutdown_in_progress",
                    status=ExecutionStatus.CANCELLED,
                    lifecycle=ExecutionLifecycleState.CANCELLED,
                    category="shutdown",
                    approved=True,
                )
            if self.emergency_controller.is_stopped:
                return _reject(
                    "emergency_stop_active",
                    category="emergency_stop",
                    approved=True,
                )
            latest_intent_ver = (
                self.intent_manager.current_version
                if self.intent_manager is not None
                else current_intent_version
            )
            if self.intent_manager is not None and not await self.intent_manager.is_current(
                command.intent_version
            ):
                return _reject(
                    "stale_intent_version",
                    status=ExecutionStatus.STALE,
                    category="stale_intent",
                    approved=True,
                )
            if self.privacy_gate is not None:
                post_privacy = self.privacy_gate.evaluate()
                if not post_privacy.allowed:
                    return _reject(
                        f"privacy_gate:{post_privacy.reason}",
                        category="privacy_gate",
                        approved=True,
                    )

            validation = self.validator.validate(
                command=command,
                current_intent_version=latest_intent_ver,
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
                reason = validation.rejection_reason or "validation_rejected"
                status = (
                    ExecutionStatus.STALE
                    if reason == "stale_intent_version"
                    else ExecutionStatus.REJECTED
                )
                return _reject(
                    reason,
                    status=status,
                    approved=effective_confirmed,
                    val_ms_val=val_ms,
                )

            mapped_x = (
                validation.mapped_coordinates.x if validation.mapped_coordinates else command.x
            )
            mapped_y = (
                validation.mapped_coordinates.y if validation.mapped_coordinates else command.y
            )

            if dry_run:
                completed_at = time.perf_counter()
                self._lifecycle_state = ExecutionLifecycleState.COMPLETED
                if self.metrics:
                    self.metrics.increment("actions_dry_run")
                self._audit(
                    "execution_dry_run",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED.value,
                    approved=effective_confirmed,
                    worker_completed=True,
                )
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
                    lifecycle_state=ExecutionLifecycleState.COMPLETED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                )

            dispatch_start_ns = time.perf_counter_ns()
            self._lifecycle_state = ExecutionLifecycleState.RUNNING
            is_wait_action = command.action == ActionType.WAIT
            self._worker_dispatch_in_flight = not is_wait_action
            self._worker_completed = is_wait_action
            self._executed_command_ids.add(cmd_id)
            self._audit(
                "execution_started",
                intent_version=command.intent_version,
                command_id=cmd_id,
                action=command.action.value,
                lifecycle_state=ExecutionLifecycleState.RUNNING.value,
                approved=effective_confirmed,
            )
            try:
                if command.action in MouseExecutor.SUPPORTED_ACTIONS:
                    mapped_x, mapped_y = await self.mouse_executor.execute(
                        command,
                        current_intent_version=latest_intent_ver,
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
                        current_intent_version=latest_intent_ver,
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

                self._worker_dispatch_in_flight = False
                self._worker_completed = True
                self._lifecycle_state = ExecutionLifecycleState.COMPLETED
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
                self._audit(
                    "execution_completed",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED.value,
                    approved=effective_confirmed,
                    worker_completed=True,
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
                    lifecycle_state=ExecutionLifecycleState.COMPLETED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                )
            except asyncio.CancelledError:
                was_worker_active = self._worker_dispatch_in_flight
                self._worker_dispatch_in_flight = False
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = time.perf_counter()
                if was_worker_active:
                    self._worker_completed = False
                    self._lifecycle_state = ExecutionLifecycleState.UNCERTAIN
                    if self.metrics:
                        self.metrics.increment("actions_uncertain")
                    cancel_desc = "worker_operation_may_still_be_in_flight"
                    self._audit(
                        "execution_uncertain",
                        intent_version=command.intent_version,
                        command_id=cmd_id,
                        action=command.action.value,
                        lifecycle_state=ExecutionLifecycleState.UNCERTAIN.value,
                        approved=effective_confirmed,
                        reason=cancel_desc,
                        emergency_stop=self.emergency_controller.is_stopped,
                        worker_completed=False,
                        uncertain=True,
                    )
                    return ExecutionResult(
                        command_id=cmd_id,
                        action=command.action,
                        status=ExecutionStatus.UNCERTAIN,
                        started_at=started_at,
                        completed_at=completed_at,
                        execution_duration=max(0.0, completed_at - started_at),
                        intent_version=command.intent_version,
                        error_category="cancelled_in_flight",
                        error_description=cancel_desc,
                        validation_latency_ms=val_ms,
                        lifecycle_state=ExecutionLifecycleState.UNCERTAIN,
                        confirmed=effective_confirmed,
                        worker_completed=False,
                        confirmation_token=confirmation_token,
                    )

                self._worker_completed = True
                self._lifecycle_state = ExecutionLifecycleState.CANCELLED
                if self.metrics:
                    self.metrics.increment("actions_cancelled")
                cancel_desc = (
                    f"emergency_stop:{self.emergency_controller.reason}"
                    if self.emergency_controller.is_stopped
                    else "command_cancelled"
                )
                self._audit(
                    "execution_cancelled",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.CANCELLED.value,
                    approved=effective_confirmed,
                    reason=cancel_desc,
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=True,
                    uncertain=False,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.CANCELLED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    error_category="cancelled",
                    error_description=cancel_desc,
                    validation_latency_ms=val_ms,
                    lifecycle_state=ExecutionLifecycleState.CANCELLED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                )
            except (ExecutionBlockedError, ExecutionDispatchError, ValueError) as exc:
                self._worker_dispatch_in_flight = False
                self._worker_completed = True
                self._lifecycle_state = ExecutionLifecycleState.FAILED
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = time.perf_counter()
                if self.metrics:
                    self.metrics.increment("actions_failed")
                safe_err = self._sanitize(f"{type(exc).__name__}: {exc}")
                self.logger.warning("Execution failed for %s: %s", command.action.value, safe_err)
                self._audit(
                    "execution_failed",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.FAILED.value,
                    approved=effective_confirmed,
                    reason=safe_err,
                    worker_completed=True,
                )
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
                    lifecycle_state=ExecutionLifecycleState.FAILED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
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
                    lifecycle_state=ExecutionLifecycleState.REJECTED,
                )
                for idx, cmd in enumerate(batch.commands)
            )
            if self.metrics and stale_results:
                self.metrics.increment("actions_rejected", len(stale_results))
            report = BatchExecutionReport(
                request_id=batch.request_id,
                intent_version=batch.intent_version,
                results=stale_results,
                stopped_early=True,
                stop_reason="stale_batch_intent_version",
            )
            self._last_batch_report = report
            return report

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
                ExecutionStatus.UNCERTAIN,
            ):
                stopped_early = True
                stop_reason = res.error_description or res.status.value
                break

        report = BatchExecutionReport(
            request_id=batch.request_id,
            intent_version=batch.intent_version,
            results=tuple(results),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
        )
        self._last_batch_report = report
        return report

    def close(self) -> None:
        """Stop hotkey monitor, release inputs, and shut down automation worker."""
        self._is_shutting_down = True
        self.emergency_controller.stop_hotkey_monitor()
        self.mouse_executor.emergency_release()
        self.keyboard_executor.emergency_release()
        self._worker_executor.shutdown(wait=True, cancel_futures=False)
        self._worker_dispatch_in_flight = False
        self._worker_completed = True
