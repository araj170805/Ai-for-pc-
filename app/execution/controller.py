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
from app.execution.launcher import AppLauncher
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
from app.perception.privacy import (
    ForegroundWindowInfo,
    PrivacyGate,
    inspect_win32_foreground_window,
    inspect_win32_window_at_point,
    target_process_matches,
)

ConfirmationCallback = Callable[[ComputerCommand], Awaitable[bool] | bool]


def _window_audit_identity(
    info: ForegroundWindowInfo | None,
    *,
    privacy_gate: PrivacyGate | None,
    secrets: tuple[str, ...],
) -> dict[str, Any] | None:
    """Build a privacy-safe window identity payload for audit logging."""
    if info is None:
        return None
    title_safe = ""
    if info.title:
        if privacy_gate is None or privacy_gate.evaluate(info).allowed:
            title_safe = redact_text(info.title, secrets=secrets)[:80]
        else:
            title_safe = "[REDACTED_WINDOW]"
    return {
        "is_available": info.is_available,
        "is_secure_desktop": info.is_secure_desktop,
        "hwnd": info.hwnd,
        "pid": info.pid,
        "process_name": info.process_name,
        "title_redacted": title_safe,
        "error_reason": info.error_reason,
    }


def _verify_focus_preserved(
    baseline: ForegroundWindowInfo,
    current: ForegroundWindowInfo,
) -> tuple[bool, str | None]:
    """Verify foreground window identity still matches the post-click baseline."""
    if not baseline.is_available or baseline.is_secure_desktop:
        return False, "focus_verification_unavailable"
    if not current.is_available or current.is_secure_desktop:
        return False, "focus_verification_unavailable"
    if baseline.hwnd > 0 and current.hwnd > 0 and baseline.hwnd != current.hwnd:
        return False, "focus_changed_before_type"
    if baseline.pid > 0 and current.pid > 0 and baseline.pid != current.pid:
        return False, "focus_changed_before_type"
    if (
        baseline.process_name
        and current.process_name
        and baseline.process_name.strip().lower() != current.process_name.strip().lower()
    ):
        return False, "focus_changed_before_type"
    if (
        baseline.hwnd == 0
        and baseline.pid == 0
        and not baseline.process_name
        and baseline.title != current.title
    ):
        return False, "focus_changed_before_type"
    return True, None


class ExecutionController:
    """Executes validated CommandBatches sequentially without blocking asyncio."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        validator: ActionValidator | None = None,
        mouse_executor: MouseExecutor | None = None,
        keyboard_executor: KeyboardExecutor | None = None,
        app_launcher: AppLauncher | None = None,
        emergency_controller: EmergencyStopController | None = None,
        intent_manager: IntentManager | None = None,
        metrics: MetricsCollector | None = None,
        logger: logging.Logger | None = None,
        confirmation_handler: ConfirmationCallback | None = None,
        backend_factory: Callable[[], Any] | None = None,
        privacy_gate: PrivacyGate | None = None,
        audit_logger: AuditLogger | None = None,
        confirmation_timeout_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
        focus_inspector: Callable[[], ForegroundWindowInfo] | None = None,
        window_at_point_inspector: Callable[[int, int], ForegroundWindowInfo] | None = None,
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
        self._clock: Callable[[], float] = clock or time.perf_counter
        self._focus_inspector = focus_inspector
        self._window_at_point_inspector = window_at_point_inspector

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
        self.app_launcher = app_launcher or AppLauncher(
            settings=settings,
            validator=self.validator,
            executor=self._worker_executor,
            focus_inspector=focus_inspector,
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
        self._dispatched_approved_tokens: set[str] = set()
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

    def _inspect_foreground_window(self) -> ForegroundWindowInfo | None:
        if self._focus_inspector is not None:
            return self._focus_inspector()
        if self.privacy_gate is not None:
            return self.privacy_gate._window_inspector()
        return None

    def _inspect_window_at_point(self, x: int, y: int) -> ForegroundWindowInfo | None:
        if self._window_at_point_inspector is not None:
            return self._window_at_point_inspector(x, y)
        if self._focus_inspector is not None:
            return None
        if (
            self.privacy_gate is not None
            and self.privacy_gate._window_inspector is inspect_win32_foreground_window
        ):
            return inspect_win32_window_at_point(x, y)
        return None

    async def _resolve_confirmation(
        self,
        command: ComputerCommand,
        *,
        command_id: str,
        confirmed: bool,
        confirmation_token: str,
    ) -> tuple[bool, str | None, float]:
        """Bind single-use confirmation and measure user wait time."""
        if confirmed:
            return True, None, 0.0
        needs_confirm = self.settings.require_action_confirmation or command.requires_confirmation
        if not needs_confirm:
            return True, None, 0.0
        if self._confirmation_handler is None or self._is_shutting_down:
            return False, "confirmation_required", 0.0
        if confirmation_token in self._consumed_confirmation_tokens:
            return False, "confirmation_token_reused", 0.0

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
        confirm_started_at = self._clock()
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
            return False, "confirmation_timeout", max(0.0, self._clock() - confirm_started_at)
        finally:
            self._awaiting_confirmation = False
        confirm_wait_seconds = max(0.0, self._clock() - confirm_started_at)

        self._consumed_confirmation_tokens.add(confirmation_token)
        if not approved:
            return False, "confirmation_required", confirm_wait_seconds

        # Verify confirmation was not invalidated by action mutation, shutdown, or new intent.
        if command.action != expected_action or command.intent_version != expected_version:
            return False, "confirmation_binding_mismatch", confirm_wait_seconds
        if self._is_shutting_down:
            return False, "shutdown_in_progress", confirm_wait_seconds
        return True, None, confirm_wait_seconds

    async def execute_command(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        image_dimensions: tuple[int, int] | None = None,
        original_screen_dimensions: tuple[int, int] | None = None,
        expected_target_process: str | None = None,
        monitor_geometry: MonitorGeometry | None = None,
        confirmed: bool = False,
        dry_run: bool = False,
        command_id: str | None = None,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
        prior_confirmation_wait_seconds: float = 0.0,
        prior_wait_action_seconds: float = 0.0,
        command_index: int = 0,
        pre_approved_token: str | None = None,
        pre_approved_wait_seconds: float = 0.0,
        expected_focus: ForegroundWindowInfo | None = None,
    ) -> ExecutionResult:
        """Validate, authorize, and dispatch one command sequentially."""
        cmd_id = command_id or uuid.uuid4().hex[:12]
        confirmation_token = f"{cmd_id}:{command.action.value}:{command.intent_version}"
        prior_wait = max(0.0, prior_confirmation_wait_seconds)
        confirm_wait_seconds = (
            max(0.0, pre_approved_wait_seconds) if pre_approved_token is not None else 0.0
        )

        async with self._execution_lock:
            current_task = asyncio.current_task()
            if current_task is not None:
                self.emergency_controller.register_task(current_task)

            started_at = self._clock()
            val_start_ns = time.perf_counter_ns()
            self._lifecycle_state = (
                ExecutionLifecycleState.APPROVED
                if pre_approved_token is not None
                else ExecutionLifecycleState.PROPOSED
            )
            if pre_approved_token is None:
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
                extra_details: dict[str, Any] | None = None,
            ) -> ExecutionResult:
                completed_at = self._clock()
                self._lifecycle_state = lifecycle
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                safe_reason = self._sanitize(reason)
                reject_details: dict[str, Any] = {
                    "failure_reason": safe_reason,
                }
                if expected_target_process:
                    reject_details["expected_target_process"] = expected_target_process
                if original_screen_dimensions is not None:
                    reject_details["original_screen_dimensions"] = list(original_screen_dimensions)
                if image_dimensions is not None:
                    reject_details["source_image_dimensions"] = list(image_dimensions)
                if command.x is not None and command.y is not None:
                    reject_details["gemini_x"] = command.x
                    reject_details["gemini_y"] = command.y
                if extra_details:
                    reject_details.update(extra_details)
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
                    details=reject_details,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=status,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    command_index=command_index,
                    error_category=category,
                    error_description=safe_reason,
                    image_x=command.x,
                    image_y=command.y,
                    app_id=command.app_id,
                    validation_latency_ms=val_ms_val,
                    lifecycle_state=lifecycle,
                    confirmed=approved,
                    worker_completed=self._worker_completed,
                    confirmation_token=confirmation_token,
                    confirmation_wait_seconds=confirm_wait_seconds,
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

            if pre_approved_token is None:
                # Pre-validate technical/bounds rules before prompting user for confirmation.
                pre_validation = self.validator.validate(
                    command=command,
                    current_intent_version=current_intent_version,
                    screen_dimensions=screen_dimensions,
                    image_dimensions=image_dimensions,
                    emergency_stopped=self.emergency_controller.is_stopped,
                    now=self._clock() - prior_wait,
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

            if pre_approved_token is not None:
                if (
                    pre_approved_token != confirmation_token
                    or pre_approved_token not in self._consumed_confirmation_tokens
                    or pre_approved_token in self._dispatched_approved_tokens
                ):
                    return _reject(
                        "confirmation_token_reused",
                        category="confirmation",
                        approved=False,
                    )
                self._dispatched_approved_tokens.add(pre_approved_token)
                effective_confirmed = True
            else:
                try:
                    (
                        effective_confirmed,
                        confirm_err,
                        confirm_wait_seconds,
                    ) = await self._resolve_confirmation(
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
                    completed_at = self._clock()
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
                        confirmation_wait_seconds=confirm_wait_seconds,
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
                    details={
                        "confirmation_token": confirmation_token,
                        "confirmation_wait_ms": round(confirm_wait_seconds * 1000.0, 2),
                    },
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

            focus_validation_result: str | None = None
            pre_type_identity: dict[str, Any] | None = None
            actual_target_process: str | None = None
            pre_click_identity: dict[str, Any] | None = None
            click_point_identity: dict[str, Any] | None = None

            if command.action == ActionType.TYPE and not dry_run:
                current_focus = self._inspect_foreground_window()
                pre_type_identity = _window_audit_identity(
                    current_focus,
                    privacy_gate=self.privacy_gate,
                    secrets=self.settings.secret_values(),
                )
                actual_target_process = current_focus.process_name if current_focus else None

                if expected_focus is not None:
                    if current_focus is None:
                        return _reject(
                            "focus_verification_unavailable",
                            category="focus_guard",
                            approved=True,
                            extra_details={"focus_validation_result": "unavailable"},
                        )
                    if expected_target_process and (
                        not current_focus.is_available
                        or not target_process_matches(
                            expected_target_process, current_focus.process_name
                        )
                    ):
                        return _reject(
                            "focus_target_not_acquired",
                            category="focus_guard",
                            approved=True,
                            extra_details={
                                "pre_type_foreground": pre_type_identity,
                                "actual_target_process": actual_target_process,
                                "focus_validation_result": "target_not_acquired",
                            },
                        )
                    focus_ok, focus_err = _verify_focus_preserved(expected_focus, current_focus)
                    if not focus_ok:
                        return _reject(
                            focus_err or "focus_changed_before_type",
                            category="focus_guard",
                            approved=True,
                            extra_details={
                                "pre_type_foreground": pre_type_identity,
                                "actual_target_process": actual_target_process,
                                "focus_validation_result": focus_err or "focus_changed",
                            },
                        )
                    focus_validation_result = "preserved_and_matched"
                elif expected_target_process and current_focus is not None:
                    if not current_focus.is_available or current_focus.is_secure_desktop:
                        return _reject(
                            "focus_verification_unavailable",
                            category="focus_guard",
                            approved=True,
                            extra_details={
                                "pre_type_foreground": pre_type_identity,
                                "focus_validation_result": "unavailable",
                            },
                        )
                    if not target_process_matches(
                        expected_target_process, current_focus.process_name
                    ):
                        return _reject(
                            "target_window_mismatch",
                            category="focus_guard",
                            approved=True,
                            extra_details={
                                "pre_type_foreground": pre_type_identity,
                                "actual_target_process": actual_target_process,
                                "focus_validation_result": "target_window_mismatch",
                            },
                        )
                    focus_validation_result = "target_matched"

            total_excluded_wait = (
                prior_wait + confirm_wait_seconds + max(0.0, prior_wait_action_seconds)
            )
            # Exclude confirmation wait and completed batch WAIT steps; genuine stalls still expire.
            validation = self.validator.validate(
                command=command,
                current_intent_version=latest_intent_ver,
                screen_dimensions=screen_dimensions,
                image_dimensions=image_dimensions,
                emergency_stopped=self.emergency_controller.is_stopped,
                now=self._clock() - total_excluded_wait,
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

            if (
                command.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK)
                and mapped_x is not None
                and mapped_y is not None
                and not dry_run
            ):
                pre_click_fg = self._inspect_foreground_window()
                point_win = self._inspect_window_at_point(mapped_x, mapped_y)
                pre_click_identity = _window_audit_identity(
                    pre_click_fg,
                    privacy_gate=self.privacy_gate,
                    secrets=self.settings.secret_values(),
                )
                click_point_identity = _window_audit_identity(
                    point_win,
                    privacy_gate=self.privacy_gate,
                    secrets=self.settings.secret_values(),
                )
                click_inspect_details: dict[str, Any] = {
                    "source_image_dimensions": (
                        list(image_dimensions) if image_dimensions is not None else None
                    ),
                    "original_screen_dimensions": (
                        list(original_screen_dimensions)
                        if original_screen_dimensions is not None
                        else (list(screen_dimensions) if screen_dimensions is not None else None)
                    ),
                    "gemini_x": command.x,
                    "gemini_y": command.y,
                    "mapped_x": mapped_x,
                    "mapped_y": mapped_y,
                    "expected_target_process": expected_target_process,
                    "pre_click_foreground": pre_click_identity,
                    "window_at_point": click_point_identity,
                }
                self._audit(
                    "click_target_inspected",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    details=click_inspect_details,
                )
                if point_win is not None:
                    if point_win.is_secure_desktop:
                        return _reject(
                            "privacy_gate:secure_desktop_active",
                            category="privacy_gate",
                            approved=effective_confirmed,
                            extra_details={
                                "pre_click_foreground": pre_click_identity,
                                "window_at_point": click_point_identity,
                                "mapped_x": mapped_x,
                                "mapped_y": mapped_y,
                                "focus_validation_result": "secure_desktop",
                            },
                        )
                    if expected_target_process and (
                        point_win.is_available
                        and not target_process_matches(
                            expected_target_process, point_win.process_name
                        )
                    ):
                        return _reject(
                            "target_window_mismatch",
                            category="target_guard",
                            approved=effective_confirmed,
                            extra_details={
                                "pre_click_foreground": pre_click_identity,
                                "window_at_point": click_point_identity,
                                "actual_target_process": point_win.process_name,
                                "mapped_x": mapped_x,
                                "mapped_y": mapped_y,
                                "focus_validation_result": "target_window_mismatch",
                            },
                        )
                    actual_target_process = point_win.process_name or actual_target_process

            if dry_run:
                completed_at = self._clock()
                self._lifecycle_state = ExecutionLifecycleState.COMPLETED
                conf_ms = round(confirm_wait_seconds * 1000.0, 3)
                total_ms = round(max(0.0, completed_at - started_at) * 1000.0 + conf_ms, 3)
                if self.metrics:
                    self.metrics.increment("actions_dry_run")
                    self.metrics.record_latency_ms("action_confirmation_wait", conf_ms)
                dry_details: dict[str, Any] = {
                    "confirmation_wait_ms": conf_ms,
                    "action_dispatch_ms": 0.0,
                    "action_total_ms": total_ms,
                }
                if original_screen_dimensions is not None:
                    dry_details["original_screen_dimensions"] = list(original_screen_dimensions)
                if image_dimensions is not None:
                    dry_details["source_image_dimensions"] = list(image_dimensions)
                if expected_target_process:
                    dry_details["expected_target_process"] = expected_target_process
                if command.app_id:
                    dry_details["app_id"] = command.app_id
                if command.x is not None and command.y is not None:
                    dry_details["gemini_x"] = command.x
                    dry_details["gemini_y"] = command.y
                if mapped_x is not None and mapped_y is not None:
                    dry_details["mapped_x"] = mapped_x
                    dry_details["mapped_y"] = mapped_y
                self._audit(
                    "execution_dry_run",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED.value,
                    approved=effective_confirmed,
                    worker_completed=True,
                    details=dry_details,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.DRY_RUN,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    command_index=command_index,
                    mapped_x=mapped_x,
                    mapped_y=mapped_y,
                    image_x=command.x,
                    image_y=command.y,
                    app_id=command.app_id,
                    launch_lifecycle_state=(
                        "launch_requested" if command.action == ActionType.LAUNCH_APP else None
                    ),
                    validation_latency_ms=val_ms,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                    confirmation_wait_seconds=confirm_wait_seconds,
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
            launch_pid: int | None = None
            launch_lifecycle_state: str | None = None
            launch_process_verified: bool | None = None
            launch_foreground_verified: bool | None = None
            launch_executable_name: str | None = None
            try:
                if command.action in MouseExecutor.SUPPORTED_ACTIONS:
                    mapped_x, mapped_y = await self.mouse_executor.execute(
                        command,
                        current_intent_version=latest_intent_ver,
                        screen_dimensions=screen_dimensions,
                        image_dimensions=image_dimensions,
                        emergency_stopped=self.emergency_controller.is_stopped,
                        confirmed=effective_confirmed,
                        dry_run=False,
                        monitor_geometry=monitor_geometry,
                        topology=topology,
                        previous_topology=previous_topology,
                        allow_mixed_dpi=allow_mixed_dpi,
                        validation_now=self._clock() - total_excluded_wait,
                    )
                elif command.action in KeyboardExecutor.SUPPORTED_ACTIONS:
                    await self.keyboard_executor.execute(
                        command,
                        current_intent_version=latest_intent_ver,
                        screen_dimensions=screen_dimensions,
                        emergency_stopped=self.emergency_controller.is_stopped,
                        confirmed=effective_confirmed,
                        dry_run=False,
                        validation_now=self._clock() - total_excluded_wait,
                    )
                elif command.action == ActionType.LAUNCH_APP:
                    launch_res = await self.app_launcher.execute(
                        command,
                        current_intent_version=latest_intent_ver,
                        screen_dimensions=screen_dimensions,
                        emergency_stopped=self.emergency_controller.is_stopped,
                        confirmed=effective_confirmed,
                        dry_run=False,
                        validation_now=self._clock() - total_excluded_wait,
                    )
                    launch_pid = launch_res.pid
                    launch_lifecycle_state = launch_res.lifecycle_state.value
                    launch_process_verified = launch_res.process_verified
                    launch_foreground_verified = launch_res.foreground_verified
                    launch_executable_name = launch_res.executable_name
                    if launch_res.actual_process_name:
                        actual_target_process = launch_res.actual_process_name
                    self._audit(
                        "app_launched",
                        intent_version=command.intent_version,
                        command_id=cmd_id,
                        action=command.action.value,
                        lifecycle_state=ExecutionLifecycleState.COMPLETED.value,
                        approved=effective_confirmed,
                        details={
                            "app_id": launch_res.app_id,
                            "executable_name": launch_res.executable_name,
                            "pid": launch_res.pid,
                            "launch_lifecycle_state": launch_lifecycle_state,
                            "process_verified": launch_process_verified,
                            "foreground_verified": launch_foreground_verified,
                            "actual_process_name": launch_res.actual_process_name,
                            "reason": launch_res.reason,
                        },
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
                completed_at = self._clock()
                conf_ms = confirm_wait_seconds * 1000.0
                exec_ms = max(0.0, completed_at - started_at) * 1000.0
                total_ms = (
                    exec_ms + conf_ms
                    if pre_approved_token is not None and conf_ms > 0.0
                    else exec_ms
                )
                if self.metrics:
                    self.metrics.record_latency_ms("action_confirmation_wait", conf_ms)
                    self.metrics.record_latency_ms("execution_dispatch", dispatch_ms)
                    self.metrics.record_latency_ms("action_total", total_ms)
                    self.metrics.record_latency_ms("execution_end_to_end", total_ms)
                    self.metrics.increment("actions_executed")

                self.logger.info(
                    "Executed desktop action %s (intent_v=%d, dispatch=%.2fms, total=%.2fms)",
                    command.action.value,
                    command.intent_version,
                    dispatch_ms,
                    total_ms,
                )
                completed_details: dict[str, Any] = {
                    "confirmation_wait_ms": round(conf_ms, 3),
                    "action_dispatch_ms": round(dispatch_ms, 3),
                    "action_total_ms": round(total_ms, 3),
                }
                if original_screen_dimensions is not None:
                    completed_details["original_screen_dimensions"] = list(
                        original_screen_dimensions
                    )
                if image_dimensions is not None:
                    completed_details["source_image_dimensions"] = list(image_dimensions)
                if expected_target_process:
                    completed_details["expected_target_process"] = expected_target_process
                if actual_target_process:
                    completed_details["actual_target_process"] = actual_target_process
                if focus_validation_result:
                    completed_details["focus_validation_result"] = focus_validation_result
                if pre_click_identity is not None:
                    completed_details["pre_click_foreground"] = pre_click_identity
                if click_point_identity is not None:
                    completed_details["window_at_point"] = click_point_identity
                if pre_type_identity is not None:
                    completed_details["pre_type_foreground"] = pre_type_identity
                if command.action in KeyboardExecutor.SUPPORTED_ACTIONS:
                    completed_details["keyboard_dispatch_result"] = "dispatched"
                if command.action == ActionType.LAUNCH_APP:
                    completed_details["app_id"] = command.app_id
                    completed_details["executable_name"] = launch_executable_name
                    completed_details["launch_pid"] = launch_pid
                    completed_details["launch_lifecycle_state"] = launch_lifecycle_state
                    completed_details["launch_process_verified"] = launch_process_verified
                    completed_details["launch_foreground_verified"] = launch_foreground_verified
                if command.x is not None and command.y is not None:
                    completed_details["gemini_x"] = command.x
                    completed_details["gemini_y"] = command.y
                if mapped_x is not None and mapped_y is not None:
                    completed_details["mapped_x"] = mapped_x
                    completed_details["mapped_y"] = mapped_y
                self._audit(
                    "execution_completed",
                    intent_version=command.intent_version,
                    command_id=cmd_id,
                    action=command.action.value,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED.value,
                    approved=effective_confirmed,
                    worker_completed=True,
                    details=completed_details,
                )
                return ExecutionResult(
                    command_id=cmd_id,
                    action=command.action,
                    status=ExecutionStatus.EXECUTED,
                    started_at=started_at,
                    completed_at=completed_at,
                    execution_duration=max(0.0, completed_at - started_at),
                    intent_version=command.intent_version,
                    command_index=command_index,
                    mapped_x=mapped_x,
                    mapped_y=mapped_y,
                    image_x=command.x,
                    image_y=command.y,
                    app_id=command.app_id,
                    launch_pid=launch_pid,
                    launch_lifecycle_state=launch_lifecycle_state,
                    launch_process_verified=launch_process_verified,
                    launch_foreground_verified=launch_foreground_verified,
                    validation_latency_ms=val_ms,
                    dispatch_latency_ms=dispatch_ms,
                    lifecycle_state=ExecutionLifecycleState.COMPLETED,
                    confirmed=effective_confirmed,
                    worker_completed=True,
                    confirmation_token=confirmation_token,
                    confirmation_wait_seconds=confirm_wait_seconds,
                )
            except asyncio.CancelledError:
                was_worker_active = self._worker_dispatch_in_flight
                self._worker_dispatch_in_flight = False
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = self._clock()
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
                    confirmation_wait_seconds=confirm_wait_seconds,
                )
            except (ExecutionBlockedError, ExecutionDispatchError, ValueError) as exc:
                self._worker_dispatch_in_flight = False
                self._worker_completed = True
                self._lifecycle_state = ExecutionLifecycleState.FAILED
                self.mouse_executor.emergency_release()
                self.keyboard_executor.emergency_release()
                completed_at = self._clock()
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
                    confirmation_wait_seconds=confirm_wait_seconds,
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
        batch_timeout_seconds: float | None = None,
    ) -> BatchExecutionReport:
        """Execute all commands in a CommandBatch sequentially, stopping on failure/stop."""
        if batch.status == BatchStatus.STALE or (
            current_intent_version <= 0 or batch.intent_version != current_intent_version
        ):
            now = self._clock()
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

        if not batch.commands:
            report = BatchExecutionReport(
                request_id=batch.request_id,
                intent_version=batch.intent_version,
                results=(),
                stopped_early=False,
                stop_reason=None,
            )
            self._last_batch_report = report
            return report

        def _batch_abort_report(
            *,
            idx: int,
            cmd: ComputerCommand,
            cmd_id: str,
            token: str,
            started_at: float,
            reason: str,
            status: ExecutionStatus = ExecutionStatus.REJECTED,
            lifecycle: ExecutionLifecycleState = ExecutionLifecycleState.REJECTED,
            category: str = "validation",
            approved: bool | None = None,
            wait_s: float = 0.0,
            val_ms: float = 0.0,
            prior_waits_total: float = 0.0,
        ) -> BatchExecutionReport:
            completed_at = self._clock()
            self._lifecycle_state = lifecycle
            safe_reason = self._sanitize(reason)
            if status == ExecutionStatus.CANCELLED:
                if self.metrics:
                    self.metrics.increment("actions_cancelled")
                self._audit(
                    "execution_cancelled",
                    intent_version=cmd.intent_version,
                    command_id=cmd_id,
                    action=cmd.action.value,
                    lifecycle_state=lifecycle.value,
                    approved=approved,
                    reason=safe_reason,
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=True,
                    uncertain=False,
                )
            else:
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                self._audit(
                    "execution_rejected",
                    intent_version=cmd.intent_version,
                    command_id=cmd_id,
                    action=cmd.action.value,
                    lifecycle_state=lifecycle.value,
                    approved=approved,
                    reason=safe_reason,
                    emergency_stop=self.emergency_controller.is_stopped,
                    worker_completed=True,
                )
            res = ExecutionResult(
                command_id=cmd_id,
                action=cmd.action,
                status=status,
                started_at=started_at,
                completed_at=completed_at,
                execution_duration=max(0.0, completed_at - started_at),
                intent_version=cmd.intent_version,
                command_index=idx,
                error_category=category,
                error_description=safe_reason,
                app_id=cmd.app_id,
                validation_latency_ms=val_ms,
                lifecycle_state=lifecycle,
                confirmed=approved,
                worker_completed=True,
                confirmation_token=token,
                confirmation_wait_seconds=wait_s,
            )
            rep = BatchExecutionReport(
                request_id=batch.request_id,
                intent_version=batch.intent_version,
                results=(res,),
                stopped_early=True,
                stop_reason=safe_reason,
                confirmation_wait_ms=(prior_waits_total + wait_s) * 1000.0,
                action_dispatch_ms=0.0,
                action_total_ms=(prior_waits_total + wait_s) * 1000.0,
            )
            self._last_batch_report = rep
            return rep

        # Phase 1: Validate every command in the batch BEFORE prompting or running any action.
        batch_started_at = self._clock()
        effective_ver = (
            self.intent_manager.current_version
            if self.intent_manager is not None
            else current_intent_version
        )
        cmd_ids = [f"{batch.request_id[:8]}-{idx}" for idx in range(len(batch.commands))]
        tokens = [
            f"{cmd_ids[idx]}:{cmd.action.value}:{cmd.intent_version}"
            for idx, cmd in enumerate(batch.commands)
        ]

        if self._is_shutting_down:
            return _batch_abort_report(
                idx=0,
                cmd=batch.commands[0],
                cmd_id=cmd_ids[0],
                token=tokens[0],
                started_at=batch_started_at,
                reason="shutdown_in_progress",
                status=ExecutionStatus.CANCELLED,
                lifecycle=ExecutionLifecycleState.CANCELLED,
                category="shutdown",
            )
        if self.emergency_controller.is_stopped:
            return _batch_abort_report(
                idx=0,
                cmd=batch.commands[0],
                cmd_id=cmd_ids[0],
                token=tokens[0],
                started_at=batch_started_at,
                reason="emergency_stop_active",
                category="emergency_stop",
            )
        if self.intent_manager is not None and not await self.intent_manager.is_current(
            batch.intent_version
        ):
            return _batch_abort_report(
                idx=0,
                cmd=batch.commands[0],
                cmd_id=cmd_ids[0],
                token=tokens[0],
                started_at=batch_started_at,
                reason="stale_intent_version",
                status=ExecutionStatus.STALE,
                category="stale_intent",
            )
        if self.privacy_gate is not None:
            batch_privacy = self.privacy_gate.evaluate()
            if not batch_privacy.allowed:
                return _batch_abort_report(
                    idx=0,
                    cmd=batch.commands[0],
                    cmd_id=cmd_ids[0],
                    token=tokens[0],
                    started_at=batch_started_at,
                    reason=f"privacy_gate:{batch_privacy.reason}",
                    category="privacy_gate",
                )

        pre_mapped_coords: list[tuple[int | None, int | None]] = []
        for idx, cmd in enumerate(batch.commands):
            cmd_id = cmd_ids[idx]
            token = tokens[idx]
            val_start_ns = time.perf_counter_ns()
            if cmd_id in self._executed_command_ids:
                return _batch_abort_report(
                    idx=idx,
                    cmd=cmd,
                    cmd_id=cmd_id,
                    token=token,
                    started_at=batch_started_at,
                    reason="duplicate_command_id",
                    category="duplicate",
                )
            pre_val = self.validator.validate(
                command=cmd,
                current_intent_version=effective_ver,
                screen_dimensions=screen_dimensions,
                image_dimensions=batch.source_image_dimensions,
                emergency_stopped=self.emergency_controller.is_stopped,
                now=self._clock(),
                confirmed=True,
                dry_run=dry_run,
                monitor_geometry=monitor_geometry,
                topology=topology,
                previous_topology=previous_topology,
                allow_mixed_dpi=allow_mixed_dpi,
            )
            val_ms = (time.perf_counter_ns() - val_start_ns) / 1_000_000.0
            if not pre_val.is_valid:
                reason = pre_val.rejection_reason or "validation_rejected"
                status = (
                    ExecutionStatus.STALE
                    if reason == "stale_intent_version"
                    else ExecutionStatus.REJECTED
                )
                self._audit(
                    "execution_proposed",
                    intent_version=cmd.intent_version,
                    command_id=cmd_id,
                    action=cmd.action.value,
                    lifecycle_state=ExecutionLifecycleState.PROPOSED.value,
                    details={
                        "dry_run": dry_run,
                        "has_coords": cmd.x is not None and cmd.y is not None,
                        "text_len": len(cmd.text) if cmd.text is not None else None,
                    },
                )
                return _batch_abort_report(
                    idx=idx,
                    cmd=cmd,
                    cmd_id=cmd_id,
                    token=token,
                    started_at=batch_started_at,
                    reason=reason,
                    status=status,
                    val_ms=val_ms,
                )
            mx = pre_val.mapped_coordinates.x if pre_val.mapped_coordinates else cmd.x
            my = pre_val.mapped_coordinates.y if pre_val.mapped_coordinates else cmd.y
            pre_mapped_coords.append((mx, my))

        # Phase 2: Collect all required per-action approvals upfront before executing any action.
        cumulative_confirm_wait_seconds = 0.0
        per_cmd_waits: list[float] = [0.0] * len(batch.commands)
        pre_approved_tokens: list[str | None] = [None] * len(batch.commands)

        needs_any_confirm = not confirmed and any(
            self.settings.require_action_confirmation or cmd.requires_confirmation
            for cmd in batch.commands
        )
        if needs_any_confirm:
            current_task = asyncio.current_task()
            if current_task is not None:
                self.emergency_controller.register_task(current_task)

            for idx, cmd in enumerate(batch.commands):
                cmd_id = cmd_ids[idx]
                token = tokens[idx]
                mx, my = pre_mapped_coords[idx]
                proposed_details: dict[str, Any] = {
                    "dry_run": dry_run,
                    "has_coords": cmd.x is not None and cmd.y is not None,
                    "text_len": len(cmd.text) if cmd.text is not None else None,
                    "batch_step": idx + 1,
                    "batch_total": len(batch.commands),
                }
                if mx is not None and my is not None:
                    proposed_details["mapped_x"] = mx
                    proposed_details["mapped_y"] = my
                self._audit(
                    "execution_proposed",
                    intent_version=cmd.intent_version,
                    command_id=cmd_id,
                    action=cmd.action.value,
                    lifecycle_state=ExecutionLifecycleState.PROPOSED.value,
                    details=proposed_details,
                )

                try:
                    approved, confirm_err, wait_s = await self._resolve_confirmation(
                        cmd,
                        command_id=cmd_id,
                        confirmed=confirmed,
                        confirmation_token=token,
                    )
                except asyncio.CancelledError:
                    self._awaiting_confirmation = False
                    self.mouse_executor.emergency_release()
                    self.keyboard_executor.emergency_release()
                    cancel_reason = (
                        f"emergency_stop:{self.emergency_controller.reason}"
                        if self.emergency_controller.is_stopped
                        else "cancelled_during_confirmation"
                    )
                    return _batch_abort_report(
                        idx=idx,
                        cmd=cmd,
                        cmd_id=cmd_id,
                        token=token,
                        started_at=batch_started_at,
                        reason=cancel_reason,
                        status=ExecutionStatus.CANCELLED,
                        lifecycle=ExecutionLifecycleState.CANCELLED,
                        category="cancelled",
                        approved=False,
                        prior_waits_total=cumulative_confirm_wait_seconds,
                    )

                if not approved:
                    reject_reason = confirm_err or "confirmation_required"
                    is_shutdown = reject_reason == "shutdown_in_progress"
                    return _batch_abort_report(
                        idx=idx,
                        cmd=cmd,
                        cmd_id=cmd_id,
                        token=token,
                        started_at=batch_started_at,
                        reason=reject_reason,
                        status=(
                            ExecutionStatus.CANCELLED if is_shutdown else ExecutionStatus.REJECTED
                        ),
                        lifecycle=(
                            ExecutionLifecycleState.CANCELLED
                            if is_shutdown
                            else ExecutionLifecycleState.REJECTED
                        ),
                        category=("shutdown" if is_shutdown else "validation"),
                        approved=False,
                        wait_s=wait_s,
                        prior_waits_total=cumulative_confirm_wait_seconds,
                    )

                cumulative_confirm_wait_seconds += wait_s

                if self._is_shutting_down:
                    return _batch_abort_report(
                        idx=idx,
                        cmd=cmd,
                        cmd_id=cmd_id,
                        token=token,
                        started_at=batch_started_at,
                        reason="shutdown_in_progress",
                        status=ExecutionStatus.CANCELLED,
                        lifecycle=ExecutionLifecycleState.CANCELLED,
                        category="shutdown",
                        approved=True,
                        prior_waits_total=cumulative_confirm_wait_seconds,
                    )
                if self.emergency_controller.is_stopped:
                    return _batch_abort_report(
                        idx=idx,
                        cmd=cmd,
                        cmd_id=cmd_id,
                        token=token,
                        started_at=batch_started_at,
                        reason="emergency_stop_active",
                        category="emergency_stop",
                        approved=True,
                        prior_waits_total=cumulative_confirm_wait_seconds,
                    )
                if self.intent_manager is not None and not await self.intent_manager.is_current(
                    cmd.intent_version
                ):
                    return _batch_abort_report(
                        idx=idx,
                        cmd=cmd,
                        cmd_id=cmd_id,
                        token=token,
                        started_at=batch_started_at,
                        reason="stale_intent_version",
                        status=ExecutionStatus.STALE,
                        category="stale_intent",
                        approved=True,
                        prior_waits_total=cumulative_confirm_wait_seconds,
                    )
                if self.privacy_gate is not None:
                    mid_priv = self.privacy_gate.evaluate()
                    if not mid_priv.allowed:
                        return _batch_abort_report(
                            idx=idx,
                            cmd=cmd,
                            cmd_id=cmd_id,
                            token=token,
                            started_at=batch_started_at,
                            reason=f"privacy_gate:{mid_priv.reason}",
                            category="privacy_gate",
                            approved=True,
                            prior_waits_total=cumulative_confirm_wait_seconds,
                        )

                self._lifecycle_state = ExecutionLifecycleState.APPROVED
                self._audit(
                    "confirmation_approved",
                    intent_version=cmd.intent_version,
                    command_id=cmd_id,
                    action=cmd.action.value,
                    lifecycle_state=ExecutionLifecycleState.APPROVED.value,
                    approved=True,
                    details={
                        "confirmation_token": token,
                        "confirmation_wait_ms": round(wait_s * 1000.0, 2),
                    },
                )
                per_cmd_waits[idx] = wait_s
                pre_approved_tokens[idx] = token
        else:
            for idx, cmd in enumerate(batch.commands):
                mx, my = pre_mapped_coords[idx]
                no_confirm_details: dict[str, Any] = {
                    "dry_run": dry_run,
                    "has_coords": cmd.x is not None and cmd.y is not None,
                    "text_len": len(cmd.text) if cmd.text is not None else None,
                    "batch_step": idx + 1,
                    "batch_total": len(batch.commands),
                }
                if mx is not None and my is not None:
                    no_confirm_details["mapped_x"] = mx
                    no_confirm_details["mapped_y"] = my
                self._audit(
                    "execution_proposed",
                    intent_version=cmd.intent_version,
                    command_id=cmd_ids[idx],
                    action=cmd.action.value,
                    lifecycle_state=ExecutionLifecycleState.PROPOSED.value,
                    details=no_confirm_details,
                )
                self._consumed_confirmation_tokens.add(tokens[idx])
                pre_approved_tokens[idx] = tokens[idx]

        # Phase 3: Dispatch all approved commands sequentially with focus & deadline guards.
        results: list[ExecutionResult] = []
        stopped_early = False
        stop_reason: str | None = None
        click_focus_baseline: ForegroundWindowInfo | None = None
        cumulative_wait_action_seconds = 0.0
        has_launch_action = any(cmd.action == ActionType.LAUNCH_APP for cmd in batch.commands)
        launch_completed_in_batch = False
        effective_batch_deadline_s = (
            batch_timeout_seconds
            if batch_timeout_seconds is not None
            else self.settings.execution_batch_timeout_seconds
        )

        for idx, cmd in enumerate(batch.commands):
            active_elapsed_s = max(
                0.0,
                (self._clock() - batch_started_at) - cumulative_confirm_wait_seconds,
            )
            if active_elapsed_s > effective_batch_deadline_s:
                now_ts = self._clock()
                self._lifecycle_state = ExecutionLifecycleState.REJECTED
                if self.metrics:
                    self.metrics.increment("actions_rejected")
                self._audit(
                    "execution_rejected",
                    intent_version=cmd.intent_version,
                    command_id=cmd_ids[idx],
                    action=cmd.action.value,
                    lifecycle_state=ExecutionLifecycleState.REJECTED.value,
                    approved=True,
                    reason="batch_execution_deadline_exceeded",
                    details={
                        "command_index": idx,
                        "failure_reason": "batch_execution_deadline_exceeded",
                        "active_elapsed_ms": round(active_elapsed_s * 1000.0, 2),
                        "batch_deadline_ms": round(effective_batch_deadline_s * 1000.0, 2),
                    },
                )
                results.append(
                    ExecutionResult(
                        command_id=cmd_ids[idx],
                        action=cmd.action,
                        status=ExecutionStatus.REJECTED,
                        started_at=now_ts,
                        completed_at=now_ts,
                        execution_duration=0.0,
                        intent_version=cmd.intent_version,
                        command_index=idx,
                        error_category="deadline",
                        error_description="batch_execution_deadline_exceeded",
                        app_id=cmd.app_id,
                        lifecycle_state=ExecutionLifecycleState.REJECTED,
                        confirmed=True,
                        worker_completed=True,
                        confirmation_token=tokens[idx],
                        confirmation_wait_seconds=per_cmd_waits[idx],
                    )
                )
                stopped_early = True
                stop_reason = "batch_execution_deadline_exceeded"
                break

            effective_ver = (
                self.intent_manager.current_version
                if self.intent_manager is not None
                else current_intent_version
            )
            # Do not enforce target foreground before launch_app runs in a launch workflow.
            cmd_expected_target = (
                None
                if (has_launch_action and not launch_completed_in_batch)
                else batch.expected_target_process
            )
            res = await self.execute_command(
                cmd,
                current_intent_version=effective_ver,
                screen_dimensions=screen_dimensions,
                image_dimensions=batch.source_image_dimensions,
                original_screen_dimensions=batch.original_screen_dimensions,
                expected_target_process=cmd_expected_target,
                monitor_geometry=monitor_geometry,
                confirmed=True,
                dry_run=dry_run,
                command_id=cmd_ids[idx],
                command_index=idx,
                topology=topology,
                previous_topology=previous_topology,
                allow_mixed_dpi=allow_mixed_dpi,
                prior_confirmation_wait_seconds=(
                    cumulative_confirm_wait_seconds - per_cmd_waits[idx]
                ),
                prior_wait_action_seconds=cumulative_wait_action_seconds,
                pre_approved_token=pre_approved_tokens[idx],
                pre_approved_wait_seconds=per_cmd_waits[idx],
                expected_focus=(
                    click_focus_baseline
                    if (not dry_run and cmd.action == ActionType.TYPE)
                    else None
                ),
            )
            results.append(res)
            if (
                cmd.action == ActionType.WAIT
                and res.status == ExecutionStatus.EXECUTED
                and not dry_run
            ):
                cumulative_wait_action_seconds += max(0.0, res.completed_at - res.started_at)
            if cmd.action == ActionType.LAUNCH_APP and res.status in (
                ExecutionStatus.EXECUTED,
                ExecutionStatus.DRY_RUN,
            ):
                launch_completed_in_batch = True
                if not dry_run and res.launch_foreground_verified:
                    captured_focus = self._inspect_foreground_window()
                    if captured_focus is not None:
                        click_focus_baseline = captured_focus
            if (
                res.status == ExecutionStatus.EXECUTED
                and not dry_run
                and cmd.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK)
            ):
                captured_focus = self._inspect_foreground_window()
                if captured_focus is not None:
                    click_focus_baseline = captured_focus
                    target_acquired = target_process_matches(
                        cmd_expected_target,
                        captured_focus.process_name,
                    )
                    self._audit(
                        "focus_captured",
                        intent_version=cmd.intent_version,
                        command_id=cmd_ids[idx],
                        action=cmd.action.value,
                        details={
                            "is_available": captured_focus.is_available,
                            "is_secure_desktop": captured_focus.is_secure_desktop,
                            "hwnd": captured_focus.hwnd,
                            "pid": captured_focus.pid,
                            "process_name": captured_focus.process_name,
                            "expected_target_process": cmd_expected_target,
                            "target_acquired": target_acquired,
                            "post_click_foreground": _window_audit_identity(
                                captured_focus,
                                privacy_gate=self.privacy_gate,
                                secrets=self.settings.secret_values(),
                            ),
                        },
                    )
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

        executed_results = [r for r in results if r.status == ExecutionStatus.EXECUTED]
        final_executed_at = executed_results[-1].completed_at if executed_results else None
        total_conf_ms = cumulative_confirm_wait_seconds * 1000.0
        total_dispatch_ms = sum(r.action_dispatch_ms for r in results)
        total_exec_ms = sum(r.execution_duration_ms for r in results)
        report = BatchExecutionReport(
            request_id=batch.request_id,
            intent_version=batch.intent_version,
            results=tuple(results),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            final_executed_completed_at=final_executed_at,
            confirmation_wait_ms=total_conf_ms,
            action_dispatch_ms=total_dispatch_ms,
            action_total_ms=total_conf_ms + total_exec_ms,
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
        self.app_launcher.close()
        self._worker_dispatch_in_flight = False
        self._worker_completed = True
