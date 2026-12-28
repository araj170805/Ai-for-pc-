"""Structured execution outcome models for SkyPilot AI desktop automation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.core.config import ActionType


class ExecutionStatus(StrEnum):
    """Outcome states for a single validated/dispatched desktop command."""

    EXECUTED = "executed"
    REJECTED = "rejected"
    DRY_RUN = "dry_run"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STALE = "stale"
    UNCERTAIN = "uncertain"


class ExecutionLifecycleState(StrEnum):
    """Fine-grained per-command execution state machine transitions."""

    PROPOSED = "PROPOSED"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    APPROVED = "APPROVED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    UNCERTAIN = "UNCERTAIN"


class VerificationStatus(StrEnum):
    """Outcome classification for post-execution verification."""

    SCREEN_CHANGED = "SCREEN_CHANGED"
    CONTENT_VERIFIED = "CONTENT_VERIFIED"
    CONTENT_MISMATCH = "CONTENT_MISMATCH"
    UNKNOWN = "UNKNOWN"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class OutcomeVerificationResult:
    """Structured result of post-execution verification with explicit timing metrics."""

    status: VerificationStatus
    screen_changed: bool = False
    frame_id: int | None = None
    baseline_frame_id: int | None = None
    captured_at_monotonic: float | None = None
    verification_ms: float = 0.0
    screen_capture_wait_ms: float = 0.0
    method: str = "screen_hash"
    reason: str | None = None
    expected_content_requested: bool = False
    expected_target_process: str | None = None
    actual_target_process: str | None = None

    @property
    def is_verified(self) -> bool:
        """Return True only when required post-execution verification genuinely succeeds."""
        if self.expected_content_requested:
            return self.status == VerificationStatus.CONTENT_VERIFIED
        return self.status in (
            VerificationStatus.SCREEN_CHANGED,
            VerificationStatus.CONTENT_VERIFIED,
        )


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Structured audit record produced for each executed or rejected command."""

    command_id: str
    action: ActionType
    status: ExecutionStatus
    started_at: float
    completed_at: float
    execution_duration: float
    intent_version: int
    command_index: int = 0
    error_category: str | None = None
    error_description: str | None = None
    mapped_x: int | None = None
    mapped_y: int | None = None
    image_x: int | None = None
    image_y: int | None = None
    app_id: str | None = None
    launch_pid: int | None = None
    launch_lifecycle_state: str | None = None
    launch_process_verified: bool | None = None
    launch_foreground_verified: bool | None = None
    validation_latency_ms: float = 0.0
    dispatch_latency_ms: float = 0.0
    lifecycle_state: ExecutionLifecycleState = ExecutionLifecycleState.COMPLETED
    confirmed: bool | None = None
    worker_completed: bool | None = None
    confirmation_token: str | None = None
    confirmation_wait_seconds: float = 0.0

    @property
    def execution_duration_ms(self) -> float:
        """Return total command execution duration in milliseconds."""
        return self.execution_duration * 1000.0

    @property
    def confirmation_wait_ms(self) -> float:
        """Return human confirmation wait duration in milliseconds."""
        return max(0.0, self.confirmation_wait_seconds * 1000.0)

    @property
    def action_dispatch_ms(self) -> float:
        """Return pure desktop worker dispatch duration in milliseconds."""
        return max(0.0, self.dispatch_latency_ms)

    @property
    def action_total_ms(self) -> float:
        """Return end-to-end command duration including confirmation wait."""
        base_ms = self.execution_duration_ms
        # For batch pre-approved commands, started_at begins at dispatch after upfront confirm.
        if self.confirmation_wait_seconds > 0.0 and base_ms < self.confirmation_wait_ms:
            return base_ms + self.confirmation_wait_ms
        return base_ms


@dataclass(frozen=True, slots=True)
class BatchExecutionReport:
    """Aggregated outcome report for a sequential CommandBatch execution."""

    request_id: str
    intent_version: int
    results: tuple[ExecutionResult, ...] = field(default_factory=tuple)
    stopped_early: bool = False
    stop_reason: str | None = None
    final_executed_completed_at: float | None = None
    confirmation_wait_ms: float = 0.0
    action_dispatch_ms: float = 0.0
    action_total_ms: float = 0.0

    @property
    def executed_count(self) -> int:
        """Number of commands actually dispatched to the desktop."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.EXECUTED)

    @property
    def dry_run_count(self) -> int:
        """Number of commands validated in dry-run mode."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.DRY_RUN)

    @property
    def rejected_count(self) -> int:
        """Number of commands blocked by validation/safety/bounds gates."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.REJECTED)

    @property
    def failed_count(self) -> int:
        """Number of commands that failed during dispatch."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.FAILED)

    @property
    def stale_count(self) -> int:
        """Number of commands rejected due to superseded intent_version."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.STALE)

    @property
    def cancelled_count(self) -> int:
        """Number of commands cancelled cleanly prior to worker dispatch."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.CANCELLED)

    @property
    def uncertain_count(self) -> int:
        """Number of commands cancelled while worker thread dispatch may still be in flight."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.UNCERTAIN)

    @property
    def rejected_details(self) -> tuple[dict[str, object], ...]:
        """Structured summary of rejected, stale, or failed commands in the batch."""
        items: list[dict[str, object]] = []
        for res in self.results:
            if res.status in (
                ExecutionStatus.REJECTED,
                ExecutionStatus.STALE,
                ExecutionStatus.FAILED,
            ):
                items.append(
                    {
                        "index": res.command_index,
                        "action": res.action.value,
                        "reason": res.error_description or res.status.value,
                        "status": res.status.value,
                    }
                )
        return tuple(items)

    @property
    def partial_execution(self) -> bool:
        """Return True if part of the batch executed before stopping/failing/cancelling."""
        return self.executed_count > 0 and (
            self.stopped_early
            or (
                self.rejected_count
                + self.failed_count
                + self.stale_count
                + self.cancelled_count
                + self.uncertain_count
            )
            > 0
        )
