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
    error_category: str | None = None
    error_description: str | None = None
    mapped_x: int | None = None
    mapped_y: int | None = None
    validation_latency_ms: float = 0.0
    dispatch_latency_ms: float = 0.0
    lifecycle_state: ExecutionLifecycleState = ExecutionLifecycleState.COMPLETED
    confirmed: bool | None = None
    worker_completed: bool | None = None
    confirmation_token: str | None = None

    @property
    def execution_duration_ms(self) -> float:
        """Return total command execution duration in milliseconds."""
        return self.execution_duration * 1000.0


@dataclass(frozen=True, slots=True)
class BatchExecutionReport:
    """Aggregated outcome report for a sequential CommandBatch execution."""

    request_id: str
    intent_version: int
    results: tuple[ExecutionResult, ...] = field(default_factory=tuple)
    stopped_early: bool = False
    stop_reason: str | None = None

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
