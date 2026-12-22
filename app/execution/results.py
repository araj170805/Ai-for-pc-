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
        """Number of commands cancelled mid-flight or via emergency stop."""
        return sum(1 for r in self.results if r.status == ExecutionStatus.CANCELLED)
