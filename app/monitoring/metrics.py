"""High-resolution latency timing and real operational event counters.

This module intentionally records only observed events and provider-reported usage.
It never estimates or fabricates token counts or cost savings.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StageLatencySummary:
    """Observed latency summary for a named pipeline stage in milliseconds."""

    count: int
    last_ms: float
    min_ms: float
    max_ms: float
    avg_ms: float


class MetricsCollector:
    """Thread-safe collector for real stage timings, counters, and provider usage."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._latencies_ms: dict[str, list[float]] = {}
        self._observed_prompt_tokens: int = 0
        self._observed_output_tokens: int = 0

    @property
    def enabled(self) -> bool:
        """Return whether benchmark metric collection is enabled."""
        return self._enabled

    def increment(self, name: str, amount: int = 1) -> int:
        """Increment a named counter and return the updated total."""
        if not self._enabled:
            return 0
        with self._lock:
            updated = self._counters.get(name, 0) + amount
            self._counters[name] = updated
            return updated

    def get_counter(self, name: str) -> int:
        """Return the current count for a named metric."""
        with self._lock:
            return self._counters.get(name, 0)

    def record_latency_ms(self, stage: str, elapsed_ms: float) -> None:
        """Record an observed duration in milliseconds for a named stage."""
        if not self._enabled:
            return
        with self._lock:
            self._latencies_ms.setdefault(stage, []).append(max(0.0, elapsed_ms))

    @contextmanager
    def measure_latency(self, stage: str) -> Iterator[None]:
        """Measure wall-clock execution latency of a block using time.perf_counter."""
        if not self._enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.record_latency_ms(stage, elapsed_ms)

    def record_provider_token_usage(
        self,
        *,
        prompt_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        """Accumulate actual provider-reported token counts when present."""
        if not self._enabled:
            return
        with self._lock:
            if prompt_tokens is not None and prompt_tokens >= 0:
                self._observed_prompt_tokens += prompt_tokens
            if output_tokens is not None and output_tokens >= 0:
                self._observed_output_tokens += output_tokens

    def get_stage_summary(self, stage: str) -> StageLatencySummary | None:
        """Return summary statistics for a measured stage, or None if unrecorded."""
        with self._lock:
            samples = self._latencies_ms.get(stage)
            if not samples:
                return None
            return StageLatencySummary(
                count=len(samples),
                last_ms=samples[-1],
                min_ms=min(samples),
                max_ms=max(samples),
                avg_ms=sum(samples) / len(samples),
            )

    def snapshot(self) -> dict[str, object]:
        """Return a serializable snapshot of all observed metrics."""
        with self._lock:
            stages = {
                stage: {
                    "count": len(values),
                    "last_ms": round(values[-1], 3),
                    "min_ms": round(min(values), 3),
                    "max_ms": round(max(values), 3),
                    "avg_ms": round(sum(values) / len(values), 3),
                }
                for stage, values in self._latencies_ms.items()
                if values
            }
            return {
                "enabled": self._enabled,
                "counters": dict(self._counters),
                "stages_ms": stages,
                "observed_tokens": {
                    "prompt_tokens": self._observed_prompt_tokens,
                    "output_tokens": self._observed_output_tokens,
                },
            }
