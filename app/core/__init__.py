"""Core orchestration, configuration, state, and event primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.config import (
    ActionType,
    AppEnv,
    AppSettings,
    ConfigurationError,
    LogLevel,
    VadBackend,
    load_settings,
)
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
from app.core.state import (
    ActiveIntent,
    AgentLifecycleState,
    SessionBudgetLimiter,
    SharedState,
)

if TYPE_CHECKING:
    from app.core.orchestrator import Orchestrator


def __getattr__(name: str) -> object:
    """Lazily expose Orchestrator to avoid circular imports with app.execution."""
    if name == "Orchestrator":
        from app.core.orchestrator import Orchestrator

        return Orchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ActionType",
    "ActiveIntent",
    "AgentEvent",
    "AgentLifecycleState",
    "AppEnv",
    "AppSettings",
    "AsyncEventBus",
    "BoundedBatchQueue",
    "ChangeLevel",
    "ConfigurationError",
    "EventType",
    "InferenceRequest",
    "LatestFrameBuffer",
    "LatestInferenceQueue",
    "LogLevel",
    "LoopName",
    "Orchestrator",
    "ScreenFrame",
    "SessionBudgetLimiter",
    "SharedState",
    "TranscriptEvent",
    "VadBackend",
    "load_settings",
]
