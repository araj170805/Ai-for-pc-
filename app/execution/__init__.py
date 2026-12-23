"""Desktop action safety validation, coordinate mapping, and execution controllers."""

from app.execution.controller import ConfirmationCallback, ExecutionController
from app.execution.coordinates import (
    CoordinateMapper,
    CoordinateMappingError,
    MappedCoordinates,
    MonitorGeometry,
    MonitorTopologySnapshot,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
    discover_win32_monitors,
)
from app.execution.emergency import EmergencyStopController
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import (
    ExecutionBlockedError,
    ExecutionDispatchError,
    MouseExecutor,
)
from app.execution.results import BatchExecutionReport, ExecutionResult, ExecutionStatus
from app.execution.validator import ActionValidator, ValidationResult

__all__ = [
    "ActionValidator",
    "BatchExecutionReport",
    "ConfirmationCallback",
    "CoordinateMapper",
    "CoordinateMappingError",
    "EmergencyStopController",
    "ExecutionBlockedError",
    "ExecutionController",
    "ExecutionDispatchError",
    "ExecutionResult",
    "ExecutionStatus",
    "KeyboardExecutor",
    "MappedCoordinates",
    "MonitorGeometry",
    "MonitorTopologySnapshot",
    "MouseExecutor",
    "ValidationResult",
    "WindowsMonitorDiscovery",
    "build_topology_snapshot",
    "discover_win32_monitors",
]
