"""Windows monitor geometry, Win32 DPI discovery, and safe coordinate mapping."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass


class CoordinateMappingError(ValueError):
    """Raised when pointer coordinates are out of bounds or DPI mapping is uncertain."""

    def __init__(self, message: str, *, reason: str = "uncertain_coordinate_mapping") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class MonitorGeometry:
    """Physical and optional logical/DPI geometry for a target Windows monitor."""

    index: int = 1
    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080
    dpi_scale: float = 1.0
    logical_width: int | None = None
    logical_height: int | None = None
    dpi_x: int = 96
    dpi_y: int = 96
    is_primary: bool = True
    device_name: str = ""

    def effective_target_dimensions(self) -> tuple[int, int]:
        """Return target automation dimensions accounting for logical scaling when provided."""
        if self.logical_width is not None and self.logical_height is not None:
            return self.logical_width, self.logical_height
        if self.dpi_x <= 0 or self.dpi_y <= 0:
            raise CoordinateMappingError(
                f"Invalid monitor DPI values {self.dpi_x}x{self.dpi_y}.",
                reason="uncertain_coordinate_mapping",
            )
        if self.dpi_x != self.dpi_y:
            raise CoordinateMappingError(
                f"Anisotropic monitor DPI ({self.dpi_x} != {self.dpi_y}); rejecting mapping.",
                reason="uncertain_coordinate_mapping",
            )
        if self.dpi_scale <= 0.0:
            raise CoordinateMappingError(
                f"Invalid monitor DPI scale {self.dpi_scale}.",
                reason="uncertain_coordinate_mapping",
            )
        if self.dpi_scale == 1.0:
            return self.width, self.height
        return (
            round(self.width / self.dpi_scale),
            round(self.height / self.dpi_scale),
        )


@dataclass(frozen=True, slots=True)
class MonitorTopologySnapshot:
    """Snapshot of all discovered monitors and mixed-DPI / topology state."""

    monitors: tuple[MonitorGeometry, ...]
    is_mixed_dpi: bool
    process_dpi_awareness: int
    topology_signature: str

    def get_monitor(self, monitor_index: int) -> MonitorGeometry | None:
        """Return MonitorGeometry matching 1-based MSS monitor index, or primary for 1."""
        for mon in self.monitors:
            if mon.index == monitor_index:
                return mon
        if monitor_index == 1:
            for mon in self.monitors:
                if mon.is_primary:
                    return mon
        return None


@dataclass(frozen=True, slots=True)
class MappedCoordinates:
    """Validated target coordinates ready for desktop pointer dispatch."""

    x: int
    y: int
    source_x: int
    source_y: int
    scale_x: float = 1.0
    scale_y: float = 1.0


def _compute_topology_signature(monitors: tuple[MonitorGeometry, ...], awareness: int) -> str:
    parts = [
        f"{m.index}:{m.device_name}:{m.left},{m.top},{m.width},{m.height}:"
        f"{m.dpi_x},{m.dpi_y},{m.dpi_scale:.3f}"
        for m in monitors
    ]
    parts.append(f"awareness={awareness}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def build_topology_snapshot(
    monitors: list[MonitorGeometry] | tuple[MonitorGeometry, ...],
    *,
    process_dpi_awareness: int = 1,
) -> MonitorTopologySnapshot:
    """Construct a MonitorTopologySnapshot and evaluate mixed-DPI status."""
    ordered = tuple(sorted(monitors, key=lambda m: (not m.is_primary, m.index, m.left, m.top)))
    unique_scales = {round(m.dpi_scale, 3) for m in ordered if m.width > 0 and m.height > 0}
    anisotropic = any(m.dpi_x != m.dpi_y for m in ordered)
    is_mixed = len(unique_scales) > 1 or anisotropic
    sig = _compute_topology_signature(ordered, process_dpi_awareness)
    return MonitorTopologySnapshot(
        monitors=ordered,
        is_mixed_dpi=is_mixed,
        process_dpi_awareness=process_dpi_awareness,
        topology_signature=sig,
    )


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", wt.RECT),
        ("rcWork", wt.RECT),
        ("dwFlags", wt.DWORD),
        ("szDevice", wt.WCHAR * 32),
    ]


def discover_win32_monitors() -> MonitorTopologySnapshot:
    """Read Windows monitor bounds and per-monitor DPI without changing OS settings."""
    if sys.platform != "win32":
        return build_topology_snapshot([], process_dpi_awareness=0)

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return build_topology_snapshot([], process_dpi_awareness=0)

    user32 = windll.user32
    shcore = getattr(windll, "shcore", None)

    awareness = 0
    if shcore is not None and hasattr(shcore, "GetProcessDpiAwareness"):
        aw = wt.INT(0)
        if shcore.GetProcessDpiAwareness(0, ctypes.byref(aw)) == 0:
            awareness = int(aw.value)

    raw_items: list[tuple[str, int, int, int, int, bool, int, int]] = []
    enum_proc_type = ctypes.WINFUNCTYPE(
        wt.BOOL,
        wt.HMONITOR,
        wt.HDC,
        ctypes.POINTER(wt.RECT),
        wt.LPARAM,
    )

    def _callback(
        hmon: wt.HMONITOR,
        hdc: wt.HDC,
        lprect: object,
        lparam: wt.LPARAM,
    ) -> bool:
        del hdc, lprect, lparam
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return True
        left = int(mi.rcMonitor.left)
        top = int(mi.rcMonitor.top)
        width = int(mi.rcMonitor.right - mi.rcMonitor.left)
        height = int(mi.rcMonitor.bottom - mi.rcMonitor.top)
        is_primary = bool(mi.dwFlags & 1)
        device_name = str(mi.szDevice)

        dpi_x, dpi_y = 96, 96
        if shcore is not None and hasattr(shcore, "GetDpiForMonitor"):
            dx = wt.UINT(96)
            dy = wt.UINT(96)
            if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                dpi_x = int(dx.value) or 96
                dpi_y = int(dy.value) or 96

        raw_items.append((device_name, left, top, width, height, is_primary, dpi_x, dpi_y))
        return True

    user32.EnumDisplayMonitors(None, None, enum_proc_type(_callback), 0)

    # Order primary monitor first so index 1 aligns with MSS primary convention.
    raw_items.sort(key=lambda item: (not item[5], item[1], item[2]))
    monitors: list[MonitorGeometry] = []
    for idx, (dev_name, left, top, width, height, is_primary, dpi_x, dpi_y) in enumerate(
        raw_items, start=1
    ):
        scale = dpi_x / 96.0
        # When process awareness == 0 (unaware), Win32 returns virtualized logical bounds.
        if awareness == 0:
            logical_w, logical_h = width, height
        else:
            logical_w = round(width / scale) if scale != 1.0 else width
            logical_h = round(height / scale) if scale != 1.0 else height

        monitors.append(
            MonitorGeometry(
                index=idx,
                left=left,
                top=top,
                width=width,
                height=height,
                dpi_scale=scale,
                logical_width=logical_w,
                logical_height=logical_h,
                dpi_x=dpi_x,
                dpi_y=dpi_y,
                is_primary=is_primary,
                device_name=dev_name,
            )
        )

    return build_topology_snapshot(monitors, process_dpi_awareness=awareness)


class WindowsMonitorDiscovery:
    """Tracks monitor topology and detects display/DPI configuration changes."""

    def __init__(
        self,
        *,
        probe_fn: Callable[[], MonitorTopologySnapshot] | None = None,
    ) -> None:
        self._probe_fn = probe_fn or discover_win32_monitors
        self._last_snapshot: MonitorTopologySnapshot | None = None

    @property
    def last_snapshot(self) -> MonitorTopologySnapshot | None:
        """Return the most recently observed MonitorTopologySnapshot."""
        return self._last_snapshot

    def snapshot(self) -> MonitorTopologySnapshot:
        """Capture and store the current monitor topology snapshot."""
        snap = self._probe_fn()
        self._last_snapshot = snap
        return snap

    def has_topology_changed(self, baseline: MonitorTopologySnapshot | None = None) -> bool:
        """Return True if current monitors/DPI differ from baseline (or last snapshot)."""
        ref = baseline if baseline is not None else self._last_snapshot
        current = self.snapshot()
        if ref is None:
            return False
        return current.topology_signature != ref.topology_signature


class CoordinateMapper:
    """Validates and maps frame coordinates into Windows automation coordinates."""

    def __init__(self, *, scale_tolerance: float = 0.02) -> None:
        if scale_tolerance < 0.0:
            raise ValueError("scale_tolerance must be non-negative.")
        self._scale_tolerance = scale_tolerance

    def map_coordinates(
        self,
        *,
        x: int,
        y: int,
        screen_dimensions: tuple[int, int] | None,
        image_dimensions: tuple[int, int] | None = None,
        monitor_geometry: MonitorGeometry | None = None,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
    ) -> MappedCoordinates:
        """Validate image/source bounds and map deterministically to target display space.

        Rejects coordinates if ``screen_dimensions`` is unknown, ``image_dimensions``
        are invalid, coordinates are out of bounds, topology changed since planning,
        mixed-DPI is unsafe, or non-uniform aspect/DPI scaling makes the target
        position uncertain.
        """
        if screen_dimensions is None:
            raise CoordinateMappingError(
                "Screen dimensions are unknown; refusing pointer coordinate mapping.",
                reason="screen_dimensions_unknown",
            )

        src_w, src_h = screen_dimensions
        if src_w <= 0 or src_h <= 0:
            raise CoordinateMappingError(
                f"Invalid source screen dimensions {src_w}x{src_h}.",
                reason="uncertain_coordinate_mapping",
            )

        if image_dimensions is not None:
            img_w, img_h = image_dimensions
            if img_w <= 0 or img_h <= 0:
                raise CoordinateMappingError(
                    f"Invalid model image dimensions {img_w}x{img_h}.",
                    reason="uncertain_coordinate_mapping",
                )
            img_scale_x = src_w / float(img_w)
            img_scale_y = src_h / float(img_h)
            if abs(img_scale_x - img_scale_y) > self._scale_tolerance:
                raise CoordinateMappingError(
                    f"Image-to-screen aspect mismatch ({img_w}x{img_h} -> {src_w}x{src_h}); "
                    "rejecting uncertain coordinate mapping.",
                    reason="uncertain_coordinate_mapping",
                )
            input_w, input_h = img_w, img_h
        else:
            input_w, input_h = src_w, src_h

        if not (0 <= x < input_w and 0 <= y < input_h):
            raise CoordinateMappingError(
                f"Coordinates ({x}, {y}) outside source bounds {input_w}x{input_h}.",
                reason="coordinates_out_of_bounds",
            )

        if (
            previous_topology is not None
            and topology is not None
            and previous_topology.topology_signature != topology.topology_signature
        ):
            raise CoordinateMappingError(
                "Display topology or DPI changed after frame capture; rejecting stale click.",
                reason="monitor_topology_changed",
            )

        if topology is not None and topology.is_mixed_dpi and not allow_mixed_dpi:
            raise CoordinateMappingError(
                "Mixed-DPI multi-monitor configuration detected; rejecting uncertain mapping.",
                reason="uncertain_mixed_dpi_mapping",
            )

        if monitor_geometry is None:
            if (input_w, input_h) == (src_w, src_h):
                return MappedCoordinates(x=x, y=y, source_x=x, source_y=y)
            scale_x = src_w / float(input_w)
            scale_y = src_h / float(input_h)
            mapped_x = min(round(x * scale_x), src_w - 1)
            mapped_y = min(round(y * scale_y), src_h - 1)
            return MappedCoordinates(
                x=mapped_x,
                y=mapped_y,
                source_x=x,
                source_y=y,
                scale_x=scale_x,
                scale_y=scale_y,
            )

        if monitor_geometry.width <= 0 or monitor_geometry.height <= 0:
            raise CoordinateMappingError(
                "Monitor geometry has non-positive dimensions.",
                reason="uncertain_coordinate_mapping",
            )

        # When process_dpi_awareness >= 1 (e.g. after PyAutoGUI calls SetProcessDPIAware),
        # Windows EnumDisplayMonitors & SetCursorPos operate in physical pixels directly.
        if topology is not None and topology.process_dpi_awareness >= 1:
            if monitor_geometry.dpi_x != monitor_geometry.dpi_y:
                raise CoordinateMappingError(
                    f"Anisotropic monitor DPI ({monitor_geometry.dpi_x} != "
                    f"{monitor_geometry.dpi_y}); rejecting mapping.",
                    reason="uncertain_coordinate_mapping",
                )
            target_w, target_h = monitor_geometry.width, monitor_geometry.height
        else:
            target_w, target_h = monitor_geometry.effective_target_dimensions()
        if target_w <= 0 or target_h <= 0:
            raise CoordinateMappingError(
                "Resolved target display dimensions are non-positive.",
                reason="uncertain_coordinate_mapping",
            )

        scale_x = target_w / float(input_w)
        scale_y = target_h / float(input_h)
        if abs(scale_x - scale_y) > self._scale_tolerance:
            raise CoordinateMappingError(
                f"Non-uniform DPI/aspect scaling (scale_x={scale_x:.4f}, scale_y={scale_y:.4f}); "
                "rejecting uncertain click target.",
                reason="uncertain_coordinate_mapping",
            )

        local_x = min(round(x * scale_x), target_w - 1)
        local_y = min(round(y * scale_y), target_h - 1)
        if not (0 <= local_x < target_w and 0 <= local_y < target_h):
            raise CoordinateMappingError(
                f"Mapped coordinates ({local_x}, {local_y}) exceed target {target_w}x{target_h}.",
                reason="coordinates_out_of_bounds",
            )

        return MappedCoordinates(
            x=monitor_geometry.left + local_x,
            y=monitor_geometry.top + local_y,
            source_x=x,
            source_y=y,
            scale_x=scale_x,
            scale_y=scale_y,
        )
