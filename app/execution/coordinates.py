"""Windows monitor geometry and DPI-aware coordinate validation/mapping."""

from __future__ import annotations

from dataclasses import dataclass


class CoordinateMappingError(ValueError):
    """Raised when pointer coordinates are out of bounds or DPI mapping is uncertain."""

    def __init__(self, message: str, *, reason: str = "uncertain_coordinate_mapping") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class MonitorGeometry:
    """Physical and optional logical geometry for a target Windows monitor."""

    index: int = 1
    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080
    dpi_scale: float = 1.0
    logical_width: int | None = None
    logical_height: int | None = None

    def effective_target_dimensions(self) -> tuple[int, int]:
        """Return target automation dimensions accounting for logical scaling when provided."""
        if self.logical_width is not None and self.logical_height is not None:
            return self.logical_width, self.logical_height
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
class MappedCoordinates:
    """Validated target coordinates ready for desktop pointer dispatch."""

    x: int
    y: int
    source_x: int
    source_y: int
    scale_x: float = 1.0
    scale_y: float = 1.0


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
        monitor_geometry: MonitorGeometry | None = None,
    ) -> MappedCoordinates:
        """Validate source bounds and map to target display space safely.

        Rejects coordinates if ``screen_dimensions`` is unknown, out of bounds,
        or if non-uniform aspect/DPI scaling makes the target position uncertain.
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

        if not (0 <= x < src_w and 0 <= y < src_h):
            raise CoordinateMappingError(
                f"Coordinates ({x}, {y}) outside source bounds {src_w}x{src_h}.",
                reason="coordinates_out_of_bounds",
            )

        if monitor_geometry is None:
            return MappedCoordinates(x=x, y=y, source_x=x, source_y=y)

        if monitor_geometry.width <= 0 or monitor_geometry.height <= 0:
            raise CoordinateMappingError(
                "Monitor geometry has non-positive dimensions.",
                reason="uncertain_coordinate_mapping",
            )

        target_w, target_h = monitor_geometry.effective_target_dimensions()
        if target_w <= 0 or target_h <= 0:
            raise CoordinateMappingError(
                "Resolved target display dimensions are non-positive.",
                reason="uncertain_coordinate_mapping",
            )

        scale_x = target_w / float(src_w)
        scale_y = target_h / float(src_h)
        if abs(scale_x - scale_y) > self._scale_tolerance:
            raise CoordinateMappingError(
                f"Non-uniform DPI/aspect scaling (scale_x={scale_x:.4f}, scale_y={scale_y:.4f}); "
                "rejecting uncertain click target.",
                reason="uncertain_coordinate_mapping",
            )

        local_x = round(x * scale_x)
        local_y = round(y * scale_y)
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
