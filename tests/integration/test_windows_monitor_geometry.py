"""Integration tests for Windows monitor geometry discovery and mixed-DPI rejection."""

from __future__ import annotations

import pytest
from app.core.config import ActionType, AppSettings
from app.execution.controller import ExecutionController
from app.execution.coordinates import (
    CoordinateMapper,
    CoordinateMappingError,
    MonitorGeometry,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
)
from app.execution.results import ExecutionStatus
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand, Coordinates


def test_coordinate_mapper_handles_uniform_dpi_and_physical_scale() -> None:
    """Uniform 125% DPI monitor maps physical PyAutoGUI (awareness>=1) and logical (0) space."""
    mon1 = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        logical_width=1536,
        logical_height=864,
        dpi_x=120,
        dpi_y=120,
        is_primary=True,
        device_name=r"\\.\DISPLAY1",
    )
    aware_snap = build_topology_snapshot([mon1], process_dpi_awareness=1)
    assert aware_snap.is_mixed_dpi is False

    mapper = CoordinateMapper()
    mapped_aware = mapper.map_coordinates(
        x=960,
        y=540,
        screen_dimensions=(1920, 1080),
        monitor_geometry=mon1,
        topology=aware_snap,
        previous_topology=aware_snap,
    )
    assert mapped_aware.x == 960
    assert mapped_aware.y == 540
    assert mapped_aware.scale_x == pytest.approx(1.0)

    unaware_snap = build_topology_snapshot([mon1], process_dpi_awareness=0)
    mapped_unaware = mapper.map_coordinates(
        x=960,
        y=540,
        screen_dimensions=(1920, 1080),
        monitor_geometry=mon1,
        topology=unaware_snap,
        previous_topology=unaware_snap,
    )
    assert mapped_unaware.x == 768
    assert mapped_unaware.y == 432
    assert mapped_unaware.scale_x == pytest.approx(0.8)


def test_coordinate_mapper_rejects_mixed_dpi_and_topology_change() -> None:
    """Mixed-DPI multi-monitor setups and mid-session topology changes must reject safely."""
    mon_primary = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        logical_width=1536,
        logical_height=864,
        dpi_x=120,
        dpi_y=120,
        is_primary=True,
        device_name=r"\\.\DISPLAY1",
    )
    mon_secondary_mixed = MonitorGeometry(
        index=2,
        left=1920,
        top=0,
        width=2560,
        height=1440,
        dpi_scale=1.0,
        logical_width=2560,
        logical_height=1440,
        dpi_x=96,
        dpi_y=96,
        is_primary=False,
        device_name=r"\\.\DISPLAY2",
    )
    mixed_snap = build_topology_snapshot(
        [mon_primary, mon_secondary_mixed],
        process_dpi_awareness=2,
    )
    assert mixed_snap.is_mixed_dpi is True

    mapper = CoordinateMapper()
    with pytest.raises(CoordinateMappingError) as mixed_exc:
        mapper.map_coordinates(
            x=400,
            y=300,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mon_primary,
            topology=mixed_snap,
        )
    assert mixed_exc.value.reason == "uncertain_mixed_dpi_mapping"

    # Now simulate monitor scaling changing between capture baseline and execution.
    baseline = build_topology_snapshot([mon_primary], process_dpi_awareness=2)
    changed_mon = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.5,
        logical_width=1280,
        logical_height=720,
        dpi_x=144,
        dpi_y=144,
        is_primary=True,
        device_name=r"\\.\DISPLAY1",
    )
    changed = build_topology_snapshot([changed_mon], process_dpi_awareness=2)
    discovery = WindowsMonitorDiscovery(probe_fn=lambda: changed)
    assert discovery.has_topology_changed(baseline) is True

    with pytest.raises(CoordinateMappingError) as topo_exc:
        mapper.map_coordinates(
            x=400,
            y=300,
            screen_dimensions=(1920, 1080),
            monitor_geometry=changed_mon,
            topology=changed,
            previous_topology=baseline,
        )
    assert topo_exc.value.reason == "monitor_topology_changed"


async def test_execution_controller_blocks_uncertain_mixed_dpi_click() -> None:
    """ActionValidator & ExecutionController reject mixed-DPI clicks without mouse IO."""
    settings = AppSettings(_env_file=None, require_action_confirmation=False)
    mon1 = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        dpi_x=120,
        dpi_y=120,
        is_primary=True,
    )
    mon2 = MonitorGeometry(
        index=2,
        left=1920,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.0,
        dpi_x=96,
        dpi_y=96,
        is_primary=False,
    )
    mixed_topology = build_topology_snapshot([mon1, mon2], process_dpi_awareness=2)

    validator = ActionValidator(settings)
    cmd = ComputerCommand(
        action=ActionType.CLICK,
        coordinates=Coordinates(x=500, y=500),
        reasoning_summary="Click window center",
        intent_version=1,
    )
    val_res = validator.validate(
        command=cmd,
        current_intent_version=1,
        screen_dimensions=(1920, 1080),
        monitor_geometry=mon1,
        topology=mixed_topology,
        dry_run=True,
    )
    assert val_res.is_valid is False
    assert val_res.rejection_reason == "uncertain_mixed_dpi_mapping"

    controller = ExecutionController(settings=settings)
    try:
        res = await controller.execute_command(
            cmd,
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mon1,
            topology=mixed_topology,
            dry_run=True,
            confirmed=True,
        )
        assert res.status == ExecutionStatus.REJECTED
        assert res.error_description == "uncertain_mixed_dpi_mapping"
    finally:
        controller.close()
