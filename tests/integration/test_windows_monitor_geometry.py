"""Integration tests for Windows monitor geometry discovery and mixed-DPI rejection."""

from __future__ import annotations

from typing import Any

import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter, SharedState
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
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates, ScrollDirection
from app.intelligence.gemini import GeminiClient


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


async def test_resized_1280x720_gemini_to_1920x1080_125dpi_physical_click_contract() -> None:
    """Verify 1920x1080 -> 1280x720 JPEG -> prompt -> physical PyAutoGUI without double-DPI."""
    import io
    import json
    import time

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), color=(30, 60, 90)).save(buf, format="PNG")
    frame = ScreenFrame(
        frame_id=1,
        captured_at_monotonic=time.perf_counter(),
        captured_at_ns=time.perf_counter_ns(),
        width=1920,
        height=1080,
        monitor_index=1,
        change_score=100.0,
        image_hash="h-1920x1080",
        image_bytes=buf.getvalue(),
    )

    prompts_seen: list[str] = []

    class _MockSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            prompts_seen.append(str(kwargs["contents"][1]))
            payload = {
                "status": "ready",
                "explanation": "Click Notepad area in attached 1280x720 screenshot.",
                "commands": [
                    {
                        "action": "click",
                        "coordinates": {"x": 675, "y": 300},
                        "reasoning_summary": "Target click in attached image space",
                    }
                ],
            }
            return type("_Resp", (), {"text": json.dumps(payload), "parsed": None})()

    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyCoordContractTest1234567890",
        gemini_model="gemini-3.5-flash-lite",
        ai_max_image_dimension=1280,
        ai_min_request_interval_seconds=0.0,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    await state.update_screen_frame(frame)
    intent = ActiveIntent(
        version=1,
        instruction="Click Notepad center",
        created_at_monotonic=time.perf_counter(),
    )

    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        client_factory=_MockSDK,
    )
    resp = await client.infer_actions(frame=frame, intent=intent)
    assert resp.image_diagnostics["original_dimensions"] == "1920x1080"
    assert resp.image_diagnostics["resized_dimensions"] == "1280x720"
    assert "Attached image resolution: 1280x720" in prompts_seen[0]
    assert "attached image pixel space (0 <= x < 1280, 0 <= y < 720)" in prompts_seen[0]
    assert resp.batch.source_image_dimensions == (1280, 720)
    assert resp.batch.original_screen_dimensions == (1920, 1080)
    assert resp.batch.expected_target_process == "notepad.exe"
    assert resp.batch.commands[0].x == 675 and resp.batch.commands[0].y == 300

    recorded_gui: list[tuple[Any, ...]] = []

    class _RecordingGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            recorded_gui.append(("click", x, y, button))

        def scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
            recorded_gui.append(("scroll", clicks, x, y))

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
    )
    aware_topology = build_topology_snapshot([mon1], process_dpi_awareness=1)
    controller = ExecutionController(settings=settings, backend_factory=lambda: _RecordingGui())
    try:
        report = await controller.execute_batch(
            resp.batch,
            current_intent_version=1,
            screen_dimensions=state.screen_dimensions,
            monitor_geometry=mon1,
            topology=aware_topology,
            previous_topology=aware_topology,
        )
        assert report.executed_count == 1
        assert report.results[0].image_x == 675
        assert report.results[0].image_y == 300
        assert report.results[0].mapped_x == 1012
        assert report.results[0].mapped_y == 450
        assert recorded_gui == [("click", 1012, 450, "left")]
    finally:
        controller.close()


async def test_negative_monitor_offsets_and_targeted_scroll_validation() -> None:
    """Negative left/top monitor offsets map cleanly and scroll coordinates are validated."""
    mon_left = MonitorGeometry(
        index=2,
        left=-1920,
        top=-100,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        logical_width=1536,
        logical_height=864,
        dpi_x=120,
        dpi_y=120,
        is_primary=False,
    )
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
    )
    uniform_topology = build_topology_snapshot([mon_primary, mon_left], process_dpi_awareness=1)
    mapper = CoordinateMapper()
    mapped = mapper.map_coordinates(
        x=200,
        y=150,
        screen_dimensions=(1920, 1080),
        monitor_geometry=mon_left,
        topology=uniform_topology,
    )
    assert mapped.x == -1720
    assert mapped.y == 50

    recorded_gui: list[tuple[Any, ...]] = []

    class _ScrollGui:
        FAILSAFE = True
        PAUSE = 0.0

        def scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> None:
            recorded_gui.append(("scroll", clicks, x, y))

    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )
    controller = ExecutionController(settings=settings, backend_factory=lambda: _ScrollGui())
    try:
        # Targeted scroll inside monitor bounds gets monitor offset applied cleanly.
        ok_scroll = ComputerCommand(
            action=ActionType.SCROLL,
            coordinates=Coordinates(x=200, y=150),
            scroll_direction=ScrollDirection.DOWN,
            scroll_amount=120,
            reasoning_summary="Scroll left monitor",
            intent_version=1,
        )
        res_ok = await controller.execute_batch(
            CommandBatch(intent_version=1, commands=[ok_scroll]),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mon_left,
            topology=uniform_topology,
        )
        assert res_ok.executed_count == 1
        assert recorded_gui == [("scroll", -120, -1720, 50)]

        # Out-of-bounds targeted scroll is rejected by CoordinateMapper via ActionValidator.
        oob_scroll = ComputerCommand(
            action=ActionType.SCROLL,
            coordinates=Coordinates(x=1920, y=150),
            scroll_direction=ScrollDirection.DOWN,
            scroll_amount=120,
            reasoning_summary="Out of bounds scroll",
            intent_version=1,
        )
        res_oob = await controller.execute_batch(
            CommandBatch(intent_version=1, commands=[oob_scroll]),
            current_intent_version=1,
            screen_dimensions=(1920, 1080),
            monitor_geometry=mon_left,
            topology=uniform_topology,
        )
        assert res_oob.rejected_count == 1
        assert res_oob.results[0].error_description == "coordinates_out_of_bounds"
    finally:
        controller.close()


def test_coordinate_mapper_image_to_screen_contracts() -> None:
    """Deterministic image -> display scaling across DPI, same-size, bounds, and aspect."""
    mapper = CoordinateMapper()
    mon_125 = MonitorGeometry(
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
    )
    topo_aware = build_topology_snapshot([mon_125], process_dpi_awareness=1)
    topo_unaware = build_topology_snapshot([mon_125], process_dpi_awareness=0)

    # 1. 1280x720 -> 1920x1080 (125% DPI aware, single deterministic transform)
    mapped = mapper.map_coordinates(
        x=675,
        y=300,
        screen_dimensions=(1920, 1080),
        image_dimensions=(1280, 720),
        monitor_geometry=mon_125,
        topology=topo_aware,
    )
    assert mapped.x == 1012 and mapped.y == 450
    assert mapped.scale_x == pytest.approx(1.5)
    assert mapped.scale_y == pytest.approx(1.5)

    # 2. Unaware process scales 1280x720 directly into logical target 1536x864 once (no double DPI)
    mapped_logical = mapper.map_coordinates(
        x=675,
        y=300,
        screen_dimensions=(1920, 1080),
        image_dimensions=(1280, 720),
        monitor_geometry=mon_125,
        topology=topo_unaware,
    )
    assert mapped_logical.x == 810 and mapped_logical.y == 360

    # 3. Same-size image (1920x1080 -> 1920x1080)
    mapped_same = mapper.map_coordinates(
        x=675,
        y=300,
        screen_dimensions=(1920, 1080),
        image_dimensions=(1920, 1080),
        monitor_geometry=mon_125,
        topology=topo_aware,
    )
    assert mapped_same.x == 675 and mapped_same.y == 300

    # 4. Boundary coordinates inside image bounds succeed, outside fail
    origin = mapper.map_coordinates(
        x=0,
        y=0,
        screen_dimensions=(1920, 1080),
        image_dimensions=(1280, 720),
        monitor_geometry=mon_125,
        topology=topo_aware,
    )
    assert origin.x == 0 and origin.y == 0

    edge = mapper.map_coordinates(
        x=1279,
        y=719,
        screen_dimensions=(1920, 1080),
        image_dimensions=(1280, 720),
        monitor_geometry=mon_125,
        topology=topo_aware,
    )
    assert 0 <= edge.x < 1920 and 0 <= edge.y < 1080

    with pytest.raises(CoordinateMappingError) as oob_exc:
        mapper.map_coordinates(
            x=1280,
            y=720,
            screen_dimensions=(1920, 1080),
            image_dimensions=(1280, 720),
            monitor_geometry=mon_125,
            topology=topo_aware,
        )
    assert oob_exc.value.reason == "coordinates_out_of_bounds"

    # 5. Different aspect ratio rejected
    with pytest.raises(CoordinateMappingError) as aspect_exc:
        mapper.map_coordinates(
            x=100,
            y=100,
            screen_dimensions=(1920, 1080),
            image_dimensions=(1280, 640),
            monitor_geometry=mon_125,
            topology=topo_aware,
        )
    assert aspect_exc.value.reason == "uncertain_coordinate_mapping"

    # 6. Invalid image dimensions rejected
    for bad_dims in ((0, 720), (-1280, 720), (1280, 0)):
        with pytest.raises(CoordinateMappingError) as invalid_exc:
            mapper.map_coordinates(
                x=10,
                y=10,
                screen_dimensions=(1920, 1080),
                image_dimensions=bad_dims,
                monitor_geometry=mon_125,
                topology=topo_aware,
            )
        assert invalid_exc.value.reason == "uncertain_coordinate_mapping"
