"""Unit tests for the local Screen Perception Engine (mocked MSS, real OpenCV)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import numpy as np
import pytest
from app.core.config import AppSettings
from app.core.events import ChangeLevel, LatestFrameBuffer
from app.monitoring.metrics import MetricsCollector
from app.perception.screen import (
    InvalidMonitorError,
    ScreenCaptureError,
    ScreenObserver,
    compute_mean_abs_diff_percent,
    convert_bgra_to_grayscale,
)


class _FakeMSS:
    """Deterministic fake MSS object for hardware-free automated tests."""

    def __init__(
        self,
        *,
        monitors: list[dict[str, int]] | None = None,
        frames: list[np.ndarray] | None = None,
        grab_error: Exception | None = None,
    ) -> None:
        self.monitors = (
            monitors
            if monitors is not None
            else [
                {"left": 0, "top": 0, "width": 3840, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 1920, "top": 0, "width": 1920, "height": 1080},
            ]
        )
        self._frames: Iterator[np.ndarray] | None = iter(frames) if frames is not None else None
        self._grab_error = grab_error
        self.closed = False
        self.grab_calls = 0

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self.grab_calls += 1
        if self._grab_error is not None:
            raise self._grab_error
        if self._frames is not None:
            try:
                return next(self._frames)
            except StopIteration:
                pass
        return np.zeros((monitor["height"], monitor["width"], 4), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


def _solid_bgra(width: int, height: int, value: int) -> np.ndarray:
    arr = np.full((height, width, 4), value, dtype=np.uint8)
    arr[:, :, 3] = 255
    return arr


@pytest.mark.unit
def test_grayscale_conversion_and_validation() -> None:
    """Verify BGRA to 2-D grayscale conversion and shape guard."""
    bgra = _solid_bgra(64, 32, 120)
    gray = convert_bgra_to_grayscale(bgra)
    assert gray.shape == (32, 64)
    assert gray.dtype == np.uint8
    assert int(gray[0, 0]) == 120

    with pytest.raises(ValueError, match="Expected 3-D BGRA/BGR"):
        convert_bgra_to_grayscale(np.zeros((32, 64), dtype=np.uint8))


@pytest.mark.unit
async def test_screen_observer_initialize_capture_and_cleanup() -> None:
    """Verify initialization, frame geometry, IDs, timestamps, and resource cleanup."""
    fake_mss = _FakeMSS()
    settings = AppSettings(_env_file=None, screen_monitor_index=1, screen_capture_fps=30)
    metrics = MetricsCollector(enabled=True)

    async with ScreenObserver(
        settings=settings,
        metrics=metrics,
        mss_factory=lambda: fake_mss,
    ) as observer:
        assert observer.is_initialized is True
        assert observer.active_monitor is not None
        assert observer.active_monitor.width == 1920
        assert observer.active_monitor.height == 1080

        first = await observer.capture_once(publish=True)
        second = await observer.capture_once(publish=True)

        assert first.frame_id == 1
        assert second.frame_id == 2
        assert first.captured_at_ns > 0
        assert second.captured_at_ns >= first.captured_at_ns
        assert first.width == 1920 and first.height == 1080
        assert first.age_ms() >= 0.0
        assert first.change_level == ChangeLevel.SIGNIFICANT
        assert len(first.image_bytes) > 0
        assert second.change_level == ChangeLevel.UNCHANGED
        assert second.is_duplicate is True
        assert second.image_bytes == b""

    assert observer.is_initialized is False
    assert fake_mss.closed is True
    assert metrics.get_counter("frames_captured") == 2
    assert metrics.get_counter("frames_unchanged") == 1


@pytest.mark.unit
async def test_change_detection_unchanged_minor_and_significant() -> None:
    """Verify observer distinguishes unchanged, minor, and significant visual changes."""
    width, height = 320, 180
    base = _solid_bgra(width, height, 20)

    # Minor change: alter a small patch so mean abs diff is well below 5.0% threshold
    minor = base.copy()
    minor[0:10, 0:10, :3] = 100

    # Significant change: flip entire frame brightness
    major = _solid_bgra(width, height, 220)

    fake_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": width, "height": height},
            {"left": 0, "top": 0, "width": width, "height": height},
        ],
        frames=[base, base.copy(), minor, major],
    )
    settings = AppSettings(
        _env_file=None,
        screen_monitor_index=1,
        screen_change_threshold=5.0,
    )
    buffer = LatestFrameBuffer()

    async with ScreenObserver(
        settings=settings,
        frame_buffer=buffer,
        mss_factory=lambda: fake_mss,
    ) as observer:
        f1 = await observer.capture_once(publish=True)
        f2 = await observer.capture_once(publish=True)
        f3 = await observer.capture_once(publish=True)
        f4 = await observer.capture_once(publish=True)

    assert f1.change_level == ChangeLevel.SIGNIFICANT
    assert f2.change_level == ChangeLevel.UNCHANGED
    assert f2.is_duplicate is True
    assert f3.change_level == ChangeLevel.MINOR
    assert 0.0 < f3.change_score < 5.0
    assert f4.change_level == ChangeLevel.SIGNIFICANT
    assert f4.change_score >= 5.0

    # Buffer holds f4 (having replaced unread f1), while f2 & f3 were filtered locally
    latest = buffer.get_nowait()
    assert latest is not None
    assert latest.frame_id == 4
    assert buffer.dropped_frames == 1
    assert buffer.total_received == 2


@pytest.mark.unit
async def test_latest_frame_wins_and_replacement_count_during_run() -> None:
    """Verify continuous run replaces unread frames without unbounded queueing."""
    width, height = 160, 90
    frames = [_solid_bgra(width, height, (i * 40) % 255) for i in range(1, 8)]
    fake_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": width, "height": height},
            {"left": 0, "top": 0, "width": width, "height": height},
        ],
        frames=frames,
    )
    settings = AppSettings(
        _env_file=None,
        screen_monitor_index=1,
        screen_capture_fps=60,
        screen_change_threshold=1.0,
    )
    buffer = LatestFrameBuffer()
    observer = ScreenObserver(
        settings=settings,
        frame_buffer=buffer,
        mss_factory=lambda: fake_mss,
    )

    stats = await observer.run(duration_seconds=0.12)
    assert stats.frames_captured >= 2
    assert stats.frames_published >= 2
    assert stats.frames_replaced == buffer.dropped_frames
    assert stats.frames_replaced >= 1
    assert stats.effective_fps > 0.0
    assert fake_mss.closed is True

    latest = buffer.get_nowait()
    assert latest is not None
    assert latest.frame_id == stats.frames_captured


@pytest.mark.unit
async def test_screen_observer_cancellation_releases_resources() -> None:
    """Verify cancelling run() task safely closes MSS and worker thread."""
    fake_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": 160, "height": 90},
            {"left": 0, "top": 0, "width": 160, "height": 90},
        ]
    )
    settings = AppSettings(_env_file=None, screen_monitor_index=1, screen_capture_fps=20)
    observer = ScreenObserver(settings=settings, mss_factory=lambda: fake_mss)

    task = asyncio.create_task(observer.run())
    await asyncio.sleep(0.06)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_mss.closed is True
    assert observer.is_initialized is False


@pytest.mark.unit
async def test_invalid_monitor_and_capture_failure_handling() -> None:
    """Verify invalid monitor indices and capture failures raise descriptive errors."""
    bad_monitor_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]
    )
    settings = AppSettings(_env_file=None, screen_monitor_index=5)
    observer = ScreenObserver(settings=settings, mss_factory=lambda: bad_monitor_mss)

    with pytest.raises(InvalidMonitorError, match="SCREEN_MONITOR_INDEX=5"):
        await observer.initialize()
    assert bad_monitor_mss.closed is True
    await observer.close()

    # Grab failure handling
    failing_mss = _FakeMSS(grab_error=RuntimeError("GDI grab error"))
    ok_settings = AppSettings(_env_file=None, screen_monitor_index=1)
    failing_observer = ScreenObserver(settings=ok_settings, mss_factory=lambda: failing_mss)
    with pytest.raises(ScreenCaptureError, match="Screen grab failed"):
        await failing_observer.capture_once()
    await failing_observer.close()
    assert failing_mss.closed is True

    # Init failure handling
    def _broken_factory() -> _FakeMSS:
        raise OSError("Display server unavailable")

    broken_observer = ScreenObserver(settings=ok_settings, mss_factory=_broken_factory)
    with pytest.raises(ScreenCaptureError, match="Failed to initialize MSS"):
        await broken_observer.initialize()
    await broken_observer.close()


@pytest.mark.unit
def test_compute_mean_abs_diff_handles_resolution_change() -> None:
    """Verify frame comparison treats resolution mismatch as 100% change."""
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((20, 20), dtype=np.uint8)
    assert compute_mean_abs_diff_percent(a, b) == 100.0


@pytest.mark.unit
async def test_malformed_and_empty_frames_raise_screen_capture_error() -> None:
    """Verify empty or malformed frames raise ScreenCaptureError cleanly."""
    bad_frames: list[np.ndarray] = [
        np.zeros((0, 0, 4), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.uint8),
    ]
    fake_mss = _FakeMSS(frames=bad_frames)
    settings = AppSettings(_env_file=None, screen_monitor_index=1)

    async with ScreenObserver(settings=settings, mss_factory=lambda: fake_mss) as observer:
        with pytest.raises(ScreenCaptureError, match="malformed frame"):
            await observer.capture_once()
        with pytest.raises(ScreenCaptureError, match="malformed frame"):
            await observer.capture_once()


@pytest.mark.unit
async def test_black_white_sudden_and_localized_changes_and_resolution_switch() -> None:
    """Verify black/white static screens, sudden jumps, tiny edits, and size shifts."""
    black = _solid_bgra(320, 180, 0)
    white = _solid_bgra(320, 180, 255)
    tiny_edit = white.copy()
    tiny_edit[0:2, 0:2, :3] = 0
    resized = _solid_bgra(640, 360, 255)

    fake_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": 320, "height": 180},
            {"left": 0, "top": 0, "width": 320, "height": 180},
        ],
        frames=[black, black.copy(), white, white.copy(), tiny_edit, resized],
    )
    settings = AppSettings(_env_file=None, screen_monitor_index=1, screen_change_threshold=2.0)

    async with ScreenObserver(settings=settings, mss_factory=lambda: fake_mss) as observer:
        f_black1 = await observer.capture_once(publish=True)
        f_black2 = await observer.capture_once(publish=True)
        f_white1 = await observer.capture_once(publish=True)
        f_white2 = await observer.capture_once(publish=True)
        f_tiny = await observer.capture_once(publish=True)
        f_resized = await observer.capture_once(publish=True)

    assert f_black1.change_level == ChangeLevel.SIGNIFICANT
    assert f_black2.change_level == ChangeLevel.UNCHANGED
    assert f_white1.change_level == ChangeLevel.SIGNIFICANT
    assert f_white1.change_score == pytest.approx(100.0)
    assert f_white2.change_level == ChangeLevel.UNCHANGED
    assert f_tiny.change_level == ChangeLevel.MINOR
    assert 0.0 < f_tiny.change_score < 2.0
    assert f_resized.change_level == ChangeLevel.SIGNIFICANT
    assert (f_resized.width, f_resized.height) == (640, 360)


@pytest.mark.unit
async def test_repeated_init_close_and_run_cycles_reset_metrics_and_cleanup() -> None:
    """Verify repeated initialize/close and run() cycles do not leak or skew metrics."""
    created: list[_FakeMSS] = []

    def _factory() -> _FakeMSS:
        inst = _FakeMSS(
            monitors=[
                {"left": 0, "top": 0, "width": 160, "height": 90},
                {"left": 0, "top": 0, "width": 160, "height": 90},
            ]
        )
        created.append(inst)
        return inst

    settings = AppSettings(_env_file=None, screen_monitor_index=1, screen_capture_fps=30)
    observer = ScreenObserver(settings=settings, mss_factory=_factory)

    stats1 = await observer.run(duration_seconds=0.06)
    stats2 = await observer.run(duration_seconds=0.06)

    assert len(created) == 2
    assert all(inst.closed for inst in created)
    assert observer.is_initialized is False
    assert stats1.frames_captured >= 1
    assert stats2.frames_captured >= 1
    # Verify per-run count matches individual run rather than inflating endlessly
    assert stats2.frames_captured <= 5


@pytest.mark.unit
async def test_concurrent_producer_and_slow_consumer_preserves_monotonic_ids() -> None:
    """Verify LatestFrameBuffer drops intermediate frames while keeping monotonic IDs."""
    width, height = 160, 90
    frames = [_solid_bgra(width, height, (i * 25) % 255) for i in range(1, 20)]
    fake_mss = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": width, "height": height},
            {"left": 0, "top": 0, "width": width, "height": height},
        ],
        frames=frames,
    )
    settings = AppSettings(
        _env_file=None,
        screen_monitor_index=1,
        screen_capture_fps=60,
        screen_change_threshold=1.0,
    )
    buffer = LatestFrameBuffer()
    observer = ScreenObserver(settings=settings, frame_buffer=buffer, mss_factory=lambda: fake_mss)

    consumed_ids: list[int] = []

    async def _slow_consumer() -> None:
        while True:
            frame = await buffer.get_latest(timeout=0.05)
            if frame is None:
                continue
            consumed_ids.append(frame.frame_id)
            await asyncio.sleep(0.04)

    consumer_task = asyncio.create_task(_slow_consumer())
    try:
        stats = await observer.run(duration_seconds=0.14)
    finally:
        consumer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer_task

    assert stats.frames_published >= 2
    assert consumed_ids == sorted(consumed_ids)
    assert len(set(consumed_ids)) == len(consumed_ids)


@pytest.mark.unit
def test_zero_threshold_does_not_publish_unchanged_zero_diff_frame() -> None:
    """Verify classify_change and should_publish_frame agree on zero-diff frames."""
    settings = AppSettings(_env_file=None, screen_change_threshold=0.0)
    observer = ScreenObserver(settings=settings)
    assert observer.classify_change(0.0) == ChangeLevel.UNCHANGED
    assert observer.should_publish_frame(0.0) is False


@pytest.mark.unit
async def test_resolution_change_updates_active_monitor_and_close_resets_baseline() -> None:
    """Resolution shift updates active_monitor/metrics and close() resets diff state."""
    from app.monitoring.metrics import MetricsCollector

    frame_small = _solid_bgra(320, 180, 90)
    frame_big = _solid_bgra(640, 360, 90)
    fake_mss_1 = _FakeMSS(
        monitors=[
            {"left": 0, "top": 0, "width": 320, "height": 180},
            {"left": 0, "top": 0, "width": 320, "height": 180},
        ],
        frames=[frame_small, frame_big],
    )
    settings = AppSettings(_env_file=None, screen_monitor_index=1)
    metrics = MetricsCollector(enabled=True)
    observer = ScreenObserver(settings=settings, metrics=metrics, mss_factory=lambda: fake_mss_1)

    await observer.initialize()
    f1 = await observer.capture_once(publish=True)
    assert f1.image_bytes != b""
    assert observer.active_monitor is not None
    assert (observer.active_monitor.width, observer.active_monitor.height) == (320, 180)

    f2 = await observer.capture_once(publish=True)
    assert (f2.width, f2.height) == (640, 360)
    assert observer.active_monitor is not None
    assert (observer.active_monitor.width, observer.active_monitor.height) == (640, 360)
    assert metrics.get_counter("screen_resolution_changes") == 1

    await observer.close()
    assert observer._prev_gray_small is None
    assert observer._prev_gray_hash is None
    assert observer._prev_frame_size is None
