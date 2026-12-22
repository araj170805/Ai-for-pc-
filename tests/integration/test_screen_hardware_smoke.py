"""Manual Windows hardware smoke test for ScreenObserver.

Skipped by default during automated pytest runs so CI/headless environments stay
hardware-independent. Run manually on Windows 11 with:

    $env:SKYPILOT_RUN_HARDWARE_TESTS="1"
    .venv\\Scripts\\python.exe -m pytest -m hardware -s
"""

from __future__ import annotations

import os

import pytest
from app.core.config import AppSettings
from app.core.events import LatestFrameBuffer
from app.monitoring.metrics import MetricsCollector
from app.perception.screen import ScreenObserver

_HARDWARE_ENABLED = os.environ.get("SKYPILOT_RUN_HARDWARE_TESTS", "").strip() == "1"


@pytest.mark.hardware
@pytest.mark.integration
@pytest.mark.skipif(
    not _HARDWARE_ENABLED,
    reason="Hardware smoke test is opt-in (set SKYPILOT_RUN_HARDWARE_TESTS=1).",
)
async def test_windows_desktop_screen_capture_smoke() -> None:
    """Capture real Windows desktop frames briefly without saving files or calling AI."""
    settings = AppSettings(
        _env_file=None,
        screen_monitor_index=1,
        screen_capture_fps=10,
        screen_change_threshold=2.0,
    )
    metrics = MetricsCollector(enabled=True)
    buffer = LatestFrameBuffer()
    observer = ScreenObserver(settings=settings, metrics=metrics, frame_buffer=buffer)

    stats = await observer.run(duration_seconds=0.5)
    assert observer.is_initialized is False
    assert stats.frames_captured >= 1
    assert observer.latest_frame is not None
    assert observer.latest_frame.width > 0
    assert observer.latest_frame.height > 0
    assert stats.avg_capture_latency_ms >= 0.0
