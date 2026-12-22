"""Opt-in Windows microphone hardware smoke test for AudioObserver.

Skipped by default during automated pytest runs. Never records or saves user
speech to disk and never invokes Whisper model downloads or cloud APIs.

Run manually with:
    $env:SKYPILOT_RUN_HARDWARE_TESTS="1"
    .venv\\Scripts\\python.exe -m pytest tests/integration/test_audio_hardware_smoke.py -s
"""

from __future__ import annotations

import os

import pytest
from app.core.config import AppSettings
from app.perception.audio import AudioObserver, list_input_devices

_HARDWARE_ENABLED = os.environ.get("SKYPILOT_RUN_HARDWARE_TESTS", "").strip() == "1"


@pytest.mark.hardware
@pytest.mark.integration
@pytest.mark.skipif(
    not _HARDWARE_ENABLED,
    reason="Hardware smoke test is opt-in (set SKYPILOT_RUN_HARDWARE_TESTS=1).",
)
async def test_windows_microphone_capture_smoke() -> None:
    """Verify local input device discovery, short mic capture, and clean shutdown."""
    devices = list_input_devices()
    assert len(devices) >= 1

    settings = AppSettings(
        _env_file=None,
        audio_enabled=True,
        audio_sample_rate=16000,
        audio_channels=1,
        audio_block_duration_ms=32,
        vad_enabled=False,
    )
    observer = AudioObserver(settings=settings)
    await observer.initialize()
    try:
        assert observer.is_active is True
        assert observer.microphone_status == "active"
        frame = await observer.audio_buffer.get(timeout=1.0)
        assert frame is not None
        assert frame.sample_rate == 16000
        assert frame.channels == 1
        assert frame.samples.ndim == 1
        assert frame.samples.size > 0
    finally:
        await observer.close()

    assert observer.is_active is False
    assert observer.microphone_status == "disabled"
