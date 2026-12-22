"""Shared pytest fixtures for SkyPilot AI tests (hardware and API calls mocked)."""

from __future__ import annotations

import io
from collections.abc import Iterator

import pytest
from app.core.config import AppSettings
from PIL import Image


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Clear SkyPilot environment variables so host `.env` or shell state cannot leak."""
    keys = (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "APP_ENV",
        "LOG_LEVEL",
        "SCREEN_MONITOR_INDEX",
        "SCREEN_CAPTURE_FPS",
        "SCREEN_CHANGE_THRESHOLD",
        "FRAME_MAX_AGE_MS",
        "AUDIO_SAMPLE_RATE",
        "AUDIO_CHANNELS",
        "WHISPER_MODEL",
        "WHISPER_DEVICE",
        "WHISPER_COMPUTE_TYPE",
        "AI_ENABLED",
        "AI_MAX_CALLS_PER_MINUTE",
        "AI_MAX_CALLS_PER_SESSION",
        "AI_MIN_REQUEST_INTERVAL_SECONDS",
        "AI_MAX_IMAGE_DIMENSION",
        "AI_IMAGE_JPEG_QUALITY",
        "AI_REQUEST_TIMEOUT_SECONDS",
        "EXECUTION_ENABLED",
        "REQUIRE_ACTION_CONFIRMATION",
        "MAX_COMMAND_AGE_MS",
        "ALLOWED_ACTIONS",
        "BENCHMARK_ENABLED",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture
def safe_default_settings() -> AppSettings:
    """Return default settings with AI and desktop execution safely disabled."""
    return AppSettings(_env_file=None)


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Generate a small in-memory PNG image without touching screen hardware."""
    image = Image.new("RGB", (2000, 1000), color=(24, 96, 180))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
