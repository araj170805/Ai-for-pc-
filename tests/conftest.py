"""Shared pytest fixtures for SkyPilot AI tests (hardware and API calls mocked)."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from app.core.config import AppSettings
from PIL import Image


@pytest.fixture(autouse=True)
def _isolate_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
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
        "AUDIO_ENABLED",
        "AUDIO_DEVICE_ID",
        "AUDIO_SAMPLE_RATE",
        "AUDIO_CHANNELS",
        "AUDIO_BLOCK_DURATION_MS",
        "AUDIO_QUEUE_SIZE",
        "VAD_ENABLED",
        "VAD_BACKEND",
        "VAD_THRESHOLD",
        "VAD_MIN_SPEECH_DURATION_MS",
        "VAD_SILENCE_DURATION_MS",
        "VAD_MAX_SEGMENT_DURATION_MS",
        "VAD_PRE_ROLL_MS",
        "VAD_POST_ROLL_MS",
        "WHISPER_MODEL",
        "WHISPER_MODEL_SIZE",
        "WHISPER_DEVICE",
        "WHISPER_COMPUTE_TYPE",
        "WHISPER_LANGUAGE",
        "WHISPER_LOCAL_FILES_ONLY",
        "AI_ENABLED",
        "AI_MAX_CALLS_PER_MINUTE",
        "AI_MAX_CALLS_PER_SESSION",
        "AI_MIN_REQUEST_INTERVAL_SECONDS",
        "AI_MAX_IMAGE_DIMENSION",
        "AI_IMAGE_JPEG_QUALITY",
        "AI_REQUEST_TIMEOUT_SECONDS",
        "AI_MAX_RETRIES",
        "AI_RETRY_BASE_DELAY_SECONDS",
        "EXECUTION_ENABLED",
        "REQUIRE_ACTION_CONFIRMATION",
        "MAX_COMMAND_AGE_MS",
        "EXECUTION_PAUSE_SECONDS",
        "EXECUTION_MAX_TYPE_LENGTH",
        "EXECUTION_EMERGENCY_HOTKEY",
        "ALLOWED_ACTIONS",
        "PRIVACY_GATE_ENABLED",
        "PRIVACY_FAIL_CLOSED",
        "PRIVACY_BLOCKED_PROCESSES",
        "PRIVACY_BLOCKED_APPS",
        "PRIVACY_BLOCKED_TITLE_PATTERNS",
        "BENCHMARK_ENABLED",
        "AUDIT_LOGGING_ENABLED",
        "AUDIT_LOG_PATH",
        "AUDIT_LOG_MAX_BYTES",
        "AUDIT_LOG_BACKUP_COUNT",
        "CONFIRMATION_TIMEOUT_SECONDS",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "skypilot_audit_test.jsonl"))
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
