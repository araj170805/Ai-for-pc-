"""Unit tests covering configuration loading, missing env vars, and invalid values."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.config import ActionType, AppEnv, ConfigurationError, LogLevel, load_settings


@pytest.mark.unit
def test_default_settings_disable_ai_and_execution(tmp_path: Path) -> None:
    """Verify safe-by-default flags when no .env file is present."""
    settings = load_settings(env_file=tmp_path / "missing.env")
    assert settings.ai_enabled is False
    assert settings.execution_enabled is False
    assert settings.require_action_confirmation is True
    assert settings.app_env == AppEnv.DEVELOPMENT
    assert settings.log_level == LogLevel.INFO
    assert ActionType.CLICK in settings.allowed_actions


@pytest.mark.unit
def test_load_settings_from_env_file(tmp_path: Path) -> None:
    """Verify loading valid overrides from a temporary .env file."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "APP_ENV=test",
                "LOG_LEVEL=debug",
                "SCREEN_CAPTURE_FPS=15",
                "ALLOWED_ACTIONS=click,scroll",
                "AI_ENABLED=false",
                "EXECUTION_ENABLED=false",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_file=env_path)
    assert settings.app_env == AppEnv.TEST
    assert settings.log_level == LogLevel.DEBUG
    assert settings.screen_capture_fps == 15
    assert settings.allowed_actions == (ActionType.CLICK, ActionType.SCROLL)


@pytest.mark.unit
def test_missing_required_env_vars_raises_configuration_error(tmp_path: Path) -> None:
    """Verify explicit missing-variable check reports only variable names."""
    empty_env = tmp_path / ".env"
    empty_env.write_text("APP_ENV=development\n", encoding="utf-8")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(
            env_file=empty_env,
            require_env_vars=("GEMINI_API_KEY", "GEMINI_MODEL"),
        )

    message = str(exc_info.value)
    assert "GEMINI_API_KEY" in message
    assert "GEMINI_MODEL" in message


@pytest.mark.unit
def test_ai_enabled_requires_non_placeholder_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AI_ENABLED=true fails cleanly without real key and model."""
    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "your_api_key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-placeholder")

    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)


@pytest.mark.unit
def test_ai_enabled_without_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AI_ENABLED=true requires GEMINI_MODEL to be non-empty."""
    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestDummyKey1234567890")
    monkeypatch.setenv("GEMINI_MODEL", "")

    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("SCREEN_CAPTURE_FPS", "0"),
        ("SCREEN_CAPTURE_FPS", "120"),
        ("LOG_LEVEL", "VERBOSE"),
        ("ALLOWED_ACTIONS", "click,run_shell"),
        ("ALLOWED_ACTIONS", ""),
        ("AI_IMAGE_JPEG_QUALITY", "105"),
        ("MAX_COMMAND_AGE_MS", "10"),
        ("AUDIO_CHANNELS", "5"),
    ],
)
def test_invalid_environment_values_rejected(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    env_val: str,
) -> None:
    """Verify out-of-range or unsafe environment values fail validation."""
    monkeypatch.setenv(env_key, env_val)
    with pytest.raises(ConfigurationError):
        load_settings(env_file=None)
