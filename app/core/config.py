"""Validated environment configuration and credential-safe settings loading."""

from __future__ import annotations

import os
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from dotenv import dotenv_values
from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.monitoring.logger import REDACTED_PLACEHOLDER, redact_text

_PLACEHOLDER_VALUES = frozenset(
    {
        "your_api_key",
        "your-api-key",
        "replace_me",
        "changeme",
        "none",
        "null",
    }
)


class ConfigurationError(Exception):
    """Raised when application configuration or required environment checks fail."""


class AppEnv(StrEnum):
    """Supported runtime environment modes."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class LogLevel(StrEnum):
    """Supported logging verbosity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ActionType(StrEnum):
    """Explicit allowlist of supported desktop automation actions."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    TYPE = "type"
    PRESS_KEY = "press_key"
    SCROLL = "scroll"
    WAIT = "wait"
    LAUNCH_APP = "launch_app"


class WhisperDevice(StrEnum):
    """Supported inference devices for local faster-whisper transcription."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class WhisperComputeType(StrEnum):
    """Supported numeric precision modes for local faster-whisper transcription."""

    AUTO = "auto"
    INT8 = "int8"
    FLOAT16 = "float16"
    FLOAT32 = "float32"


class VadBackend(StrEnum):
    """Supported local Voice Activity Detection backends."""

    AUTO = "auto"
    SILERO = "silero"
    WEBRTC = "webrtc"


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="", validation_alias="GEMINI_MODEL")

    # Application
    app_env: AppEnv = Field(default=AppEnv.DEVELOPMENT, validation_alias="APP_ENV")
    log_level: LogLevel = Field(default=LogLevel.INFO, validation_alias="LOG_LEVEL")

    # Screen capture
    screen_monitor_index: int = Field(
        default=1,
        ge=0,
        le=16,
        validation_alias="SCREEN_MONITOR_INDEX",
    )
    screen_capture_fps: int = Field(
        default=10,
        ge=1,
        le=60,
        validation_alias="SCREEN_CAPTURE_FPS",
    )
    screen_change_threshold: float = Field(
        default=2.0,
        ge=0.0,
        le=100.0,
        validation_alias="SCREEN_CHANGE_THRESHOLD",
    )
    frame_max_age_ms: int = Field(
        default=1500,
        ge=50,
        le=60000,
        validation_alias="FRAME_MAX_AGE_MS",
    )

    # Voice (microphone capture disabled by default; CPU fallback required)
    audio_enabled: bool = Field(default=False, validation_alias="AUDIO_ENABLED")
    audio_device_id: int | str | None = Field(default=None, validation_alias="AUDIO_DEVICE_ID")
    audio_sample_rate: int = Field(
        default=16000,
        ge=8000,
        le=48000,
        validation_alias="AUDIO_SAMPLE_RATE",
    )
    audio_channels: int = Field(
        default=1,
        ge=1,
        le=2,
        validation_alias="AUDIO_CHANNELS",
    )
    audio_block_duration_ms: int = Field(
        default=32,
        ge=10,
        le=500,
        validation_alias="AUDIO_BLOCK_DURATION_MS",
    )
    audio_queue_size: int = Field(
        default=128,
        ge=4,
        le=2048,
        validation_alias="AUDIO_QUEUE_SIZE",
    )
    vad_enabled: bool = Field(default=True, validation_alias="VAD_ENABLED")
    vad_backend: VadBackend = Field(default=VadBackend.AUTO, validation_alias="VAD_BACKEND")
    vad_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        validation_alias="VAD_THRESHOLD",
    )
    vad_min_speech_duration_ms: int = Field(
        default=250,
        ge=50,
        le=5000,
        validation_alias="VAD_MIN_SPEECH_DURATION_MS",
    )
    vad_silence_duration_ms: int = Field(
        default=600,
        ge=100,
        le=10000,
        validation_alias="VAD_SILENCE_DURATION_MS",
    )
    vad_max_segment_duration_ms: int = Field(
        default=15000,
        ge=1000,
        le=60000,
        validation_alias="VAD_MAX_SEGMENT_DURATION_MS",
    )
    vad_pre_roll_ms: int = Field(
        default=300,
        ge=0,
        le=2000,
        validation_alias="VAD_PRE_ROLL_MS",
    )
    vad_post_roll_ms: int = Field(
        default=150,
        ge=0,
        le=2000,
        validation_alias="VAD_POST_ROLL_MS",
    )
    whisper_model: str = Field(
        default="base",
        min_length=1,
        validation_alias=AliasChoices("WHISPER_MODEL", "WHISPER_MODEL_SIZE"),
    )
    whisper_device: WhisperDevice = Field(
        default=WhisperDevice.AUTO,
        validation_alias="WHISPER_DEVICE",
    )
    whisper_compute_type: WhisperComputeType = Field(
        default=WhisperComputeType.AUTO,
        validation_alias="WHISPER_COMPUTE_TYPE",
    )
    whisper_language: str | None = Field(default=None, validation_alias="WHISPER_LANGUAGE")
    whisper_local_files_only: bool = Field(
        default=False,
        validation_alias="WHISPER_LOCAL_FILES_ONLY",
    )

    # AI cost controls
    ai_enabled: bool = Field(default=False, validation_alias="AI_ENABLED")
    ai_max_calls_per_minute: int = Field(
        default=6,
        ge=1,
        le=120,
        validation_alias="AI_MAX_CALLS_PER_MINUTE",
    )
    ai_max_calls_per_session: int = Field(
        default=50,
        ge=1,
        le=10000,
        validation_alias="AI_MAX_CALLS_PER_SESSION",
    )
    ai_min_request_interval_seconds: float = Field(
        default=2.0,
        ge=0.0,
        le=300.0,
        validation_alias="AI_MIN_REQUEST_INTERVAL_SECONDS",
    )
    ai_max_image_dimension: int = Field(
        default=1280,
        ge=64,
        le=4096,
        validation_alias="AI_MAX_IMAGE_DIMENSION",
    )
    ai_image_jpeg_quality: int = Field(
        default=65,
        ge=1,
        le=100,
        validation_alias="AI_IMAGE_JPEG_QUALITY",
    )
    ai_request_timeout_seconds: float = Field(
        default=15.0,
        gt=0.0,
        le=120.0,
        validation_alias="AI_REQUEST_TIMEOUT_SECONDS",
    )
    ai_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        validation_alias="AI_MAX_RETRIES",
    )
    ai_retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        le=30.0,
        validation_alias="AI_RETRY_BASE_DELAY_SECONDS",
    )

    # Execution safety
    execution_enabled: bool = Field(default=False, validation_alias="EXECUTION_ENABLED")
    require_action_confirmation: bool = Field(
        default=True,
        validation_alias="REQUIRE_ACTION_CONFIRMATION",
    )
    max_command_age_ms: int = Field(
        default=1500,
        ge=50,
        le=60000,
        validation_alias="MAX_COMMAND_AGE_MS",
    )
    execution_pause_seconds: float = Field(
        default=0.05,
        ge=0.0,
        le=2.0,
        validation_alias="EXECUTION_PAUSE_SECONDS",
    )
    execution_max_type_length: int = Field(
        default=500,
        ge=1,
        le=500,
        validation_alias="EXECUTION_MAX_TYPE_LENGTH",
    )
    confirmation_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        validation_alias="CONFIRMATION_TIMEOUT_SECONDS",
    )
    execution_emergency_hotkey: str = Field(
        default="ctrl+alt+shift+escape",
        min_length=1,
        max_length=64,
        validation_alias="EXECUTION_EMERGENCY_HOTKEY",
    )
    execution_batch_timeout_seconds: float = Field(
        default=30.0,
        gt=0.5,
        le=120.0,
        validation_alias="EXECUTION_BATCH_TIMEOUT_SECONDS",
    )
    allowed_actions: Annotated[tuple[ActionType, ...], NoDecode] = Field(
        default=(
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.TYPE,
            ActionType.PRESS_KEY,
            ActionType.SCROLL,
            ActionType.WAIT,
            ActionType.LAUNCH_APP,
        ),
        validation_alias="ALLOWED_ACTIONS",
    )

    # Privacy protection
    privacy_gate_enabled: bool = Field(default=True, validation_alias="PRIVACY_GATE_ENABLED")
    privacy_fail_closed: bool = Field(default=True, validation_alias="PRIVACY_FAIL_CLOSED")
    privacy_blocked_processes: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        validation_alias="PRIVACY_BLOCKED_PROCESSES",
    )
    privacy_blocked_apps: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        validation_alias="PRIVACY_BLOCKED_APPS",
    )
    privacy_blocked_title_patterns: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        validation_alias="PRIVACY_BLOCKED_TITLE_PATTERNS",
    )

    # Benchmarking & audit logging
    benchmark_enabled: bool = Field(default=True, validation_alias="BENCHMARK_ENABLED")
    audit_logging_enabled: bool = Field(default=True, validation_alias="AUDIT_LOGGING_ENABLED")
    audit_log_path: str = Field(
        default="artifacts/skypilot_audit.jsonl",
        min_length=1,
        validation_alias="AUDIT_LOG_PATH",
    )
    audit_log_max_bytes: int = Field(
        default=1_048_576,
        ge=4096,
        le=50_000_000,
        validation_alias="AUDIT_LOG_MAX_BYTES",
    )
    audit_log_backup_count: int = Field(
        default=3,
        ge=1,
        le=20,
        validation_alias="AUDIT_LOG_BACKUP_COUNT",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "app_env", "whisper_device", "whisper_compute_type", "vad_backend", mode="before"
    )
    @classmethod
    def _normalize_lowercase_enums(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("gemini_model", "whisper_model", mode="before")
    @classmethod
    def _strip_strings(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("whisper_language", mode="before")
    @classmethod
    def _blank_optional_str_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip().lower()
            return stripped or None
        return value

    @field_validator("audio_device_id", mode="before")
    @classmethod
    def _parse_audio_device_id(cls, value: object) -> int | str | None:
        if value is None:
            return None
        if isinstance(value, int):
            if value < 0:
                raise ValueError("AUDIO_DEVICE_ID must be non-negative when specified as an index.")
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if stripped.lstrip("-").isdigit():
                idx = int(stripped)
                if idx < 0:
                    raise ValueError(
                        "AUDIO_DEVICE_ID must be non-negative when specified as an index."
                    )
                return idx
            return stripped
        raise ValueError("AUDIO_DEVICE_ID must be an integer index, device name, or empty.")

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _blank_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "privacy_blocked_processes",
        "privacy_blocked_apps",
        "privacy_blocked_title_patterns",
        mode="before",
    )
    @classmethod
    def _parse_csv_tuple(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        if isinstance(value, (list, tuple, set)):
            return tuple(str(item).strip() for item in value if str(item).strip())
        raise ValueError("Privacy list setting must be a comma-separated string or sequence.")

    @field_validator("allowed_actions", mode="before")
    @classmethod
    def _parse_allowed_actions(cls, value: object) -> tuple[ActionType, ...]:
        if isinstance(value, str):
            raw_items: list[str | ActionType] = [
                item.strip() for item in value.split(",") if item.strip()
            ]
        elif isinstance(value, (list, tuple, set)):
            raw_items = [
                item if isinstance(item, ActionType) else str(item).strip()
                for item in value
                if isinstance(item, ActionType) or str(item).strip()
            ]
        else:
            raise ValueError("ALLOWED_ACTIONS must be a comma-separated string or sequence.")

        if not raw_items:
            raise ValueError("ALLOWED_ACTIONS must include at least one valid action.")

        parsed: list[ActionType] = []
        for item in raw_items:
            action = item if isinstance(item, ActionType) else ActionType(item)
            if action not in parsed:
                parsed.append(action)
        return tuple(parsed)

    @model_validator(mode="after")
    def _validate_ai_requirements(self) -> AppSettings:
        if self.ai_enabled:
            raw_key = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
            if not raw_key or raw_key.lower() in _PLACEHOLDER_VALUES:
                raise ValueError(
                    "GEMINI_API_KEY is required and cannot be a placeholder when AI_ENABLED=true."
                )
            if not self.gemini_model:
                raise ValueError("GEMINI_MODEL is required when AI_ENABLED=true.")
        return self

    def get_gemini_api_key_value(self) -> str | None:
        """Return the raw API key only for authenticated client construction."""
        if self.gemini_api_key is None:
            return None
        value = self.gemini_api_key.get_secret_value().strip()
        return value or None

    def secret_values(self) -> tuple[str, ...]:
        """Return active secret strings for log/exception redaction filters."""
        key = self.get_gemini_api_key_value()
        return (key,) if key else ()

    def safe_summary(self) -> dict[str, object]:
        """Return a credential-safe configuration dictionary suitable for logging."""
        has_key = self.get_gemini_api_key_value() is not None
        return {
            "app_env": self.app_env.value,
            "log_level": self.log_level.value,
            "gemini_api_key": REDACTED_PLACEHOLDER if has_key else "<unset>",
            "gemini_model": self.gemini_model or "<unset>",
            "ai_enabled": self.ai_enabled,
            "ai_max_calls_per_minute": self.ai_max_calls_per_minute,
            "ai_max_calls_per_session": self.ai_max_calls_per_session,
            "ai_min_request_interval_seconds": self.ai_min_request_interval_seconds,
            "ai_max_image_dimension": self.ai_max_image_dimension,
            "ai_image_jpeg_quality": self.ai_image_jpeg_quality,
            "ai_request_timeout_seconds": self.ai_request_timeout_seconds,
            "ai_max_retries": self.ai_max_retries,
            "ai_retry_base_delay_seconds": self.ai_retry_base_delay_seconds,
            "execution_enabled": self.execution_enabled,
            "require_action_confirmation": self.require_action_confirmation,
            "max_command_age_ms": self.max_command_age_ms,
            "execution_pause_seconds": self.execution_pause_seconds,
            "execution_max_type_length": self.execution_max_type_length,
            "confirmation_timeout_seconds": self.confirmation_timeout_seconds,
            "execution_emergency_hotkey": self.execution_emergency_hotkey,
            "privacy_gate_enabled": self.privacy_gate_enabled,
            "privacy_fail_closed": self.privacy_fail_closed,
            "privacy_blocked_processes_count": len(self.privacy_blocked_processes),
            "privacy_blocked_apps_count": len(self.privacy_blocked_apps),
            "privacy_blocked_title_patterns_count": len(self.privacy_blocked_title_patterns),
            "allowed_actions": [action.value for action in self.allowed_actions],
            "screen_monitor_index": self.screen_monitor_index,
            "screen_capture_fps": self.screen_capture_fps,
            "screen_change_threshold": self.screen_change_threshold,
            "frame_max_age_ms": self.frame_max_age_ms,
            "whisper_model": self.whisper_model,
            "whisper_device": self.whisper_device.value,
            "whisper_compute_type": self.whisper_compute_type.value,
            "whisper_language": self.whisper_language or "auto",
            "whisper_local_files_only": self.whisper_local_files_only,
            "audio_enabled": self.audio_enabled,
            "audio_device_id": self.audio_device_id,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_channels": self.audio_channels,
            "audio_block_duration_ms": self.audio_block_duration_ms,
            "audio_queue_size": self.audio_queue_size,
            "vad_enabled": self.vad_enabled,
            "vad_backend": self.vad_backend.value,
            "vad_threshold": self.vad_threshold,
            "vad_min_speech_duration_ms": self.vad_min_speech_duration_ms,
            "vad_silence_duration_ms": self.vad_silence_duration_ms,
            "vad_max_segment_duration_ms": self.vad_max_segment_duration_ms,
            "benchmark_enabled": self.benchmark_enabled,
            "audit_logging_enabled": self.audit_logging_enabled,
            "audit_log_path": self.audit_log_path,
        }


def validate_required_env_vars(
    required_vars: Iterable[str],
    *,
    env_file: Path | str | None = ".env",
) -> None:
    """Verify that specified environment variables are present and non-empty."""
    file_values: dict[str, str | None] = {}
    if env_file is not None and Path(env_file).is_file():
        file_values = dotenv_values(env_file)

    missing: list[str] = []
    for var_name in required_vars:
        env_val = os.environ.get(var_name)
        file_val = file_values.get(var_name)
        effective = env_val if env_val is not None else file_val
        if effective is None or not str(effective).strip():
            missing.append(var_name)

    if missing:
        raise ConfigurationError(
            "Missing required environment variable(s): " + ", ".join(sorted(missing))
        )


def load_settings(
    env_file: Path | str | None = ".env",
    *,
    require_env_vars: Iterable[str] = (),
) -> AppSettings:
    """Load and validate application settings without exposing credentials in errors."""
    if require_env_vars:
        validate_required_env_vars(require_env_vars, env_file=env_file)

    resolved_env_file = str(env_file) if env_file is not None and Path(env_file).is_file() else None
    try:
        return AppSettings(_env_file=resolved_env_file)
    except ValidationError as exc:
        raw_secret = os.environ.get("GEMINI_API_KEY", "")
        secrets = (raw_secret,) if raw_secret else ()
        sanitized = redact_text(str(exc), secrets=secrets)
        raise ConfigurationError(f"Invalid application configuration:\n{sanitized}") from None
