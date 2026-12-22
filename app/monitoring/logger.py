"""Structured logging configuration and secret redaction utilities."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime

REDACTED_PLACEHOLDER = "***REDACTED***"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google / Gemini API keys commonly start with AIza followed by 20+ URL-safe chars.
    re.compile(r"AIza[0-9A-Za-z\-_]{16,}"),
    # Key=value or Bearer token pairs in log strings or exception messages.
    re.compile(r"(?i)(gemini_api_key|api_key|apikey|authorization|bearer)\s*[:=]\s*([^\s,;\"']+)"),
)


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask known secrets and common credential patterns from a text string."""
    if not text:
        return text

    sanitized = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            sanitized = sanitized.replace(secret, REDACTED_PLACEHOLDER)

    sanitized = _SECRET_PATTERNS[0].sub(REDACTED_PLACEHOLDER, sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(
        lambda match: f"{match.group(1)}={REDACTED_PLACEHOLDER}",
        sanitized,
    )
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips registered secrets and API key patterns."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)

    def add_secret(self, secret: str) -> None:
        """Register an additional secret value to redact from future log records."""
        if secret and secret not in self._secrets:
            self._secrets = (*self._secrets, secret)

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact message text and formatting arguments in place before emission."""
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg, self._secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(arg, self._secrets) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    key: redact_text(val, self._secrets) if isinstance(val, str) else val
                    for key, val in record.args.items()
                }
        return True


class JsonFormatter(logging.Formatter):
    """Emit structured JSON log lines with UTC timestamps and optional context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for attr in ("loop", "intent_version", "latency_ms", "action"):
            value = getattr(record, attr, None)
            if value is not None:
                payload[attr] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(
    level: str = "INFO",
    *,
    json_format: bool = False,
    secrets: Iterable[str] = (),
    logger_name: str = "skypilot",
) -> logging.Logger:
    """Configure and return the application logger with secret redaction enabled."""
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported log level: {level!r}")

    logger.setLevel(numeric_level)
    logger.propagate = False

    # Replace existing handlers cleanly so repeated calls remain idempotent.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = logging.StreamHandler()
    handler.setLevel(numeric_level)
    handler.addFilter(SecretRedactingFilter(secrets=secrets))

    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    logger.addHandler(handler)
    return logger
