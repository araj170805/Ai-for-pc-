"""Persistent, secret-redacting rotating local audit log for SkyPilot AI."""

from __future__ import annotations

import contextlib
import json
import logging
import logging.handlers
import threading
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.monitoring.logger import redact_text


class AuditLogger:
    """Thread-safe rotating JSON-lines audit logger that never exposes secrets or text payloads."""

    def __init__(
        self,
        *,
        log_path: str | Path = "artifacts/skypilot_audit.jsonl",
        session_id: str | None = None,
        max_bytes: int = 1_048_576,
        backup_count: int = 3,
        enabled: bool = True,
        secrets: Iterable[str] = (),
    ) -> None:
        self.enabled = enabled
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.log_path = Path(log_path)
        self.max_bytes = max(4096, max_bytes)
        self.backup_count = max(1, backup_count)
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)
        self._lock = threading.Lock()
        self._write_errors = 0
        self._records_written = 0
        self._handler: logging.handlers.RotatingFileHandler | None = None

    @property
    def write_errors(self) -> int:
        """Number of audit write errors safely suppressed without crashing execution."""
        with self._lock:
            return self._write_errors

    @property
    def records_written(self) -> int:
        """Count of audit records successfully written during this session."""
        with self._lock:
            return self._records_written

    def _ensure_handler(self) -> logging.handlers.RotatingFileHandler:
        if self._handler is not None:
            return self._handler
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            filename=str(self.log_path),
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding="utf-8",
            delay=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._handler = handler
        return handler

    def _sanitize_value(self, value: object) -> object:
        if isinstance(value, str):
            return redact_text(value, secrets=self._secrets)
        if isinstance(value, dict):
            cleaned: dict[str, object] = {}
            for k, v in value.items():
                key_lower = str(k).lower()
                if key_lower in (
                    "text",
                    "typed_text",
                    "raw_audio",
                    "image_bytes",
                    "screenshot",
                    "window_title",
                    "api_key",
                    "gemini_api_key",
                    "password",
                    "token_secret",
                ):
                    cleaned[str(k)] = "<omitted>"
                else:
                    cleaned[str(k)] = self._sanitize_value(v)
            return cleaned
        if isinstance(value, (list, tuple)):
            return [self._sanitize_value(item) for item in value]
        return value

    def record(
        self,
        event_type: str,
        *,
        intent_version: int | None = None,
        command_id: str | None = None,
        action: str | None = None,
        lifecycle_state: str | None = None,
        approved: bool | None = None,
        reason: str | None = None,
        emergency_stop: bool | None = None,
        worker_completed: bool | None = None,
        outcome_verified: bool | None = None,
        partial_execution: bool | None = None,
        uncertain: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Append one redacted JSONL audit event synchronously under lock without raising."""
        if not self.enabled:
            return False

        payload: dict[str, object] = {
            "timestamp_utc": datetime.now(tz=UTC).isoformat(),
            "timestamp_monotonic": round(time.perf_counter(), 6),
            "session_id": self.session_id,
            "event_type": self._sanitize_value(event_type),
        }
        optional_fields: dict[str, object] = {
            "intent_version": intent_version,
            "command_id": command_id,
            "action": action,
            "lifecycle_state": lifecycle_state,
            "approved": approved,
            "reason": self._sanitize_value(reason) if reason is not None else None,
            "emergency_stop": emergency_stop,
            "worker_completed": worker_completed,
            "outcome_verified": outcome_verified,
            "partial_execution": partial_execution,
            "uncertain": uncertain,
        }
        for key, val in optional_fields.items():
            if val is not None:
                payload[key] = val
        if details:
            payload["details"] = self._sanitize_value(details)

        try:
            line = redact_text(json.dumps(payload, default=str), secrets=self._secrets)
            record = logging.LogRecord(
                name="skypilot.audit",
                level=logging.INFO,
                pathname="",
                lineno=0,
                msg=line,
                args=(),
                exc_info=None,
            )
            with self._lock:
                handler = self._ensure_handler()
                handler.emit(record)
                self._records_written += 1
            return True
        except Exception:
            with self._lock:
                self._write_errors += 1
            return False

    def close(self) -> None:
        """Flush and close the underlying rotating file handler cleanly."""
        with self._lock:
            handler = self._handler
            self._handler = None
        if handler is not None:
            with contextlib.suppress(Exception):
                handler.flush()
            with contextlib.suppress(Exception):
                handler.close()
