"""Unit tests for persistent secret-redacting rotating AuditLogger."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from app.monitoring.audit import AuditLogger


@pytest.mark.unit
def test_audit_logger_redacts_secrets_and_omits_sensitive_payloads(tmp_path: Path) -> None:
    """Audit logs must mask API keys and never store typed text, raw audio, or window titles."""
    secret = "AIzaSyAuditSecretMustNotLeak123456789"
    log_file = tmp_path / "audit.jsonl"
    audit = AuditLogger(
        log_path=log_file,
        session_id="sess-redact-1",
        secrets=(secret,),
    )
    try:
        assert audit.record(
            "execution_proposed",
            intent_version=2,
            command_id="cmd-1",
            action="type",
            lifecycle_state="PROPOSED",
            approved=True,
            reason=f"Using key {secret} bearer topsecret",
            details={
                "text": "MySuperSecretPassword!",
                "window_title": "1Password Vault",
                "raw_audio": "pcm-bytes",
                "text_len": 22,
            },
        )
    finally:
        audit.close()

    raw = log_file.read_text(encoding="utf-8")
    assert secret not in raw
    assert "MySuperSecretPassword!" not in raw
    assert "1Password Vault" not in raw
    assert "pcm-bytes" not in raw
    assert "***REDACTED***" in raw

    entry = json.loads(raw.strip())
    assert entry["session_id"] == "sess-redact-1"
    assert entry["intent_version"] == 2
    assert entry["action"] == "type"
    assert entry["lifecycle_state"] == "PROPOSED"
    assert entry["details"]["text"] == "<omitted>"
    assert entry["details"]["window_title"] == "<omitted>"
    assert entry["details"]["raw_audio"] == "<omitted>"
    assert entry["details"]["text_len"] == 22


@pytest.mark.unit
def test_audit_logger_rotates_files_and_handles_concurrent_writes(tmp_path: Path) -> None:
    """Verify RotatingFileHandler rollover and thread-safe concurrent JSONL emission."""
    log_file = tmp_path / "rotate.jsonl"
    audit = AuditLogger(
        log_path=log_file,
        max_bytes=4096,
        backup_count=2,
    )

    def _worker(tid: int) -> None:
        for idx in range(30):
            audit.record(
                "execution_completed",
                intent_version=idx + 1,
                command_id=f"t{tid}-{idx}",
                action="click",
                lifecycle_state="COMPLETED",
                details={"padding": "x" * 120},
            )

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    audit.close()

    assert audit.records_written == 120
    assert audit.write_errors == 0
    assert log_file.exists()
    assert (tmp_path / "rotate.jsonl.1").exists()

    # Every line across active log and rotated backups must be valid JSON.
    for path in sorted(tmp_path.glob("rotate.jsonl*")):
        for line in path.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            assert obj["event_type"] == "execution_completed"


@pytest.mark.unit
def test_audit_logger_io_failure_never_raises(tmp_path: Path) -> None:
    """Audit logging failures must increment write_errors without crashing execution."""
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("occupied", encoding="utf-8")
    audit = AuditLogger(log_path=blocker_file / "audit.jsonl")

    ok = audit.record("execution_started", intent_version=1, action="click")
    assert ok is False
    assert audit.write_errors == 1
    audit.close()
