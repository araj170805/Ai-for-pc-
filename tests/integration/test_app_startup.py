"""Integration tests for CLI entrypoint and end-to-end foundation wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from main import main


@pytest.mark.integration
def test_cli_check_config_outputs_redacted_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `main.py --check-config` loads .env and redacts GEMINI_API_KEY."""
    secret = "AIzaSyIntegrationTestKey1234567890"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GEMINI_API_KEY={secret}\nAI_ENABLED=false\nEXECUTION_ENABLED=false\n",
        encoding="utf-8",
    )

    exit_code = main(["--env-file", str(env_file), "--check-config"])
    assert exit_code == 0

    captured = capsys.readouterr()
    assert secret not in captured.out
    payload = json.loads(captured.out)
    assert payload["gemini_api_key"] == "***REDACTED***"
    assert payload["ai_enabled"] is False
    assert payload["execution_enabled"] is False


@pytest.mark.integration
def test_cli_dry_run_initializes_cleanly_without_api_calls(tmp_path: Path) -> None:
    """Verify `main.py` completes dry-run foundation initialization with exit code 0."""
    env_file = tmp_path / ".env"
    env_file.write_text("AI_ENABLED=false\nEXECUTION_ENABLED=false\n", encoding="utf-8")

    exit_code = main(["--env-file", str(env_file), "--json-logs"])
    assert exit_code == 0
