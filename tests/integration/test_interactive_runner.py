"""Integration tests for the unified --interactive CLI runner and safety confirmations."""

from __future__ import annotations

import asyncio

import main as cli_main
import pytest
from app.core.config import ActionType, AppSettings, ConfigurationError
from app.execution.coordinates import (
    MonitorGeometry,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
)
from app.intelligence.commands import ComputerCommand, Coordinates
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate


def _safe_topology_discovery() -> WindowsMonitorDiscovery:
    mon = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=640,
        height=360,
        dpi_scale=1.0,
        dpi_x=96,
        dpi_y=96,
        is_primary=True,
    )
    snap = build_topology_snapshot([mon], process_dpi_awareness=2)
    return WindowsMonitorDiscovery(probe_fn=lambda: snap)


def test_resolve_interactive_settings_keeps_defaults_disabled_unless_confirmed() -> None:
    """Even if base settings had flags enabled, interactive mode enforces explicit opt-in."""
    permissive = AppSettings(
        _env_file=None,
        audio_enabled=True,
        ai_enabled=True,
        gemini_api_key="AIzaMockValidKey1234567890",
        gemini_model="gemini-2.5-flash",
        execution_enabled=True,
        require_action_confirmation=False,
    )
    logs: list[str] = []

    # Case 1: No CLI opt-in flags -> everything disabled, confirmation preserved.
    effective, screen_on = cli_main.resolve_interactive_settings(
        permissive,
        input_fn=lambda _: "y",
        output_fn=logs.append,
    )
    assert screen_on is False
    assert effective.audio_enabled is False
    assert effective.ai_enabled is False
    assert effective.execution_enabled is False
    assert effective.require_action_confirmation is True

    # Case 2: Requesting AI and Execution, but user declines execution phrase.
    answers = iter(["y", "n"])
    effective_ai, _ = cli_main.resolve_interactive_settings(
        permissive,
        enable_ai=True,
        enable_execution=True,
        input_fn=lambda _: next(answers),
        output_fn=logs.append,
    )
    assert effective_ai.ai_enabled is True
    assert effective_ai.execution_enabled is False
    assert effective_ai.require_action_confirmation is True

    # Case 3: Missing API key raises ConfigurationError instead of starting broken AI.
    with pytest.raises(ConfigurationError):
        cli_main.resolve_interactive_settings(
            AppSettings(_env_file=None),
            enable_ai=True,
            input_fn=lambda _: "y",
            output_fn=logs.append,
        )


async def test_interactive_confirmation_handler_requires_yes_and_redacts_secrets() -> None:
    """Per-action confirmation prompt must redact secrets and reject non-yes replies."""
    secret = "AIzaSecretTokenDoNotPrint12345"
    settings = AppSettings(
        _env_file=None,
        gemini_api_key=secret,
        gemini_model="gemini-2.5-flash",
    )
    lines: list[str] = []
    answers = iter(["y", "n"])
    handler = cli_main.build_interactive_confirmation_handler(
        settings=settings,
        input_fn=lambda _: next(answers),
        output_fn=lines.append,
    )
    cmd = ComputerCommand(
        action=ActionType.CLICK,
        coordinates=Coordinates(x=100, y=100),
        reasoning_summary=f"Click using token {secret}",
        intent_version=1,
    )
    assert await handler(cmd) is True
    assert await handler(cmd) is False
    combined = "\n".join(lines)
    assert secret not in combined
    assert "***REDACTED***" in combined


async def test_interactive_runner_default_session_exits_cleanly_with_no_leaked_tasks() -> None:
    """Interactive runner with safe defaults prints redacted banner and shuts down cleanly."""
    secret = "AIzaSuperSecretKey999999"
    settings = AppSettings(_env_file=None, gemini_api_key=secret)
    output: list[str] = []

    before_tasks = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
    code = await cli_main.run_interactive_session(
        settings,
        duration_seconds=0.05,
        input_fn=lambda _: "n",
        output_fn=output.append,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Notepad",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )
    after_tasks = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}

    assert code == 0
    assert after_tasks == before_tasks
    joined = "\n".join(output)
    assert secret not in joined
    assert "OBSERVE=DISABLED" in joined
    assert "LISTEN=DISABLED" in joined
    assert "INFER=DISABLED" in joined
    assert "EXECUTE=DISABLED" in joined


async def test_cli_demo_mock_runs_offline_notepad_fallback_end_to_end() -> None:
    """Offline fallback --demo-mock runs the full Notepad demonstration cleanly."""
    lines: list[str] = []
    prompts = iter(["y", "y", "ENABLE EXECUTION", "y"])
    code = await cli_main.run_mock_demo(
        AppSettings(_env_file=None),
        input_fn=lambda _: next(prompts),
        output_fn=lines.append,
    )
    assert code == 0
    combined = "\n".join(lines)
    assert "AIzaMockDemoOnlyKey1234567890" not in combined
    assert "[PROPOSED ACTION]" in combined
    assert "[EXECUTE] executed=1" in combined
    assert "outcome_verified=True" in combined
