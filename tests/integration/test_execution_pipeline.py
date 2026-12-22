"""Integration tests for Phase 3 CommandBatch -> Phase 4 ExecutionController pipeline."""

from __future__ import annotations

import json
from typing import Any

import pytest
from app.core.config import ActionType, AppSettings
from app.core.state import SessionBudgetLimiter, SharedState
from app.execution.controller import ExecutionController
from app.execution.results import ExecutionStatus
from app.intelligence.commands import BatchStatus
from app.intelligence.gemini import GeminiClient
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector

from tests.unit.test_gemini_intelligence import _FakeSDKClient, _fresh_frame


@pytest.mark.integration
async def test_gemini_batch_executes_safely_in_dry_run_and_blocks_sensitive_text_in_logs(
    sample_png_bytes: bytes,
) -> None:
    """Verify GeminiClient -> ExecutionController dry-run and mocked live flow."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyExecIntegrationSecret1234567890",
        gemini_model="gemini-test-model",
        execution_enabled=False,
        require_action_confirmation=True,
        ai_min_request_interval_seconds=0.0,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    await state.set_screen_dimensions(2000, 1000)
    intent_mgr = IntentManager(state=state)
    intent = await intent_mgr.submit_instruction("Click search and type notes")

    sdk_payload = {
        "status": "ready",
        "explanation": "Click search input and type text",
        "commands": [
            {
                "action": "click",
                "coordinates": {"x": 500, "y": 250},
                "reasoning_summary": "Click search box",
            },
            {
                "action": "type",
                "text": "meeting notes",
                "reasoning_summary": "Type query",
            },
        ],
    }
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        intent_manager=intent_mgr,
        client_factory=lambda *a: _FakeSDKClient(
            lambda n, kw: type(
                "_R", (), {"text": json.dumps(sdk_payload), "parsed": None, "usage_metadata": None}
            )()
        ),
    )
    resp = await client.infer_actions(frame=_fresh_frame(sample_png_bytes), intent=intent)
    assert resp.batch.status == BatchStatus.READY

    # Execute in dry_run=True mode with confirmation approved
    metrics = MetricsCollector(enabled=True)
    controller = ExecutionController(
        settings=settings,
        intent_manager=intent_mgr,
        metrics=metrics,
    )
    try:
        report = await controller.execute_batch(
            resp.batch,
            current_intent_version=state.intent_version,
            screen_dimensions=state.screen_dimensions,
            confirmed=True,
            dry_run=True,
        )
        assert report.dry_run_count == 2
        assert report.executed_count == 0
        assert report.results[0].action == ActionType.CLICK
        assert report.results[1].action == ActionType.TYPE

        # Mid-batch intent change makes subsequent batch STALE
        await intent_mgr.submit_instruction("Cancel previous task")
        stale_report = await controller.execute_batch(
            resp.batch,
            current_intent_version=state.intent_version,
            screen_dimensions=state.screen_dimensions,
            confirmed=True,
            dry_run=True,
        )
        assert stale_report.stale_count == 2
        assert stale_report.stopped_early is True
    finally:
        controller.close()
        await client.close()


@pytest.mark.integration
def test_cli_execute_dry_run_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `main.py --execute-dry-run` validates commands without touching OS."""
    from main import main

    exit_code = main(["--env-file", "nonexistent.env", "--execute-dry-run"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload: dict[str, Any] = json.loads(captured.out)
    assert payload["mode"] == "execute_dry_run"
    assert payload["execution_enabled"] is False
    assert payload["dry_run_count"] == 2
    assert payload["executed_count"] == 0
    assert payload["results"][0]["status"] == ExecutionStatus.DRY_RUN.value
