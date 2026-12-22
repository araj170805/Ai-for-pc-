"""Integration tests wiring ScreenFrame + IntentManager + GeminiClient + ActionValidator."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import LatestFrameBuffer
from app.core.state import SessionBudgetLimiter, SharedState
from app.execution.validator import ActionValidator
from app.intelligence.commands import BatchStatus
from app.intelligence.gemini import GeminiClient
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from app.perception.screen import ScreenObserver


class _FakeMSS:
    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 1280, "height": 720},
            {"left": 0, "top": 0, "width": 1280, "height": 720},
        ]

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        arr = np.full((monitor["height"], monitor["width"], 4), 128, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        return None


class _MockedGenAIClient:
    def __init__(self, response_payload: dict[str, Any]) -> None:
        self._payload = response_payload
        self.requests: list[dict[str, Any]] = []
        self.aio = type("_Aio", (), {"models": self})()

    async def generate_content(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return type(
            "_Resp",
            (),
            {
                "text": json.dumps(self._payload),
                "parsed": None,
                "usage_metadata": type(
                    "_Usage",
                    (),
                    {
                        "prompt_token_count": 250,
                        "candidates_token_count": 35,
                        "total_token_count": 285,
                        "cached_content_token_count": 0,
                        "thoughts_token_count": 0,
                    },
                )(),
            },
        )()


@pytest.mark.integration
async def test_screen_intent_gemini_validator_pipeline_with_mocked_sdk() -> None:
    """Verify Phase 1 frame + Phase 2 intent -> Phase 3 GeminiClient -> ActionValidator."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyIntegrationTestOnly1234567890",
        gemini_model="gemini-test-model",
        execution_enabled=False,  # Safety default: never execute desktop actions
        screen_monitor_index=1,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    metrics = MetricsCollector(enabled=True)
    frame_buffer = LatestFrameBuffer()

    observer = ScreenObserver(
        settings=settings,
        metrics=metrics,
        frame_buffer=frame_buffer,
        mss_factory=_FakeMSS,
    )
    async with observer:
        captured_frame = await observer.capture_once(publish=True)
        await state.set_screen_dimensions(captured_frame.width, captured_frame.height)

    latest_frame = frame_buffer.get_nowait()
    assert latest_frame is not None

    active_intent = await intent_mgr.submit_instruction("Click Search and type hello")
    mock_sdk = _MockedGenAIClient(
        {
            "status": "ready",
            "explanation": "Click search bar then type hello",
            "commands": [
                {
                    "action": "click",
                    "coordinates": {"x": 200, "y": 150},
                    "confidence": 0.94,
                    "reasoning_summary": "Focus search bar",
                },
                {
                    "action": "type",
                    "text": "hello",
                    "confidence": 0.91,
                    "reasoning_summary": "Type query",
                },
            ],
        }
    )
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        intent_manager=intent_mgr,
        metrics=metrics,
        client_factory=lambda *a: mock_sdk,
    )

    resp = await client.infer_actions(
        frame=latest_frame,
        intent=active_intent,
        context={"os": "Windows 11"},
    )
    assert resp.is_stale is False
    assert resp.batch.status == BatchStatus.READY
    assert len(resp.batch.commands) == 2
    assert resp.batch.commands[0].action == ActionType.CLICK
    assert resp.batch.commands[1].action == ActionType.TYPE

    # Verify ActionValidator sees valid schema & intent_version but blocks execution_disabled
    validator = ActionValidator(settings=settings)
    validation = validator.validate(
        command=resp.batch.commands[0],
        current_intent_version=state.intent_version,
        screen_dimensions=state.screen_dimensions,
        now=time.perf_counter(),
    )
    assert validation.is_valid is False
    assert validation.rejection_reason == "execution_disabled"
