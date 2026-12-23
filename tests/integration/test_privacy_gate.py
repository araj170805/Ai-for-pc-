"""Integration tests for PrivacyGate foreground/UAC blocking and inference resume."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import ChangeLevel, EventType, ScreenFrame
from app.core.orchestrator import Orchestrator
from app.core.state import ActiveIntent, SessionBudgetLimiter, SharedState
from app.execution.controller import ExecutionController
from app.intelligence.gemini import GeminiClient, GeminiInferenceBlockedError
from app.intelligence.intent import IntentManager
from app.monitoring.logger import SecretRedactingFilter
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate
from app.perception.screen import ScreenObserver


class _SequenceMSS:
    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]
        self._step = 0

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self._step += 1
        shade = 100 + (self._step * 25) % 100
        arr = np.full((monitor["height"], monitor["width"], 4), shade, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        return None


@dataclass
class _FakeUsage:
    prompt_token_count: int = 50
    candidates_token_count: int = 12
    total_token_count: int = 62


@dataclass
class _FakeResp:
    text: str
    usage_metadata: Any = None


def test_privacy_gate_blocks_sensitive_uac_and_unknown_windows() -> None:
    """Verify PrivacyGate blocks password/auth, UAC, and unreadable windows safely."""
    settings = AppSettings(_env_file=None)
    gate = PrivacyGate(settings=settings)

    pw_decision = gate.evaluate(
        ForegroundWindowInfo(
            is_available=True,
            process_name="1password.exe",
            title="Vault - SecretBankLogin",
        )
    )
    assert pw_decision.allowed is False
    assert pw_decision.category == "sensitive_process"
    assert pw_decision.reason == "blocked_process"
    assert "SecretBankLogin" not in pw_decision.redacted_label

    title_decision = gate.evaluate(
        ForegroundWindowInfo(
            is_available=True,
            process_name="msedge.exe",
            title="Acme Corporate Sign In - Two-Factor",
        )
    )
    assert title_decision.allowed is False
    assert title_decision.category == "sensitive_title"
    assert title_decision.reason == "blocked_window_title_pattern"
    assert "Acme Corporate" not in title_decision.redacted_label

    uac_decision = gate.evaluate(
        ForegroundWindowInfo(
            is_available=False,
            is_secure_desktop=True,
            error_reason="secure_desktop_uac_active",
        )
    )
    assert uac_decision.allowed is False
    assert uac_decision.category == "secure_desktop"
    assert uac_decision.is_uncertain is True

    unknown_decision = gate.evaluate(
        ForegroundWindowInfo(
            is_available=False,
            error_reason="no_foreground_window",
        )
    )
    assert unknown_decision.allowed is False
    assert unknown_decision.category == "unknown_window"
    assert unknown_decision.is_uncertain is True

    safe_decision = gate.evaluate(
        ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="notes.txt - Notepad",
        )
    )
    assert safe_decision.allowed is True
    assert gate.is_paused is False


async def test_privacy_gate_blocks_sensitive_frames_from_gemini_and_resumes(
    caplog: Any,
) -> None:
    """Sensitive windows must pause Gemini inference cleanly and resume on safe windows."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaMockValidKey1234567890",
        gemini_model="gemini-2.5-flash",
        ai_min_request_interval_seconds=0.0,
        screen_capture_fps=30,
        screen_change_threshold=1.0,
        execution_enabled=False,
    )

    current_window = {
        "info": ForegroundWindowInfo(
            is_available=True,
            process_name="bitwarden.exe",
            title="MyMasterPasswordVault123",
        )
    }

    def _inspect() -> ForegroundWindowInfo:
        return current_window["info"]

    gemini_calls = 0

    class _FakeAioModels:
        async def generate_content(self, **kwargs: Any) -> _FakeResp:
            nonlocal gemini_calls
            gemini_calls += 1
            payload = {
                "status": "ready",
                "explanation": "Type greeting.",
                "commands": [
                    {
                        "action": ActionType.TYPE.value,
                        "text": "hello",
                        "confidence": 0.9,
                        "reasoning_summary": "Type into safe Notepad window.",
                    }
                ],
            }
            return _FakeResp(text=json.dumps(payload), usage_metadata=_FakeUsage())

    class _FakeAio:
        def __init__(self) -> None:
            self.models = _FakeAioModels()

    class _FakeSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            self.aio = _FakeAio()

        def close(self) -> None:
            return None

    logger = logging.getLogger("test.privacy.gate")
    logger.addFilter(SecretRedactingFilter(settings.secret_values()))

    orchestrator = Orchestrator(
        settings,
        logger=logger,
        screen_observer=ScreenObserver(settings=settings, mss_factory=_SequenceMSS),
        execution_controller=ExecutionController(settings=settings),
        privacy_gate=PrivacyGate(settings=settings, window_inspector=_inspect),
        dry_run_execution=True,
    )
    orchestrator.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orchestrator.budget_limiter,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        logger=logger,
        client_factory=_FakeSDK,
    )

    caplog.set_level(logging.INFO)
    await orchestrator.start()
    try:
        # Step 1: While Bitwarden is active, frames are blocked and Gemini is never called.
        await asyncio.sleep(0.08)
        await orchestrator.submit_instruction("Type hello", source="cli")
        await asyncio.sleep(0.08)
        assert gemini_calls == 0
        assert orchestrator.metrics.get_counter("privacy_frames_blocked") >= 1
        assert orchestrator.state.latest_screen_frame is None

        # Step 2: Switch to safe Notepad window -> frame allowed -> inference resumes.
        current_window["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="notes.txt - Notepad",
        )
        for _ in range(30):
            if gemini_calls >= 1:
                break
            await asyncio.sleep(0.05)

        assert gemini_calls >= 1
        assert "MyMasterPasswordVault123" not in caplog.text

        seen_events: list[str] = []
        while orchestrator.event_bus.qsize() > 0:
            evt = orchestrator.event_bus.get_nowait()
            seen_events.append(evt.event_type)

        assert EventType.PRIVACY_PAUSE_DETECTED.value in seen_events
        assert EventType.PRIVACY_RESUMED.value in seen_events
    finally:
        await orchestrator.stop()


async def test_privacy_bound_to_captured_frame_and_revalidated_before_gemini() -> None:
    """PrivacyGate stamps captured frames and revalidates before Gemini transmission."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaMockValidKey1234567890",
        gemini_model="gemini-2.5-flash",
        ai_min_request_interval_seconds=0.0,
    )
    window_box = {
        "info": ForegroundWindowInfo(
            is_available=True,
            process_name="1password.exe",
            title="Vault",
        )
    }
    gate = PrivacyGate(settings=settings, window_inspector=lambda: window_box["info"])
    observer = ScreenObserver(settings=settings, mss_factory=_SequenceMSS, privacy_gate=gate)

    try:
        blocked_frame = await observer.capture_once(publish=True)
        assert blocked_frame.privacy_checked is True
        assert blocked_frame.privacy_allowed is False
        assert blocked_frame.privacy_reason == "blocked_process"
        assert blocked_frame.image_bytes == b""
        assert observer.frame_buffer.dropped_frames == 0

        # Window becomes safe during capture -> frame stamped allowed=True.
        window_box["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="Notepad",
        )
        safe_frame = await observer.capture_once(publish=True)
        assert safe_frame.privacy_checked is True
        assert safe_frame.privacy_allowed is True

        # Switch back to sensitive window AFTER frame capture (TOCTOU window switch).
        window_box["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="bitwarden.exe",
            title="Vault",
        )

        sdk_called = False

        class _NeverSDK:
            def __init__(self, api_key: str, timeout_seconds: float) -> None:
                nonlocal sdk_called
                sdk_called = True

        limiter = SessionBudgetLimiter(
            max_calls_per_minute=6,
            max_calls_per_session=10,
            min_request_interval_seconds=0.0,
        )
        state = SharedState(budget_limiter=limiter)
        intent_mgr = IntentManager(state=state)
        intent = await intent_mgr.submit_instruction("Type secret", source="cli")
        client = GeminiClient(
            settings=settings,
            budget_limiter=limiter,
            intent_manager=intent_mgr,
            client_factory=_NeverSDK,
            privacy_gate=gate,
        )

        # Must block pre-stamped blocked frame AND revalidated TOCTOU frame before SDK init.
        with pytest.raises(GeminiInferenceBlockedError):
            await client.infer_actions(frame=blocked_frame, intent=intent)

        with pytest.raises(GeminiInferenceBlockedError):
            await client.infer_actions(frame=safe_frame, intent=intent)

        # Direct blocked frame without observer also rejected.
        forged_blocked = ScreenFrame(
            frame_id=99,
            captured_at_monotonic=safe_frame.captured_at_monotonic,
            width=640,
            height=360,
            monitor_index=1,
            change_score=50.0,
            image_hash="abc",
            image_bytes=b"1234",
            change_level=ChangeLevel.SIGNIFICANT,
            privacy_checked=True,
            privacy_allowed=False,
            privacy_reason="blocked_title",
        )
        with pytest.raises(GeminiInferenceBlockedError):
            await client.infer_actions(frame=forged_blocked, intent=intent)

        assert isinstance(intent, ActiveIntent)
        assert sdk_called is False
    finally:
        await observer.close()
