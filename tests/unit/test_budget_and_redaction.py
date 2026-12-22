"""Unit tests for API budget limiter, redaction, image compression, and error handling."""

from __future__ import annotations

import io
import logging

import pytest
from app.core.config import AppSettings, ConfigurationError, load_settings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter
from app.intelligence.gemini import (
    GeminiClient,
    GeminiErrorCategory,
    GeminiInferenceBlockedError,
    classify_gemini_error,
    prepare_image_for_api,
    should_retry_error,
)
from app.monitoring.logger import REDACTED_PLACEHOLDER, SecretRedactingFilter, redact_text
from PIL import Image


@pytest.mark.unit
def test_api_key_redaction_in_summary_logs_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify secrets never appear in safe_summary, logs, or ConfigurationError."""
    secret = "AIzaSySuperSecretDummyValue1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")

    settings = load_settings(env_file=None)
    summary = settings.safe_summary()
    assert summary["gemini_api_key"] == REDACTED_PLACEHOLDER
    assert secret not in repr(settings)

    redacted = redact_text(f"Failed calling GEMINI_API_KEY={secret}", secrets=(secret,))
    assert secret not in redacted
    assert REDACTED_PLACEHOLDER in redacted

    logger = logging.getLogger("skypilot.test.redaction")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = True
    logger.addFilter(SecretRedactingFilter(secrets=settings.secret_values()))

    with caplog.at_level(logging.INFO, logger="skypilot.test.redaction"):
        logger.info("Using token %s for request", secret)
    assert secret not in caplog.text
    assert REDACTED_PLACEHOLDER in caplog.text

    # Trigger ConfigurationError while secret is in env and ensure it is redacted.
    monkeypatch.setenv("SCREEN_CAPTURE_FPS", "999")
    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(env_file=None)
    assert secret not in str(exc_info.value)


@pytest.mark.unit
def test_budget_limiter_enforces_cooldown_minute_session_and_dedup() -> None:
    """Verify SessionBudgetLimiter enforces all four credit protection rules."""
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=2,
        max_calls_per_session=3,
        min_request_interval_seconds=2.0,
    )

    assert limiter.try_acquire(now=10.0, frame_hash="f1", intent_version=1) == (True, None)

    # Identical frame + intent is blocked after cooldown passes
    assert limiter.try_acquire(now=13.0, frame_hash="f1", intent_version=1) == (
        False,
        "duplicate_frame_and_intent",
    )

    # Cooldown active before 2 seconds
    assert limiter.try_acquire(now=11.0, frame_hash="f2", intent_version=1) == (
        False,
        "cooldown_active",
    )

    # Second call in same minute succeeds
    assert limiter.try_acquire(now=15.0, frame_hash="f2", intent_version=1) == (True, None)

    # Third call in same minute hits per-minute cap
    assert limiter.try_acquire(now=20.0, frame_hash="f3", intent_version=1) == (
        False,
        "per_minute_rate_limit_reached",
    )

    # After minute window slides, 3rd session call succeeds, then session cap exhausts
    assert limiter.try_acquire(now=75.0, frame_hash="f3", intent_version=1) == (True, None)
    assert limiter.remaining_session_calls() == 0
    assert limiter.try_acquire(now=140.0, frame_hash="f4", intent_version=1) == (
        False,
        "session_budget_exhausted",
    )


@pytest.mark.unit
async def test_gemini_client_blocks_when_disabled(
    safe_default_settings: AppSettings,
) -> None:
    """Verify GeminiClient refuses inference when AI_ENABLED=false."""
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=6,
        max_calls_per_session=50,
        min_request_interval_seconds=2.0,
    )
    client = GeminiClient(settings=safe_default_settings, budget_limiter=limiter)
    frame = ScreenFrame(
        frame_id=1,
        captured_at_monotonic=1e12,
        width=1920,
        height=1080,
        monitor_index=1,
        change_score=5.0,
        image_hash="abc",
    )
    intent = ActiveIntent(version=1, instruction="click ok", created_at_monotonic=1.0)

    allowed, reason = client.preflight_check(frame=frame, intent=intent)
    assert allowed is False
    assert reason == "ai_disabled"

    with pytest.raises(GeminiInferenceBlockedError, match="AI_ENABLED=false"):
        await client.infer_actions(frame=frame, intent=intent)


@pytest.mark.unit
def test_prepare_image_for_api_resizes_and_compresses(sample_png_bytes: bytes) -> None:
    """Verify oversized PNG bytes are downscaled and compressed to JPEG."""
    compressed = prepare_image_for_api(
        sample_png_bytes,
        max_dimension=640,
        jpeg_quality=60,
    )
    with Image.open(io.BytesIO(compressed)) as out_img:
        assert out_img.format == "JPEG"
        assert max(out_img.size) == 640
        assert out_img.size == (640, 320)

    with pytest.raises(ValueError, match="empty image bytes"):
        prepare_image_for_api(b"", max_dimension=640, jpeg_quality=60)


@pytest.mark.unit
def test_gemini_error_classification_avoids_auth_and_quota_retries() -> None:
    """Verify auth and quota errors are never retried while transient errors are."""
    auth_cat = classify_gemini_error(RuntimeError("401 UNAUTHENTICATED: invalid API key"))
    quota_cat = classify_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"))
    transient_cat = classify_gemini_error(RuntimeError("503 Service Unavailable"))
    timeout_cat = classify_gemini_error(TimeoutError("deadline exceeded"))

    assert auth_cat == GeminiErrorCategory.AUTH
    assert quota_cat == GeminiErrorCategory.QUOTA_EXCEEDED
    assert transient_cat == GeminiErrorCategory.TRANSIENT
    assert timeout_cat == GeminiErrorCategory.TIMEOUT

    assert should_retry_error(auth_cat) is False
    assert should_retry_error(quota_cat) is False
    assert should_retry_error(transient_cat) is True
    assert should_retry_error(timeout_cat) is True
