"""Gemini multimodal client boundary, payload optimization, and budget guards.

TODO(milestone-intelligence):
- Integrate ``google.genai.Client`` async/threaded inference when ``AI_ENABLED=true``.
- Extract actual ``response.usage_metadata`` token counts when returned by the API.
- Never make Gemini API calls during startup or automated unit tests.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from enum import StrEnum

from PIL import Image

from app.core.config import AppSettings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter
from app.intelligence.commands import CommandBatch
from app.monitoring.logger import redact_text
from app.monitoring.metrics import MetricsCollector


class GeminiErrorCategory(StrEnum):
    """Classification controlling retry and backoff policy for Gemini errors."""

    AUTH = "auth"
    QUOTA_EXCEEDED = "quota_exceeded"
    TRANSIENT = "transient"
    TIMEOUT = "timeout"
    INVALID_REQUEST = "invalid_request"
    DISABLED = "disabled"


class GeminiInferenceBlockedError(RuntimeError):
    """Raised when an inference attempt is blocked by safety or budget guards."""


@dataclass(frozen=True, slots=True)
class GeminiResponse:
    """Structured inference result with optional provider-reported usage."""

    batch: CommandBatch
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    model: str = ""


def classify_gemini_error(exc: Exception) -> GeminiErrorCategory:
    """Classify an API exception so auth/quota errors are never retried repeatedly."""
    if isinstance(exc, TimeoutError):
        return GeminiErrorCategory.TIMEOUT

    message = str(exc).lower()
    if any(
        token in message for token in ("401", "403", "api key", "unauthenticated", "permission")
    ):
        return GeminiErrorCategory.AUTH
    if any(token in message for token in ("429", "quota", "resource_exhausted", "rate limit")):
        return GeminiErrorCategory.QUOTA_EXCEEDED
    if any(token in message for token in ("400", "invalid argument", "malformed")):
        return GeminiErrorCategory.INVALID_REQUEST
    if any(token in message for token in ("500", "502", "503", "504", "unavailable", "reset")):
        return GeminiErrorCategory.TRANSIENT
    return GeminiErrorCategory.TRANSIENT


def should_retry_error(category: GeminiErrorCategory) -> bool:
    """Return True only for transient/timeout failures with bounded backoff."""
    return category in (GeminiErrorCategory.TRANSIENT, GeminiErrorCategory.TIMEOUT)


def prepare_image_for_api(
    image_bytes: bytes,
    *,
    max_dimension: int,
    jpeg_quality: int,
) -> bytes:
    """Resize and JPEG-compress an image to minimize API bandwidth and token cost."""
    if not image_bytes:
        raise ValueError("Cannot prepare empty image bytes for API submission.")
    if max_dimension < 64:
        raise ValueError("max_dimension must be at least 64 pixels.")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100.")

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb_img = img.convert("RGB")
        width, height = rgb_img.size
        longest_edge = max(width, height)
        if longest_edge > max_dimension:
            scale = max_dimension / float(longest_edge)
            new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)

        output = io.BytesIO()
        rgb_img.save(output, format="JPEG", quality=jpeg_quality, optimize=True)
        return output.getvalue()


class GeminiClient:
    """Budget-guarded multimodal inference boundary for Google Gemini."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        budget_limiter: SessionBudgetLimiter,
        metrics: MetricsCollector | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.budget_limiter = budget_limiter
        self.metrics = metrics
        self.logger = logger or logging.getLogger("skypilot.gemini")

    def preflight_check(
        self, *, frame: ScreenFrame, intent: ActiveIntent
    ) -> tuple[bool, str | None]:
        """Validate AI enablement, frame freshness, credentials, and API budget."""
        if not self.settings.ai_enabled:
            return False, "ai_disabled"
        if not self.settings.get_gemini_api_key_value() or not self.settings.gemini_model:
            return False, "missing_gemini_credentials"
        if frame.is_expired(self.settings.frame_max_age_ms):
            return False, "frame_expired"
        return self.budget_limiter.can_request(
            frame_hash=frame.image_hash,
            intent_version=intent.version,
        )

    async def infer_actions(
        self,
        *,
        frame: ScreenFrame,
        intent: ActiveIntent,
    ) -> GeminiResponse:
        """Request structured computer-use commands for the current frame and intent.

        Live network calls are deferred to the intelligence milestone and remain
        blocked when ``AI_ENABLED=false`` or budget limits are reached.
        """
        if not self.settings.ai_enabled:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_disabled")
            raise GeminiInferenceBlockedError("AI inference is disabled (AI_ENABLED=false).")

        if frame.is_expired(self.settings.frame_max_age_ms):
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_stale_frame")
            raise GeminiInferenceBlockedError("Refusing inference on expired screen frame.")

        allowed, reason = self.budget_limiter.try_acquire(
            frame_hash=frame.image_hash,
            intent_version=intent.version,
        )
        if not allowed:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_budget")
            raise GeminiInferenceBlockedError(f"AI inference blocked by budget guard: {reason}")

        if self.metrics:
            self.metrics.increment("ai_requests_attempted")

        # TODO(milestone-intelligence): Build google.genai client with timeout
        # `settings.ai_request_timeout_seconds`, cached system instructions,
        # `prepare_image_for_api(...)`, bounded retry for TRANSIENT errors only,
        # and record real `usage_metadata` tokens without fabricating counts.
        safe_msg = redact_text(
            "Live Gemini SDK inference is not yet implemented for "
            f"model={self.settings.gemini_model}.",
            secrets=self.settings.secret_values(),
        )
        raise NotImplementedError(safe_msg)
