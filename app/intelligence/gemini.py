"""Budget-guarded Gemini multimodal intelligence client and payload optimizer."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from app.core.config import AppSettings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter
from app.intelligence.commands import (
    BatchStatus,
    CommandBatch,
    GeminiStructuredOutput,
)
from app.intelligence.intent import IntentManager
from app.monitoring.logger import redact_text
from app.monitoring.metrics import MetricsCollector

if TYPE_CHECKING:
    from app.perception.privacy import PrivacyGate

_SYSTEM_INSTRUCTION = (
    "You are SkyPilot AI's desktop planning module for Windows 11. "
    "Given the current desktop screenshot, the user's instruction, and optional context, "
    "return a JSON CommandBatch matching the provided schema. "
    "Only emit safe UI actions from: click, double_click, type, press_key, scroll, wait. "
    "Never emit shell commands, file paths to execute, or Python code. "
    "Coordinates must be pixel coordinates within the visible screenshot. "
    "If the goal is already satisfied, return status='no_op' with an empty commands list. "
    "If the instruction is ambiguous, return status='needs_clarification' with commands=[]."
)


class GeminiErrorCategory(StrEnum):
    """Classification controlling retry and backoff policy for Gemini errors."""

    AUTH = "auth"
    QUOTA_EXCEEDED = "quota_exceeded"
    TRANSIENT = "transient"
    TIMEOUT = "timeout"
    INVALID_REQUEST = "invalid_request"
    DISABLED = "disabled"


class GeminiError(RuntimeError):
    """Base error for multimodal Gemini intelligence failures."""


class GeminiInferenceBlockedError(GeminiError):
    """Raised when an inference attempt is blocked by safety or budget guards."""


class MissingScreenshotError(ValueError):
    """Raised when a screen frame or image bytes payload is missing."""


class MalformedScreenshotError(ValueError):
    """Raised when screenshot dimensions or image encoding are invalid."""


class EmptyInstructionError(ValueError):
    """Raised when the user instruction is empty or whitespace-only."""


class StaleIntentError(GeminiError):
    """Raised when an inference response belongs to a superseded intent_version."""


class GeminiResponseParseError(GeminiError):
    """Raised when Gemini returns invalid JSON or fails Pydantic schema validation."""


class GeminiApiError(GeminiError):
    """Raised when an authorized Gemini SDK call fails with a categorized API error."""

    def __init__(
        self,
        message: str,
        *,
        category: GeminiErrorCategory,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """Validated, resized, JPEG-compressed payload ready for Gemini upload."""

    jpeg_bytes: bytes
    width: int
    height: int
    original_size_bytes: int
    compressed_size_bytes: int
    sha256_hash: str
    reencoded: bool


@dataclass(frozen=True, slots=True)
class GeminiResponse:
    """Structured inference result with optional provider-reported usage."""

    batch: CommandBatch
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    thoughts_tokens: int | None = None
    model: str = ""
    request_id: str = ""
    inference_latency_ms: float = 0.0
    preprocessing_latency_ms: float = 0.0
    is_stale: bool = False
    attempts: int = 1


def classify_gemini_error(exc: Exception) -> GeminiErrorCategory:
    """Classify an API exception so auth/quota errors are never retried repeatedly."""
    if isinstance(exc, TimeoutError):
        return GeminiErrorCategory.TIMEOUT

    code = getattr(exc, "code", None)
    if isinstance(code, int):
        if code in (401, 403):
            return GeminiErrorCategory.AUTH
        if code == 429:
            return GeminiErrorCategory.QUOTA_EXCEEDED
        if code in (400, 404, 422):
            return GeminiErrorCategory.INVALID_REQUEST
        if code in (408, 500, 502, 503, 504):
            return GeminiErrorCategory.TRANSIENT

    message = str(exc).lower()
    if any(
        token in message for token in ("401", "403", "api key", "unauthenticated", "permission")
    ):
        return GeminiErrorCategory.AUTH
    if any(token in message for token in ("429", "quota", "resource_exhausted", "rate limit")):
        return GeminiErrorCategory.QUOTA_EXCEEDED
    if any(token in message for token in ("timeout", "timed out", "deadline exceeded")):
        return GeminiErrorCategory.TIMEOUT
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
        raise MissingScreenshotError("Cannot prepare empty image bytes for API submission.")
    if max_dimension < 64:
        raise ValueError("max_dimension must be at least 64 pixels.")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                raise MalformedScreenshotError(
                    f"Screenshot has invalid dimensions {width}x{height}."
                )

            longest_edge = max(width, height)
            if img.format == "JPEG" and longest_edge <= max_dimension:
                return image_bytes

            rgb_img = img.convert("RGB")
            if longest_edge > max_dimension:
                scale = max_dimension / float(longest_edge)
                new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
                rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)

            output = io.BytesIO()
            rgb_img.save(output, format="JPEG", quality=jpeg_quality, optimize=True)
            return output.getvalue()
    except (MissingScreenshotError, MalformedScreenshotError):
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MalformedScreenshotError(
            f"Malformed screenshot image bytes: {type(exc).__name__}: {exc}"
        ) from exc


def prepare_screen_frame_for_api(
    frame: ScreenFrame | None,
    *,
    max_dimension: int,
    jpeg_quality: int,
) -> PreparedImage:
    """Validate a ScreenObserver frame and prepare a compressed JPEG without mutating it."""
    if frame is None:
        raise MissingScreenshotError("Screen frame is missing (None).")
    if frame.width <= 0 or frame.height <= 0:
        raise MalformedScreenshotError(
            f"Screen frame {frame.frame_id} has invalid dimensions {frame.width}x{frame.height}."
        )
    if not frame.image_bytes:
        raise MissingScreenshotError(f"Screen frame {frame.frame_id} contains empty image_bytes.")

    compressed = prepare_image_for_api(
        frame.image_bytes,
        max_dimension=max_dimension,
        jpeg_quality=jpeg_quality,
    )
    with Image.open(io.BytesIO(compressed)) as prepared_img:
        out_w, out_h = prepared_img.size

    return PreparedImage(
        jpeg_bytes=compressed,
        width=out_w,
        height=out_h,
        original_size_bytes=len(frame.image_bytes),
        compressed_size_bytes=len(compressed),
        sha256_hash=hashlib.sha256(compressed).hexdigest(),
        reencoded=(compressed is not frame.image_bytes),
    )


def reject_stale_batch(batch: CommandBatch, *, current_intent_version: int) -> CommandBatch:
    """Validate that a CommandBatch matches the latest active intent_version."""
    if current_intent_version <= 0 or batch.intent_version != current_intent_version:
        raise StaleIntentError(
            f"Rejected stale CommandBatch (batch_intent_version={batch.intent_version}, "
            f"current_intent_version={current_intent_version})."
        )
    if batch.status == BatchStatus.STALE:
        raise StaleIntentError("Rejected CommandBatch already marked as STALE.")
    return batch


def _default_genai_client_factory(api_key: str, timeout_seconds: float) -> Any:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiError(
            "The 'google-genai' package is required for Gemini inference. "
            'Install AI dependencies with: pip install -e ".[ai]"'
        ) from exc

    timeout_ms = max(1000, round(timeout_seconds * 1000.0))
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _extract_usage_counts(
    raw_response: Any,
) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    usage = getattr(raw_response, "usage_metadata", None)
    if usage is None:
        return None, None, None, None, None
    return (
        getattr(usage, "prompt_token_count", None),
        getattr(usage, "candidates_token_count", None),
        getattr(usage, "total_token_count", None),
        getattr(usage, "cached_content_token_count", None),
        getattr(usage, "thoughts_token_count", None),
    )


def _parse_model_output(raw_response: Any) -> GeminiStructuredOutput:
    parsed = getattr(raw_response, "parsed", None)
    if isinstance(parsed, GeminiStructuredOutput):
        return parsed
    if isinstance(parsed, dict):
        try:
            return GeminiStructuredOutput.model_validate(parsed)
        except ValidationError as exc:
            raise GeminiResponseParseError(
                f"Gemini parsed dict failed Pydantic validation: {exc}"
            ) from exc

    text = getattr(raw_response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise GeminiResponseParseError("Gemini returned an empty response payload.")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeminiResponseParseError(f"Gemini returned invalid JSON: {exc}") from exc

    try:
        return GeminiStructuredOutput.model_validate(payload)
    except ValidationError as exc:
        raise GeminiResponseParseError(
            f"Gemini JSON response failed CommandBatch schema validation: {exc}"
        ) from exc


class GeminiClient:
    """Budget-guarded multimodal inference client for Google Gemini."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        budget_limiter: SessionBudgetLimiter,
        intent_manager: IntentManager | None = None,
        metrics: MetricsCollector | None = None,
        logger: logging.Logger | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
        privacy_gate: PrivacyGate | None = None,
    ) -> None:
        self.settings = settings
        self.budget_limiter = budget_limiter
        self.intent_manager = intent_manager
        self.metrics = metrics
        self.logger = logger or logging.getLogger("skypilot.gemini")
        self._client_factory = client_factory or _default_genai_client_factory
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._jitter_fn = jitter_fn or random.uniform
        self._privacy_gate = privacy_gate

        self._client: Any | None = None
        self._last_uploaded_signature: tuple[str, str, int] | None = None

    @property
    def is_initialized(self) -> bool:
        """Return True once the underlying google-genai Client has been lazily created."""
        return self._client is not None

    def _get_or_create_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.ai_enabled:
            raise GeminiInferenceBlockedError(
                "Cannot initialize Gemini SDK while AI_ENABLED=false."
            )
        api_key = self.settings.get_gemini_api_key_value()
        if not api_key or not self.settings.gemini_model:
            raise GeminiInferenceBlockedError(
                "GEMINI_API_KEY and GEMINI_MODEL are required when AI_ENABLED=true."
            )
        self._client = self._client_factory(api_key, self.settings.ai_request_timeout_seconds)
        return self._client

    def preflight_check(
        self, *, frame: ScreenFrame | None, intent: ActiveIntent
    ) -> tuple[bool, str | None]:
        """Validate AI enablement, instruction, frame freshness, credentials, and API budget."""
        if not self.settings.ai_enabled:
            return False, "ai_disabled"
        if not self.settings.get_gemini_api_key_value() or not self.settings.gemini_model:
            return False, "missing_gemini_credentials"
        if not intent.instruction or not intent.instruction.strip():
            return False, "empty_instruction"
        if frame is None:
            return False, "missing_screenshot"
        if frame.width <= 0 or frame.height <= 0 or not frame.image_bytes:
            return False, "malformed_screenshot"
        if frame.is_expired(self.settings.frame_max_age_ms):
            return False, "frame_expired"
        return self.budget_limiter.can_request(
            frame_hash=frame.image_hash,
            intent_version=intent.version,
        )

    def _build_prompt_text(
        self,
        *,
        intent: ActiveIntent,
        frame: ScreenFrame,
        prepared: PreparedImage,
        context: dict[str, object] | None,
    ) -> str:
        lines = [
            f"User instruction: {intent.instruction.strip()}",
            f"Original screen resolution: {frame.width}x{frame.height}",
            f"Attached image resolution: {prepared.width}x{prepared.height}",
            f"Allowed actions: {', '.join(a.value for a in self.settings.allowed_actions)}",
        ]
        if context:
            safe_context = redact_text(
                json.dumps(context, default=str),
                secrets=self.settings.secret_values(),
            )
            lines.append(f"Execution context: {safe_context}")
        return "\n".join(lines)

    def _build_response_schema(self) -> Any:
        """Build a Gemini-compatible Schema omitting unsupported additional_properties."""
        from google.genai import _transformers, types

        raw_schema = _transformers.t_schema(None, GeminiStructuredOutput)
        if not isinstance(raw_schema, types.Schema):
            return GeminiStructuredOutput
        data = raw_schema.model_dump(exclude_none=True)

        def _strip_additional_properties(node: object) -> None:
            if isinstance(node, dict):
                node.pop("additional_properties", None)
                for val in node.values():
                    _strip_additional_properties(val)
            elif isinstance(node, list):
                for item in node:
                    _strip_additional_properties(item)

        _strip_additional_properties(data)
        return types.Schema.model_validate(data)

    async def _invoke_sdk_once(
        self,
        *,
        client: Any,
        prepared: PreparedImage,
        prompt_text: str,
    ) -> Any:
        from google.genai import types

        image_part = types.Part.from_bytes(
            data=prepared.jpeg_bytes,
            mime_type="image/jpeg",
        )
        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=self._build_response_schema(),
        )
        return await asyncio.wait_for(
            client.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=[image_part, prompt_text],
                config=config,
            ),
            timeout=self.settings.ai_request_timeout_seconds,
        )

    def _sanitize_error_text(self, exc: Exception) -> str:
        return redact_text(
            f"{type(exc).__name__}: {exc}",
            secrets=self.settings.secret_values(),
        )

    async def infer_actions(
        self,
        *,
        frame: ScreenFrame | None,
        intent: ActiveIntent,
        context: dict[str, object] | None = None,
        raise_on_stale: bool = False,
    ) -> GeminiResponse:
        """Prepare multimodal payload, enforce budget guards, and return a CommandBatch."""
        if not self.settings.ai_enabled:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_disabled")
            raise GeminiInferenceBlockedError("AI inference is disabled (AI_ENABLED=false).")

        if not intent.instruction or not intent.instruction.strip():
            raise EmptyInstructionError("ActiveIntent instruction cannot be empty.")

        if frame is None:
            raise MissingScreenshotError("Cannot run Gemini inference without a screen frame.")

        if frame.privacy_checked and not frame.privacy_allowed:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_privacy")
            raise GeminiInferenceBlockedError(
                f"Refusing inference on privacy-blocked frame ({frame.privacy_reason})."
            )

        if self._privacy_gate is not None:
            live_decision = self._privacy_gate.evaluate()
            if not live_decision.allowed:
                if self.metrics:
                    self.metrics.increment("ai_requests_blocked_privacy")
                raise GeminiInferenceBlockedError(
                    f"Privacy gate blocked transmission before inference ({live_decision.reason})."
                )

        if frame.is_expired(self.settings.frame_max_age_ms):
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_stale_frame")
            raise GeminiInferenceBlockedError("Refusing inference on expired screen frame.")

        if self.intent_manager is not None and not await self.intent_manager.is_current(
            intent.version
        ):
            raise StaleIntentError(
                f"Intent version {intent.version} is already superseded before request."
            )

        if self.budget_limiter.is_session_budget_exhausted:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_budget")
            raise GeminiInferenceBlockedError(
                "AI inference blocked by budget guard: session_budget_exhausted"
            )

        prep_start_ns = time.perf_counter_ns()
        prepared = prepare_screen_frame_for_api(
            frame,
            max_dimension=self.settings.ai_max_image_dimension,
            jpeg_quality=self.settings.ai_image_jpeg_quality,
        )
        prep_ms = (time.perf_counter_ns() - prep_start_ns) / 1_000_000.0
        if self.metrics:
            self.metrics.record_latency_ms("gemini_image_prep", prep_ms)

        normalized_instruction = " ".join(intent.instruction.strip().split()).lower()
        upload_signature = (prepared.sha256_hash, normalized_instruction, intent.version)
        if self._last_uploaded_signature == upload_signature:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_duplicate")
            raise GeminiInferenceBlockedError(
                "AI inference blocked: identical screenshot and instruction already processed."
            )

        allowed, reason = self.budget_limiter.try_acquire(
            frame_hash=frame.image_hash,
            intent_version=intent.version,
        )
        if not allowed:
            if self.metrics:
                self.metrics.increment("ai_requests_blocked_budget")
            raise GeminiInferenceBlockedError(f"AI inference blocked by budget guard: {reason}")

        client = self._get_or_create_client()
        prompt_text = self._build_prompt_text(
            intent=intent,
            frame=frame,
            prepared=prepared,
            context=context,
        )
        request_id = uuid.uuid4().hex
        max_attempts = 1 + self.settings.ai_max_retries
        attempts_made = 0
        raw_response: Any | None = None
        infer_start_ns = time.perf_counter_ns()

        for attempt_idx in range(max_attempts):
            if attempt_idx > 0:
                retry_allowed, retry_reason = self.budget_limiter.try_acquire(
                    now=time.perf_counter() + self.settings.ai_min_request_interval_seconds,
                    frame_hash=None,
                    intent_version=None,
                )
                if not retry_allowed:
                    raise GeminiInferenceBlockedError(
                        f"Retry blocked by budget guard: {retry_reason}"
                    )

            attempts_made += 1
            if self.metrics:
                self.metrics.increment("ai_requests_attempted")

            try:
                raw_response = await self._invoke_sdk_once(
                    client=client,
                    prepared=prepared,
                    prompt_text=prompt_text,
                )
                break
            except Exception as exc:
                category = classify_gemini_error(exc)
                status_code = getattr(exc, "code", None)
                safe_detail = self._sanitize_error_text(exc)

                if not should_retry_error(category) or attempt_idx >= max_attempts - 1:
                    if self.metrics:
                        self.metrics.increment(f"ai_errors_{category.value}")
                    raise GeminiApiError(
                        f"Gemini API request failed ({category.value}): {safe_detail}",
                        category=category,
                        status_code=(status_code if isinstance(status_code, int) else None),
                    ) from None

                delay = self.settings.ai_retry_base_delay_seconds * (2**attempt_idx)
                jitter = self._jitter_fn(0.0, max(0.05, delay * 0.25))
                if self.metrics:
                    self.metrics.increment("ai_requests_retried")
                self.logger.warning(
                    "Transient Gemini error (%s); retrying attempt %d/%d in %.2fs.",
                    category.value,
                    attempt_idx + 1,
                    self.settings.ai_max_retries,
                    delay + jitter,
                )
                await self._sleep_fn(max(0.0, delay + jitter))

        infer_ms = (time.perf_counter_ns() - infer_start_ns) / 1_000_000.0
        if self.metrics:
            self.metrics.record_latency_ms("gemini_inference", infer_ms)

        prompt_tok, output_tok, total_tok, cached_tok, thoughts_tok = _extract_usage_counts(
            raw_response
        )
        if self.metrics:
            self.metrics.record_provider_token_usage(
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
            )

        structured = _parse_model_output(raw_response)

        # Verify intent currency AFTER network response before finalizing executable commands
        if self.intent_manager is not None and not await self.intent_manager.is_current(
            intent.version
        ):
            if self.metrics:
                self.metrics.increment("ai_responses_stale")
            if raise_on_stale:
                raise StaleIntentError(
                    f"Inference result for intent_version={intent.version} became stale."
                )
            stale_batch = CommandBatch(
                request_id=request_id,
                intent_version=intent.version,
                status=BatchStatus.STALE,
                commands=[],
                explanation="Discarded: instruction changed while Gemini inference was running.",
            )
            return GeminiResponse(
                batch=stale_batch,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
                total_tokens=total_tok,
                cached_tokens=cached_tok,
                thoughts_tokens=thoughts_tok,
                model=self.settings.gemini_model,
                request_id=request_id,
                inference_latency_ms=infer_ms,
                preprocessing_latency_ms=prep_ms,
                is_stale=True,
                attempts=attempts_made,
            )

        batch = CommandBatch.from_model_output(
            structured,
            request_id=request_id,
            intent_version=intent.version,
        )
        self._last_uploaded_signature = upload_signature
        if self.metrics:
            self.metrics.increment("ai_responses_succeeded")

        return GeminiResponse(
            batch=batch,
            prompt_tokens=prompt_tok,
            output_tokens=output_tok,
            total_tokens=total_tok,
            cached_tokens=cached_tok,
            thoughts_tokens=thoughts_tok,
            model=self.settings.gemini_model,
            request_id=request_id,
            inference_latency_ms=infer_ms,
            preprocessing_latency_ms=prep_ms,
            is_stale=False,
            attempts=attempts_made,
        )

    async def close(self) -> None:
        """Close the lazily initialized Gemini SDK client if present."""
        client = self._client
        self._client = None
        if client is not None and hasattr(client, "close"):
            close_res = client.close()
            if asyncio.iscoroutine(close_res):
                await close_res
