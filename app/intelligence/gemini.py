"""Budget-guarded Gemini multimodal intelligence client and payload optimizer."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import random
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from app.core.config import ActionType, AppSettings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter
from app.intelligence.commands import (
    AllowedAppId,
    BatchStatus,
    CommandBatch,
    GeminiStructuredOutput,
    extract_expected_target_process,
)
from app.intelligence.intent import IntentManager
from app.monitoring.logger import REDACTED_PLACEHOLDER, redact_text
from app.monitoring.metrics import MetricsCollector

if TYPE_CHECKING:
    from app.perception.privacy import PrivacyGate


def build_gemini_system_instruction(allowed_actions: tuple[ActionType, ...]) -> str:
    """Build Gemini's system instruction strictly from the configured allowed actions."""
    allowed_csv = ", ".join(action.value for action in allowed_actions)
    launch_guidance = ""
    if ActionType.LAUNCH_APP in allowed_actions:
        app_ids = ", ".join(item.value for item in AllowedAppId)
        launch_guidance = (
            f"When launching an approved application, use action='launch_app' with app_id from: "
            f"{app_ids} (never use Start Menu keyboard macros). "
        )
    return (
        "You are SkyPilot AI's desktop planning module for Windows 11. "
        "Given the current desktop screenshot, the user's instruction, and optional context, "
        "return a JSON CommandBatch matching the provided schema. "
        f"Only emit safe UI actions from: {allowed_csv}. "
        f"{launch_guidance}"
        "Never emit shell commands, file paths to execute, or Python code. "
        "Coordinates must be pixel coordinates in the attached image pixel space "
        "(0 <= x < attached_width, 0 <= y < attached_height). "
        "Do not rescale coordinates to any other screen resolution. "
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
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.request_id = request_id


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
    image_format: str = "jpeg"
    original_width: int = 0
    original_height: int = 0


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
    image_diagnostics: dict[str, Any] = field(default_factory=dict)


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
        out_fmt = (prepared_img.format or "JPEG").lower()
    if out_w <= 0 or out_h <= 0:
        raise MalformedScreenshotError(
            f"Prepared screenshot frame {frame.frame_id} invalid size {out_w}x{out_h}."
        )

    return PreparedImage(
        jpeg_bytes=compressed,
        width=out_w,
        height=out_h,
        original_size_bytes=len(frame.image_bytes),
        compressed_size_bytes=len(compressed),
        sha256_hash=hashlib.sha256(compressed).hexdigest(),
        reencoded=(compressed is not frame.image_bytes),
        image_format=out_fmt,
        original_width=frame.width,
        original_height=frame.height,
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
            f"Attached image resolution: {prepared.width}x{prepared.height}",
            f"Original screen resolution: {frame.width}x{frame.height}",
            (
                f"Coordinate space: return pixel coordinates in the attached image "
                f"pixel space (0 <= x < {prepared.width}, 0 <= y < {prepared.height}). "
                "Do not rescale coordinates to the original screen resolution."
            ),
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
        """Build a Gemini-compatible Schema synchronized strictly with allowed_actions."""
        from google.genai import _transformers, types

        raw_schema = _transformers.t_schema(None, GeminiStructuredOutput)
        if not isinstance(raw_schema, types.Schema):
            return GeminiStructuredOutput
        data = raw_schema.model_dump(exclude_none=True)
        allowed_values = [action.value for action in self.settings.allowed_actions]

        def _sync_and_strip(node: object) -> None:
            if isinstance(node, dict):
                node.pop("additional_properties", None)
                props = node.get("properties")
                if isinstance(props, dict):
                    if "action" in props:
                        action_node = props["action"]
                        if isinstance(action_node, dict) and "enum" in action_node:
                            action_node["enum"] = list(allowed_values)
                        if ActionType.WAIT not in self.settings.allowed_actions:
                            props.pop("wait_ms", None)
                        if ActionType.LAUNCH_APP not in self.settings.allowed_actions:
                            props.pop("app_id", None)
                    for order_key in ("property_ordering", "propertyOrdering"):
                        ordering = node.get(order_key)
                        if isinstance(ordering, list):
                            filtered_ordering = [
                                field_name for field_name in ordering if field_name in props
                            ]
                            if filtered_ordering:
                                node[order_key] = filtered_ordering
                            else:
                                node.pop(order_key, None)
                for val in node.values():
                    _sync_and_strip(val)
            elif isinstance(node, list):
                for item in node:
                    _sync_and_strip(item)

        _sync_and_strip(data)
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
            system_instruction=build_gemini_system_instruction(self.settings.allowed_actions),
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
        raw = re.sub(
            r"(?i)\bbearer\s+([^\s,;\"']+)",
            f"Bearer {REDACTED_PLACEHOLDER}",
            f"{type(exc).__name__}: {exc}",
        )
        return redact_text(
            raw,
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

        request_id = uuid.uuid4().hex
        frame_age_ms = round(frame.age_ms(), 2)
        prep_start_ns = time.perf_counter_ns()
        prepared = prepare_screen_frame_for_api(
            frame,
            max_dimension=self.settings.ai_max_image_dimension,
            jpeg_quality=self.settings.ai_image_jpeg_quality,
        )
        prep_ms = (time.perf_counter_ns() - prep_start_ns) / 1_000_000.0
        if self.metrics:
            self.metrics.record_latency_ms("gemini_image_prep", prep_ms)

        expected_target = extract_expected_target_process(intent.instruction)
        image_diagnostics: dict[str, Any] = {
            "request_id": request_id,
            "frame_id": frame.frame_id,
            "monitor_index": frame.monitor_index,
            "captured_at_monotonic": round(frame.captured_at_monotonic, 6),
            "captured_at_ns": frame.captured_at_ns,
            "frame_age_ms": frame_age_ms,
            "original_dimensions": f"{frame.width}x{frame.height}",
            "resized_dimensions": f"{prepared.width}x{prepared.height}",
            "source_image_dimensions": (prepared.width, prepared.height),
            "original_screen_dimensions": (frame.width, frame.height),
            "expected_target_process": expected_target,
            "encoded_bytes": prepared.compressed_size_bytes,
            "image_format": prepared.image_format,
            "preprocessing_ms": round(prep_ms, 3),
        }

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

        self.logger.info(
            "Submitting multimodal inference request_id=%s frame_id=%d mon=%d "
            "age_ms=%.2f orig=%s resized=%s bytes=%d fmt=%s prep_ms=%.2f",
            request_id,
            frame.frame_id,
            frame.monitor_index,
            frame_age_ms,
            image_diagnostics["original_dimensions"],
            image_diagnostics["resized_dimensions"],
            prepared.compressed_size_bytes,
            prepared.image_format,
            prep_ms,
        )

        client = self._get_or_create_client()
        prompt_text = self._build_prompt_text(
            intent=intent,
            frame=frame,
            prepared=prepared,
            context=context,
        )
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
                        request_id=request_id,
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
                image_diagnostics=image_diagnostics,
            )

        batch = CommandBatch.from_model_output(
            structured,
            request_id=request_id,
            intent_version=intent.version,
            source_image_dimensions=(prepared.width, prepared.height),
            original_screen_dimensions=(frame.width, frame.height),
            expected_target_process=expected_target,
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
            image_diagnostics=image_diagnostics,
        )

    async def close(self) -> None:
        """Close the lazily initialized Gemini SDK client if present."""
        client = self._client
        self._client = None
        self._last_uploaded_signature = None
        if client is not None and hasattr(client, "close"):
            close_res = client.close()
            if asyncio.iscoroutine(close_res):
                await close_res
