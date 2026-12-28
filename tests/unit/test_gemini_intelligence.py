"""Unit tests for Phase 3 Gemini intelligence client, schemas, and budget guards."""

from __future__ import annotations

import asyncio
import io
import json
import time
from dataclasses import dataclass
from typing import Any

import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter, SharedState
from app.intelligence.commands import (
    BatchStatus,
    CommandBatch,
    ComputerCommand,
    Coordinates,
    GeminiStructuredOutput,
    ScrollDirection,
    validate_key_specification,
)
from app.intelligence.gemini import (
    EmptyInstructionError,
    GeminiApiError,
    GeminiClient,
    GeminiErrorCategory,
    GeminiInferenceBlockedError,
    GeminiResponseParseError,
    MalformedScreenshotError,
    MissingScreenshotError,
    StaleIntentError,
    prepare_image_for_api,
    prepare_screen_frame_for_api,
    reject_stale_batch,
)
from app.intelligence.intent import IntentManager
from app.monitoring.metrics import MetricsCollector
from PIL import Image
from pydantic import ValidationError


def _ai_settings(**overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "ai_enabled": True,
        "gemini_api_key": "AIzaSyMockedTestSecretValue1234567890",
        "gemini_model": "gemini-test-model",
        "ai_max_calls_per_minute": 10,
        "ai_max_calls_per_session": 20,
        "ai_min_request_interval_seconds": 0.0,
        "ai_max_image_dimension": 1280,
        "ai_image_jpeg_quality": 65,
        "ai_request_timeout_seconds": 5.0,
        "ai_max_retries": 2,
        "ai_retry_base_delay_seconds": 0.01,
        "frame_max_age_ms": 5000,
    }
    defaults.update(overrides)
    return AppSettings(_env_file=None, **defaults)


def _fresh_frame(image_bytes: bytes, *, frame_id: int = 1, image_hash: str = "h1") -> ScreenFrame:
    return ScreenFrame(
        frame_id=frame_id,
        captured_at_monotonic=time.perf_counter(),
        captured_at_ns=time.perf_counter_ns(),
        width=2000,
        height=1000,
        monitor_index=1,
        change_score=10.0,
        image_hash=image_hash,
        image_bytes=image_bytes,
    )


@dataclass
class _FakeUsage:
    prompt_token_count: int = 310
    candidates_token_count: int = 42
    total_token_count: int = 352
    cached_content_token_count: int = 0
    thoughts_token_count: int = 12


class _FakeSDKModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(len(self.calls), kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result


class _FakeSDKClient:
    def __init__(self, handler: Any) -> None:
        self.models_impl = _FakeSDKModels(handler)
        self.aio = type("_Aio", (), {"models": self.models_impl})()
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.unit
def test_command_schema_validation_for_all_action_types() -> None:
    """Verify strict Pydantic validation for click, type, press_key, scroll, wait."""
    click = ComputerCommand(
        action=ActionType.CLICK,
        coordinates=Coordinates(x=120, y=340),
        confidence=0.92,
        reasoning_summary="Click File menu",
        intent_version=1,
    )
    assert click.x == 120 and click.y == 340

    scroll = ComputerCommand(
        action=ActionType.SCROLL,
        scroll_direction=ScrollDirection.DOWN,
        scroll_amount=300,
        reasoning_summary="Scroll down page",
        intent_version=1,
    )
    assert scroll.scroll_direction == ScrollDirection.DOWN

    wait = ComputerCommand(
        action=ActionType.WAIT,
        wait_ms=500,
        reasoning_summary="Wait for page load",
        intent_version=1,
    )
    assert wait.wait_ms == 500
    assert validate_key_specification("Ctrl + C".replace(" ", "")) == "ctrl+c"

    # Invalid cases: negative coordinates, missing scroll_direction, shell-like press_key, bad wait
    with pytest.raises(ValidationError):
        Coordinates(x=-5, y=10)
    with pytest.raises(ValidationError):
        ComputerCommand(
            action=ActionType.SCROLL,
            scroll_amount=200,
            reasoning_summary="missing direction",
            intent_version=1,
        )
    with pytest.raises(ValidationError):
        ComputerCommand(
            action=ActionType.PRESS_KEY,
            key="rm -rf /",
            reasoning_summary="disallowed shell command",
            intent_version=1,
        )
    with pytest.raises(ValidationError):
        ComputerCommand(
            action=ActionType.WAIT,
            wait_ms=10,
            reasoning_summary="too short",
            intent_version=1,
        )
    with pytest.raises(ValidationError):
        GeminiStructuredOutput(
            status=BatchStatus.NO_OP,
            explanation="already done",
            commands=[],
        ).model_validate(
            {
                "status": "no_op",
                "explanation": "invalid no_op with commands",
                "commands": [
                    {
                        "action": "wait",
                        "wait_ms": 100,
                        "reasoning_summary": "wait",
                    }
                ],
            }
        )


@pytest.mark.unit
def test_image_preprocessing_resizes_skips_redundant_jpeg_and_rejects_malformed(
    sample_png_bytes: bytes,
) -> None:
    """Verify image resizing, JPEG passthrough optimization, and error handling."""
    frame = _fresh_frame(sample_png_bytes)
    prepared = prepare_screen_frame_for_api(frame, max_dimension=800, jpeg_quality=60)
    assert prepared.width == 800
    assert prepared.height == 400
    assert prepared.reencoded is True
    assert prepared.compressed_size_bytes > 0
    assert frame.image_bytes == sample_png_bytes  # Original frame untouched

    # Already-valid JPEG within max_dimension avoids redundant re-encoding
    small_jpeg_bytes = prepare_image_for_api(sample_png_bytes, max_dimension=640, jpeg_quality=75)
    passthru = prepare_image_for_api(small_jpeg_bytes, max_dimension=1280, jpeg_quality=65)
    assert passthru is small_jpeg_bytes

    with pytest.raises(MissingScreenshotError):
        prepare_screen_frame_for_api(None, max_dimension=800, jpeg_quality=60)
    with pytest.raises(MalformedScreenshotError):
        prepare_image_for_api(b"not-an-image", max_dimension=800, jpeg_quality=60)


@pytest.mark.unit
async def test_client_lazy_init_and_valid_structured_response_with_usage(
    sample_png_bytes: bytes,
) -> None:
    """Verify client initializes lazily only on demand and extracts real usage_metadata."""
    settings = _ai_settings()
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    intent = await intent_mgr.submit_instruction("Click the OK button")
    metrics = MetricsCollector(enabled=True)

    payload_json = json.dumps(
        {
            "status": "ready",
            "explanation": "Click the OK button at center-right.",
            "commands": [
                {
                    "action": "click",
                    "coordinates": {"x": 450, "y": 320},
                    "confidence": 0.95,
                    "reasoning_summary": "Click OK button",
                }
            ],
        }
    )

    fake_sdk = _FakeSDKClient(
        lambda n, kw: type(
            "_Resp",
            (),
            {"text": payload_json, "parsed": None, "usage_metadata": _FakeUsage()},
        )()
    )
    factory_calls: list[tuple[str, float]] = []

    def _factory(key: str, timeout: float) -> _FakeSDKClient:
        factory_calls.append((key, timeout))
        return fake_sdk

    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        intent_manager=intent_mgr,
        metrics=metrics,
        client_factory=_factory,
    )
    assert client.is_initialized is False
    assert factory_calls == []

    resp = await client.infer_actions(frame=_fresh_frame(sample_png_bytes), intent=intent)
    assert client.is_initialized is True
    assert len(factory_calls) == 1
    assert resp.batch.status == BatchStatus.READY
    assert resp.batch.intent_version == intent.version
    assert len(resp.batch.commands) == 1
    assert resp.batch.commands[0].coordinates == Coordinates(x=450, y=320)
    assert resp.prompt_tokens == 310
    assert resp.output_tokens == 42
    assert resp.total_tokens == 352
    assert metrics.snapshot()["observed_tokens"] == {"prompt_tokens": 310, "output_tokens": 42}

    await client.close()
    assert fake_sdk.closed is True
    assert client.is_initialized is False


@pytest.mark.unit
async def test_invalid_json_and_empty_instruction_errors(sample_png_bytes: bytes) -> None:
    """Verify invalid model JSON fails Pydantic validation and empty instruction rejects."""
    settings = _ai_settings()
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    fake_sdk = _FakeSDKClient(
        lambda n, kw: type("_Resp", (), {"text": "{bad json", "parsed": None})()
    )
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        client_factory=lambda *a: fake_sdk,
    )

    with pytest.raises(EmptyInstructionError):
        await client.infer_actions(
            frame=_fresh_frame(sample_png_bytes),
            intent=ActiveIntent(
                version=1, instruction="   ", created_at_monotonic=time.perf_counter()
            ),
        )

    with pytest.raises(GeminiResponseParseError, match="invalid JSON"):
        await client.infer_actions(
            frame=_fresh_frame(sample_png_bytes),
            intent=ActiveIntent(
                version=1,
                instruction="Open settings",
                created_at_monotonic=time.perf_counter(),
            ),
        )


@pytest.mark.unit
async def test_duplicate_request_and_concurrent_budget_reservations(
    sample_png_bytes: bytes,
) -> None:
    """Verify duplicate upload blocking and atomic concurrency cap enforcement."""
    settings = _ai_settings(ai_max_calls_per_session=2, ai_max_calls_per_minute=10)
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=2,
        min_request_interval_seconds=0.0,
    )

    async def _slow_ok(n: int, kw: dict[str, Any]) -> Any:
        await asyncio.sleep(0.02)
        return type(
            "_Resp",
            (),
            {
                "text": json.dumps({"status": "no_op", "explanation": "done", "commands": []}),
                "parsed": None,
                "usage_metadata": None,
            },
        )()

    fake_sdk = _FakeSDKClient(_slow_ok)
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        client_factory=lambda *a: fake_sdk,
    )
    frame1 = _fresh_frame(sample_png_bytes, frame_id=1, image_hash="h1")
    intent1 = ActiveIntent(version=1, instruction="Check screen", created_at_monotonic=1.0)

    # First call succeeds; exact duplicate is blocked without hitting SDK
    await client.infer_actions(frame=frame1, intent=intent1)
    assert len(fake_sdk.models_impl.calls) == 1
    with pytest.raises(GeminiInferenceBlockedError, match="identical screenshot"):
        await client.infer_actions(frame=frame1, intent=intent1)
    assert len(fake_sdk.models_impl.calls) == 1

    # Remaining session budget is 1; launch 4 concurrent distinct requests -> only 1 passes!
    tasks = []
    for idx in range(2, 6):
        img = Image.new("RGB", (300, 300), color=(idx * 30, 50, 50))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        f = _fresh_frame(buf.getvalue(), frame_id=idx, image_hash=f"h-{idx}")
        i = ActiveIntent(version=idx, instruction=f"Task {idx}", created_at_monotonic=1.0)
        tasks.append(client.infer_actions(frame=f, intent=i))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    successes = [r for r in results if not isinstance(r, Exception)]
    blocked = [r for r in results if isinstance(r, GeminiInferenceBlockedError)]
    assert len(successes) == 1
    assert len(blocked) == 3
    assert limiter.remaining_session_calls() == 0


@pytest.mark.unit
async def test_retry_limits_timeout_auth_and_quota_redaction(
    sample_png_bytes: bytes,
) -> None:
    """Verify bounded transient retries, immediate auth/quota abort, and secret redaction."""
    secret = "AIzaSyVerySecretTokenValue9876543210"
    settings = _ai_settings(
        gemini_api_key=secret,
        ai_max_retries=2,
        ai_retry_base_delay_seconds=0.001,
    )
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    # 1. Transient errors retry up to max_retries=2 (3 total attempts) then succeed
    limiter1 = SessionBudgetLimiter(
        max_calls_per_minute=20,
        max_calls_per_session=20,
        min_request_interval_seconds=0.0,
    )

    def _flaky_handler(call_num: int, kw: dict[str, Any]) -> Any:
        if call_num < 3:
            raise RuntimeError("503 Service Unavailable")
        return type(
            "_Resp",
            (),
            {
                "text": json.dumps({"status": "no_op", "explanation": "ok", "commands": []}),
                "parsed": None,
                "usage_metadata": None,
            },
        )()

    flaky_sdk = _FakeSDKClient(_flaky_handler)
    client1 = GeminiClient(
        settings=settings,
        budget_limiter=limiter1,
        client_factory=lambda *a: flaky_sdk,
        sleep_fn=_fake_sleep,
        jitter_fn=lambda a, b: 0.0,
    )
    resp = await client1.infer_actions(
        frame=_fresh_frame(sample_png_bytes),
        intent=ActiveIntent(version=1, instruction="Wait", created_at_monotonic=1.0),
    )
    assert resp.attempts == 3
    assert len(sleep_calls) == 2

    # 2. Auth failure stops on attempt 1 and redacts secret from error message
    limiter2 = SessionBudgetLimiter(
        max_calls_per_minute=20,
        max_calls_per_session=20,
        min_request_interval_seconds=0.0,
    )

    def _auth_fail(call_num: int, kw: dict[str, Any]) -> Any:
        raise RuntimeError(f"401 UNAUTHENTICATED for key {secret}")

    auth_sdk = _FakeSDKClient(_auth_fail)
    client2 = GeminiClient(
        settings=settings,
        budget_limiter=limiter2,
        client_factory=lambda *a: auth_sdk,
        sleep_fn=_fake_sleep,
    )
    with pytest.raises(GeminiApiError) as exc_auth:
        await client2.infer_actions(
            frame=_fresh_frame(sample_png_bytes),
            intent=ActiveIntent(version=1, instruction="Click", created_at_monotonic=1.0),
        )
    assert exc_auth.value.category == GeminiErrorCategory.AUTH
    assert len(auth_sdk.models_impl.calls) == 1
    assert secret not in str(exc_auth.value)

    # 3. Quota error stops on attempt 1; Timeout retries up to limit then fails cleanly
    limiter3 = SessionBudgetLimiter(
        max_calls_per_minute=20,
        max_calls_per_session=20,
        min_request_interval_seconds=0.0,
    )
    quota_sdk = _FakeSDKClient(lambda n, kw: (_ for _ in ()).throw(RuntimeError("429 quota")))
    client3 = GeminiClient(
        settings=settings,
        budget_limiter=limiter3,
        client_factory=lambda *a: quota_sdk,
        sleep_fn=_fake_sleep,
    )
    with pytest.raises(GeminiApiError) as exc_quota:
        await client3.infer_actions(
            frame=_fresh_frame(sample_png_bytes),
            intent=ActiveIntent(version=1, instruction="Click", created_at_monotonic=1.0),
        )
    assert exc_quota.value.category == GeminiErrorCategory.QUOTA_EXCEEDED
    assert len(quota_sdk.models_impl.calls) == 1

    limiter4 = SessionBudgetLimiter(
        max_calls_per_minute=20,
        max_calls_per_session=20,
        min_request_interval_seconds=0.0,
    )
    timeout_sdk = _FakeSDKClient(lambda n, kw: (_ for _ in ()).throw(TimeoutError("timed out")))
    client4 = GeminiClient(
        settings=settings,
        budget_limiter=limiter4,
        client_factory=lambda *a: timeout_sdk,
        sleep_fn=_fake_sleep,
        jitter_fn=lambda a, b: 0.0,
    )
    with pytest.raises(GeminiApiError) as exc_to:
        await client4.infer_actions(
            frame=_fresh_frame(sample_png_bytes),
            intent=ActiveIntent(version=1, instruction="Click", created_at_monotonic=1.0),
        )
    assert exc_to.value.category == GeminiErrorCategory.TIMEOUT
    assert len(timeout_sdk.models_impl.calls) == 3


@pytest.mark.unit
async def test_instruction_change_during_inference_marks_batch_stale(
    sample_png_bytes: bytes,
) -> None:
    """Verify mid-flight voice interruption marks old Gemini result STALE and rejects it."""
    settings = _ai_settings()
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    state = SharedState(budget_limiter=limiter)
    intent_mgr = IntentManager(state=state)
    intent_v1 = await intent_mgr.submit_instruction("Open Notepad")

    async def _interrupting_sdk(call_num: int, kw: dict[str, Any]) -> Any:
        # Simulate user speaking a new instruction while Gemini API request is in flight
        await intent_mgr.submit_instruction("Cancel, open Calculator")
        return type(
            "_Resp",
            (),
            {
                "text": json.dumps(
                    {
                        "status": "ready",
                        "explanation": "Click Notepad icon",
                        "commands": [
                            {
                                "action": "click",
                                "coordinates": {"x": 100, "y": 100},
                                "reasoning_summary": "Click Notepad",
                            }
                        ],
                    }
                ),
                "parsed": None,
                "usage_metadata": _FakeUsage(),
            },
        )()

    fake_sdk = _FakeSDKClient(_interrupting_sdk)
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        intent_manager=intent_mgr,
        client_factory=lambda *a: fake_sdk,
    )

    resp = await client.infer_actions(frame=_fresh_frame(sample_png_bytes), intent=intent_v1)
    assert resp.is_stale is True
    assert resp.batch.status == BatchStatus.STALE
    assert resp.batch.commands == []
    assert state.intent_version == 2

    with pytest.raises(StaleIntentError):
        reject_stale_batch(resp.batch, current_intent_version=state.intent_version)
    with pytest.raises(StaleIntentError):
        reject_stale_batch(
            CommandBatch(intent_version=1, status=BatchStatus.READY, commands=[]),
            current_intent_version=2,
        )


@pytest.mark.unit
def test_gemini_response_schema_omits_unsupported_additional_properties() -> None:
    """Wire Schema omits additional_properties while local Pydantic still forbids extras."""
    client = GeminiClient(
        settings=_ai_settings(),
        budget_limiter=SessionBudgetLimiter(
            max_calls_per_minute=6,
            max_calls_per_session=10,
            min_request_interval_seconds=0.0,
        ),
    )
    wire_schema = client._build_response_schema()
    dumped = wire_schema.model_dump(exclude_none=True)

    def _has_key(node: object, target: str) -> bool:
        if isinstance(node, dict):
            if target in node:
                return True
            return any(_has_key(v, target) for v in node.values())
        if isinstance(node, list):
            return any(_has_key(item, target) for item in node)
        return False

    assert _has_key(dumped, "additional_properties") is False
    assert _has_key(dumped, "additionalProperties") is False
    assert "status" in dumped["properties"]
    assert "commands" in dumped["properties"]


@pytest.mark.unit
async def test_image_diagnostics_prompt_coordinate_space_and_signature_reset(
    caplog: pytest.LogCaptureFixture,
    sample_png_bytes: bytes,
) -> None:
    """GeminiClient records safe image diagnostics, prompt scale, and resets on close()."""
    import logging

    secret = "AIzaSyDiagSecretMustNeverLog123456"
    settings = _ai_settings(
        gemini_api_key=secret,
        ai_max_image_dimension=1000,
        ai_image_jpeg_quality=70,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    fake_sdk = _FakeSDKClient(
        lambda n, kw: type(
            "_Resp",
            (),
            {
                "text": json.dumps({"status": "no_op", "explanation": "ok", "commands": []}),
                "parsed": None,
                "usage_metadata": _FakeUsage(),
            },
        )()
    )
    logger = logging.getLogger("test.gemini.diag")
    caplog.set_level(logging.INFO, logger="test.gemini.diag")
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        logger=logger,
        client_factory=lambda *a: fake_sdk,
    )
    frame = _fresh_frame(sample_png_bytes, frame_id=7, image_hash="diag-hash")
    intent = ActiveIntent(version=1, instruction="Check screen", created_at_monotonic=1.0)

    resp = await client.infer_actions(frame=frame, intent=intent)
    diag = resp.image_diagnostics
    assert diag["request_id"] == resp.request_id
    assert diag["frame_id"] == 7
    assert diag["monitor_index"] == 1
    assert diag["original_dimensions"] == "2000x1000"
    assert diag["resized_dimensions"] == "1000x500"
    assert diag["image_format"] == "jpeg"
    assert diag["encoded_bytes"] > 0
    assert diag["frame_age_ms"] >= 0.0
    assert diag["preprocessing_ms"] >= 0.0

    sent_prompt = str(fake_sdk.models_impl.calls[0]["contents"][1])
    assert "Original screen resolution: 2000x1000" in sent_prompt
    assert "Attached image resolution: 1000x500" in sent_prompt
    assert "attached image pixel space (0 <= x < 1000, 0 <= y < 500)" in sent_prompt
    assert resp.batch.source_image_dimensions == (1000, 500)
    assert resp.batch.original_screen_dimensions == (2000, 1000)
    assert secret not in caplog.text
    assert "request_id=" in caplog.text

    await client.close()
    assert client._last_uploaded_signature is None


def _assert_schema_ordering_consistent(node: object) -> None:
    """Assert every dict schema node keeps property_ordering aligned with existing properties."""
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            for order_key in ("property_ordering", "propertyOrdering"):
                ordering = node.get(order_key)
                if ordering is not None:
                    assert isinstance(ordering, list)
                    assert all(field in props for field in ordering), (
                        f"{order_key} contains field(s) missing from properties: "
                        f"{[f for f in ordering if f not in props]}"
                    )
        for val in node.values():
            _assert_schema_ordering_consistent(val)
    elif isinstance(node, list):
        for item in node:
            _assert_schema_ordering_consistent(item)


@pytest.mark.unit
async def test_gemini_schema_and_system_instruction_sync_with_allowed_actions(
    sample_png_bytes: bytes,
) -> None:
    """Gemini system instruction and response schema must match configured allowed_actions."""
    settings_no_wait = _ai_settings(
        allowed_actions=(ActionType.CLICK, ActionType.TYPE, ActionType.PRESS_KEY),
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=10,
        max_calls_per_session=10,
        min_request_interval_seconds=0.0,
    )
    fake_sdk = _FakeSDKClient(
        lambda n, kw: type(
            "_Resp",
            (),
            {
                "text": json.dumps({"status": "no_op", "explanation": "ok", "commands": []}),
                "parsed": None,
                "usage_metadata": _FakeUsage(),
            },
        )()
    )
    client = GeminiClient(
        settings=settings_no_wait,
        budget_limiter=limiter,
        client_factory=lambda *a: fake_sdk,
    )
    await client.infer_actions(
        frame=_fresh_frame(sample_png_bytes, frame_id=1),
        intent=ActiveIntent(version=1, instruction="Click ok", created_at_monotonic=1.0),
    )
    sent_config = fake_sdk.models_impl.calls[0]["config"]
    sys_text = str(sent_config.system_instruction)
    assert "click, type, press_key" in sys_text
    assert "wait" not in sys_text
    assert "launch_app" not in sys_text

    schema_dump = sent_config.response_schema.model_dump(exclude_none=True)
    _assert_schema_ordering_consistent(schema_dump)
    cmd_node = schema_dump["properties"]["commands"]["items"]
    cmd_props = cmd_node["properties"]
    assert cmd_props["action"]["enum"] == ["click", "type", "press_key"]
    assert "wait_ms" not in cmd_props
    assert "app_id" not in cmd_props
    assert "wait_ms" not in cmd_node["property_ordering"]
    assert "app_id" not in cmd_node["property_ordering"]
    assert cmd_node["required"] == ["action", "reasoning_summary"]
    assert cmd_node["property_ordering"] == [
        "action",
        "coordinates",
        "text",
        "key",
        "scroll_direction",
        "scroll_amount",
        "confidence",
        "reasoning_summary",
    ]
    await client.close()

    # With launch_app enabled (and wait omitted), app_id nullable enum stays & wait_ms pruned.
    settings_launch = _ai_settings(
        allowed_actions=(
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.TYPE,
            ActionType.PRESS_KEY,
            ActionType.SCROLL,
            ActionType.LAUNCH_APP,
        ),
    )
    client_launch = GeminiClient(
        settings=settings_launch,
        budget_limiter=limiter,
        client_factory=lambda *a: fake_sdk,
    )
    schema_launch = client_launch._build_response_schema().model_dump(exclude_none=True)
    _assert_schema_ordering_consistent(schema_launch)
    launch_cmd_node = schema_launch["properties"]["commands"]["items"]
    props_launch = launch_cmd_node["properties"]
    assert props_launch["action"]["enum"] == [
        "click",
        "double_click",
        "type",
        "press_key",
        "scroll",
        "launch_app",
    ]
    assert "wait_ms" not in props_launch
    assert "wait_ms" not in launch_cmd_node["property_ordering"]
    assert props_launch["app_id"]["nullable"] is True
    assert props_launch["app_id"]["enum"] == ["chrome", "notepad", "calculator"]
    assert "app_id" in launch_cmd_node["property_ordering"]
    assert launch_cmd_node["required"] == ["action", "reasoning_summary"]
    await client_launch.close()

    # With both wait and launch_app enabled, all fields remain in original relative order.
    settings_all = _ai_settings(
        allowed_actions=(
            ActionType.CLICK,
            ActionType.TYPE,
            ActionType.WAIT,
            ActionType.LAUNCH_APP,
        ),
    )
    client_all = GeminiClient(
        settings=settings_all,
        budget_limiter=limiter,
        client_factory=lambda *a: fake_sdk,
    )
    schema_all = client_all._build_response_schema().model_dump(exclude_none=True)
    _assert_schema_ordering_consistent(schema_all)
    all_cmd_node = schema_all["properties"]["commands"]["items"]
    assert "wait_ms" in all_cmd_node["properties"]
    assert "wait_ms" in all_cmd_node["property_ordering"]
    assert "app_id" in all_cmd_node["properties"]
    assert "app_id" in all_cmd_node["property_ordering"]
    assert schema_all["properties"]["commands"]["items"]["properties"]["coordinates"][
        "property_ordering"
    ] == ["x", "y"]
    await client_all.close()
