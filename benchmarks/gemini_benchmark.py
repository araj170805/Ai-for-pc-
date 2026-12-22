"""Reproducible benchmark for Phase 3 Gemini preprocessing, validation, and mocked pipeline.

Clearly separates local preprocessing/validation/mocked pipeline timings from real
Gemini API latency. Real Gemini latency is explicitly marked as NOT MEASURED unless
the user explicitly opts in with ``--live-api`` (and ``AI_ENABLED=true`` in ``.env``).

Usage:
    .venv\\Scripts\\python.exe benchmarks/gemini_benchmark.py --iterations 50
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import time
from datetime import UTC, datetime
from typing import Any

from app.core.config import AppSettings, load_settings
from app.core.events import ScreenFrame
from app.core.state import ActiveIntent, SessionBudgetLimiter
from app.intelligence.commands import CommandBatch, GeminiStructuredOutput
from app.intelligence.gemini import (
    GeminiClient,
    _parse_model_output,
    prepare_screen_frame_for_api,
)
from PIL import Image


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "avg": round(statistics.fmean(ordered), 4),
        "p50": round(_percentile(ordered, 50.0), 4),
        "p95": round(_percentile(ordered, 95.0), 4),
        "max": round(ordered[-1], 4),
    }


class _FastMockSDK:
    def __init__(self, payload_json: str) -> None:
        self._payload_json = payload_json
        self.aio = type("_Aio", (), {"models": self})()

    async def generate_content(self, **kwargs: Any) -> Any:
        del kwargs
        return type(
            "_Resp",
            (),
            {"text": self._payload_json, "parsed": None, "usage_metadata": None},
        )()


async def run_mocked_benchmark(*, iterations: int) -> dict[str, object]:
    """Measure local image prep, request prep, mocked pipeline, parsing, and Pydantic validation."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    img = Image.new("RGB", (1920, 1080), color=(32, 80, 140))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    payload_json = json.dumps(
        {
            "status": "ready",
            "explanation": "Click target button",
            "commands": [
                {
                    "action": "click",
                    "coordinates": {"x": 640, "y": 420},
                    "confidence": 0.9,
                    "reasoning_summary": "Click OK",
                }
            ],
        }
    )

    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyBenchmarkMockKey1234567890123",
        gemini_model="mock-gemini-model",
        ai_max_calls_per_minute=max(100, iterations + 10),
        ai_max_calls_per_session=max(100, iterations + 10),
        ai_min_request_interval_seconds=0.0,
        frame_max_age_ms=60000,
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=settings.ai_max_calls_per_minute,
        max_calls_per_session=settings.ai_max_calls_per_session,
        min_request_interval_seconds=0.0,
    )
    mock_sdk = _FastMockSDK(payload_json)
    client = GeminiClient(
        settings=settings,
        budget_limiter=limiter,
        client_factory=lambda *a: mock_sdk,
    )

    prep_ms: list[float] = []
    req_prep_ms: list[float] = []
    mock_infer_ms: list[float] = []
    parse_ms: list[float] = []
    pydantic_ms: list[float] = []

    raw_resp_obj = type("_Resp", (), {"text": payload_json, "parsed": None})()
    raw_dict = json.loads(payload_json)

    for idx in range(1, iterations + 1):
        frame = ScreenFrame(
            frame_id=idx,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=1920,
            height=1080,
            monitor_index=1,
            change_score=10.0,
            image_hash=f"bench-hash-{idx}",
            image_bytes=png_bytes,
        )
        intent = ActiveIntent(
            version=idx,
            instruction=f"Click button {idx}",
            created_at_monotonic=time.perf_counter(),
        )

        t0 = time.perf_counter_ns()
        prepared = prepare_screen_frame_for_api(
            frame,
            max_dimension=settings.ai_max_image_dimension,
            jpeg_quality=settings.ai_image_jpeg_quality,
        )
        prep_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        t1 = time.perf_counter_ns()
        _ = client._build_prompt_text(intent=intent, frame=frame, prepared=prepared, context=None)
        req_prep_ms.append((time.perf_counter_ns() - t1) / 1_000_000.0)

        t2 = time.perf_counter_ns()
        _ = await client.infer_actions(frame=frame, intent=intent)
        mock_infer_ms.append((time.perf_counter_ns() - t2) / 1_000_000.0)

        t3 = time.perf_counter_ns()
        _parse_model_output(raw_resp_obj)
        parse_ms.append((time.perf_counter_ns() - t3) / 1_000_000.0)

        t4 = time.perf_counter_ns()
        validated = GeminiStructuredOutput.model_validate(raw_dict)
        _ = CommandBatch.from_model_output(validated, request_id="bench", intent_version=idx)
        pydantic_ms.append((time.perf_counter_ns() - t4) / 1_000_000.0)

    await client.close()

    return {
        "benchmark_mode": "mocked_gemini_pipeline",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "iterations": iterations,
        "source_resolution": "1920x1080",
        "prepared_resolution": f"{prepared.width}x{prepared.height}",
        "png_bytes": len(png_bytes),
        "compressed_jpeg_bytes": prepared.compressed_size_bytes,
        "image_preprocessing_ms": _summary(prep_ms),
        "request_preparation_ms": _summary(req_prep_ms),
        "mocked_inference_pipeline_ms": _summary(mock_infer_ms),
        "response_parsing_ms": _summary(parse_ms),
        "pydantic_validation_ms": _summary(pydantic_ms),
        "real_gemini_api_latency_ms": "NOT MEASURED (mocked SDK used; zero API calls)",
    }


async def run_live_opt_in_once() -> dict[str, object]:
    """Optional single-shot live API latency check (runs ONLY with explicit --live-api)."""
    settings = load_settings(env_file=".env")
    if not settings.ai_enabled:
        raise RuntimeError("Live benchmark requires AI_ENABLED=true in .env.")

    img = Image.new("RGB", (640, 360), color=(24, 48, 96))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    frame = ScreenFrame(
        frame_id=1,
        captured_at_monotonic=time.perf_counter(),
        captured_at_ns=time.perf_counter_ns(),
        width=640,
        height=360,
        monitor_index=1,
        change_score=100.0,
        image_hash="live-opt-in-bench",
        image_bytes=buf.getvalue(),
    )
    intent = ActiveIntent(
        version=1,
        instruction="Return no_op because this is a connectivity check.",
        created_at_monotonic=time.perf_counter(),
    )
    limiter = SessionBudgetLimiter(
        max_calls_per_minute=1,
        max_calls_per_session=1,
        min_request_interval_seconds=0.0,
    )
    client = GeminiClient(settings=settings, budget_limiter=limiter)
    try:
        resp = await client.infer_actions(frame=frame, intent=intent)
        return {
            "benchmark_mode": "live_gemini_single_shot",
            "model": resp.model,
            "inference_latency_ms": round(resp.inference_latency_ms, 3),
            "preprocessing_latency_ms": round(resp.preprocessing_latency_ms, 3),
            "prompt_tokens": resp.prompt_tokens,
            "output_tokens": resp.output_tokens,
            "total_tokens": resp.total_tokens,
            "status": resp.batch.status.value,
        }
    finally:
        await client.close()


def main() -> int:
    """Run local mocked Phase 3 benchmark (or live single-shot only with --live-api)."""
    parser = argparse.ArgumentParser(description="SkyPilot AI Phase 3 Gemini Pipeline Benchmark")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--live-api",
        action="store_true",
        help="Explicit opt-in to run ONE live Gemini API call using .env (consumes quota).",
    )
    args = parser.parse_args()

    if args.live_api:
        print(json.dumps(asyncio.run(run_live_opt_in_once()), indent=2))
        return 0

    print(json.dumps(asyncio.run(run_mocked_benchmark(iterations=args.iterations)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
