"""Unit tests for Orchestrator lifecycle, metrics, and perception boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.config import AppSettings
from app.core.orchestrator import Orchestrator
from app.core.state import AgentLifecycleState
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import AudioCaptureError, VoiceListener
from app.perception.screen import ScreenObserver, compute_mean_abs_diff_percent


@pytest.mark.unit
async def test_orchestrator_run_and_emergency_stop(
    safe_default_settings: AppSettings,
) -> None:
    """Verify four-loop orchestrator starts, shuts down, and handles emergency stop."""
    orchestrator = Orchestrator(settings=safe_default_settings, enable_screen_loop=False)
    await orchestrator.run(duration_seconds=0.05)
    assert orchestrator.state.lifecycle_state == AgentLifecycleState.STOPPED

    await orchestrator.emergency_stop("unit_test_abort")
    assert orchestrator.state.lifecycle_state == AgentLifecycleState.EMERGENCY_STOPPED
    assert orchestrator.state.emergency_stop_event.is_set() is True
    assert orchestrator.state.emergency_stop_reason == "unit_test_abort"


@pytest.mark.unit
def test_metrics_collector_records_real_latency_and_tokens() -> None:
    """Verify perf_counter measurements and provider token accumulation."""
    metrics = MetricsCollector(enabled=True)
    with metrics.measure_latency("frame_diff"):
        _ = sum(range(100))

    summary = metrics.get_stage_summary("frame_diff")
    assert summary is not None
    assert summary.count == 1
    assert summary.last_ms >= 0.0

    metrics.record_provider_token_usage(prompt_tokens=120, output_tokens=30)
    snap = metrics.snapshot()
    assert snap["observed_tokens"] == {"prompt_tokens": 120, "output_tokens": 30}


@pytest.mark.unit
async def test_perception_boundaries_support_cpu_fallback_and_defer_voice_io(
    safe_default_settings: AppSettings,
) -> None:
    """Verify local diff helpers, ScreenObserver diff math, and deferred VoiceListener."""
    prev = np.zeros((10, 10), dtype=np.uint8)
    curr = np.full((10, 10), 255, dtype=np.uint8)
    assert compute_mean_abs_diff_percent(prev, prev) == 0.0
    assert compute_mean_abs_diff_percent(prev, curr) == 100.0

    observer = ScreenObserver(settings=safe_default_settings)
    assert observer.should_publish_frame(5.0) is True
    assert observer.should_publish_frame(0.5) is False

    listener = VoiceListener(settings=safe_default_settings)
    assert listener.resolve_whisper_runtime(cuda_available=False) == ("cpu", "int8")
    assert listener.resolve_whisper_runtime(cuda_available=True) == ("cuda", "float16")
    with pytest.raises(AudioCaptureError, match="AUDIO_ENABLED=false"):
        await listener.listen_once()
