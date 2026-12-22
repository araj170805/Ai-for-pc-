"""Reproducible benchmark for local audio buffering and VAD processing latency.

Measures real CPU timing (`time.perf_counter_ns()`) for ``AudioFrameBuffer``,
``VoiceActivityDetector`` (Silero ONNX and WebRTC VAD), and ``SpeechSegmenter``
on synthetic audio blocks without activating the microphone or downloading
Whisper weights.

Usage:
    .venv\\Scripts\\python.exe benchmarks/audio_benchmark.py --backend silero --iterations 200
    .venv\\Scripts\\python.exe benchmarks/audio_benchmark.py --backend webrtc --iterations 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime

import numpy as np
from app.core.config import AppSettings, VadBackend
from app.perception.audio import AudioFrame, AudioFrameBuffer
from app.perception.vad import SpeechSegmenter, VoiceActivityDetector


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


def run_vad_benchmark(*, backend: str, iterations: int) -> dict[str, object]:
    """Measure per-block (32ms @ 16kHz) buffering + VAD + segmentation latency."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    block_ms = 32 if backend == "silero" else 20
    samples_per_block = int(16000 * (block_ms / 1000.0))

    settings = AppSettings(
        _env_file=None,
        audio_sample_rate=16000,
        audio_block_duration_ms=block_ms,
        vad_backend=VadBackend(backend),
        vad_threshold=0.5,
    )
    buf = AudioFrameBuffer(maxsize=settings.audio_queue_size)
    vad = VoiceActivityDetector(settings=settings)
    segmenter = SpeechSegmenter(settings=settings, vad=vad)

    t = np.linspace(0.0, block_ms / 1000.0, num=samples_per_block, endpoint=False)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Warm up ONNX / VAD backend once before measuring steady-state block latency
    _ = vad.detect(tone, sample_rate=16000)

    latencies_ms: list[float] = []
    wall_start_ns = time.perf_counter_ns()
    cpu_start_ns = time.process_time_ns()

    for idx in range(1, iterations + 1):
        ts_ns = wall_start_ns + (idx * block_ms * 1_000_000)
        frame = AudioFrame(
            frame_id=idx,
            samples=tone,
            sample_rate=16000,
            channels=1,
            captured_at_ns=ts_ns,
            captured_at_monotonic=ts_ns / 1_000_000_000.0,
        )
        t0 = time.perf_counter_ns()
        buf.push_threadsafe(frame)
        popped = buf.pop_nowait()
        assert popped is not None
        _ = segmenter.process_block(
            popped.samples,
            sample_rate=popped.sample_rate,
            timestamp_ns=popped.captured_at_ns,
        )
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    wall_s = max(1e-9, (time.perf_counter_ns() - wall_start_ns) / 1_000_000_000.0)
    cpu_s = max(0.0, (time.process_time_ns() - cpu_start_ns) / 1_000_000_000.0)
    sorted_lat = sorted(latencies_ms)
    audio_seconds = iterations * (block_ms / 1000.0)

    return {
        "benchmark_mode": "synthetic_vad_pipeline",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "vad_backend": vad.backend_name,
        "iterations": iterations,
        "block_duration_ms": block_ms,
        "simulated_audio_s": round(audio_seconds, 3),
        "wall_elapsed_s": round(wall_s, 4),
        "cpu_elapsed_s": round(cpu_s, 4),
        "realtime_factor": round(audio_seconds / wall_s, 2),
        "per_block_latency_ms": {
            "avg": round(statistics.fmean(sorted_lat), 4),
            "p50": round(_percentile(sorted_lat, 50.0), 4),
            "p95": round(_percentile(sorted_lat, 95.0), 4),
            "max": round(sorted_lat[-1], 4),
        },
    }


def main() -> int:
    """Parse CLI arguments and run the synthetic VAD pipeline benchmark."""
    parser = argparse.ArgumentParser(description="SkyPilot AI Audio VAD Pipeline Benchmark")
    parser.add_argument("--backend", choices=("silero", "webrtc"), default="silero")
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(run_vad_benchmark(backend=args.backend, iterations=args.iterations), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
