# SkyPilot AI Benchmarks

## Screen Perception Benchmark (`benchmarks/screen_benchmark.py`)

`benchmarks/screen_benchmark.py` measures real `time.perf_counter_ns()` and `time.process_time_ns()` performance for `ScreenObserver` + OpenCV change detection + `LatestFrameBuffer`, separating synthetic mock overhead (`--mode mock`) from real Windows desktop capture (`--mode hardware`).

### Commands

```powershell
# Synthetic in-memory benchmark (no display hardware required)
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode mock --iterations 60

# Real Windows MSS desktop capture benchmark
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode hardware --iterations 60
```

### Observed Measurements (2026-12-22, Windows 11, 1920x1080 Primary Monitor, 60 Iterations)

#### Hardware Mode (`--mode hardware --iterations 60 --encode-format jpeg`)
- **Resolution**: `1920x1080` (monitor `1`)
- **Effective FPS**: `35.61`
- **Capture Latency (ms)**: `avg=23.374`, `p50=23.018`, `p95=26.922`, `max=29.268`
- **Processing Latency (ms)**: `avg=3.120`, `p50=2.678`, `p95=3.891`, `max=16.219` (first frame JPEG-encoded; static subsequent frames filtered locally)
- **Wall / CPU Time**: `1.6851s` wall / `1.6875s` CPU
- **Total Published**: `1` (static screen filtered `59` unchanged frames locally)

#### Mock Mode (`--mode mock --iterations 60 --encode-format jpeg`, alternating frames)
- **Resolution**: `1920x1080`
- **Effective FPS**: `93.23`
- **Capture Latency (ms)**: `avg=0.001`, `p50=0.001`, `p95=0.002`, `max=0.004`
- **Processing Latency (ms)**: `avg=10.055`, `p50=9.808`, `p95=12.048`, `max=16.096` (every frame changed & JPEG-encoded)
- **Frame Replacements (`LatestFrameBuffer.dropped_frames`)**: `59` of `60` published

## Audio VAD & Buffer Benchmark (`benchmarks/audio_benchmark.py`)

`benchmarks/audio_benchmark.py` measures real `time.perf_counter_ns()` per-block processing latency across `AudioFrameBuffer`, `VoiceActivityDetector` (`Silero ONNX` or `WebRTC VAD`), and `SpeechSegmenter` using synthetic audio blocks (no microphone activation or Whisper weight downloads).

### Commands

```powershell
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend silero --iterations 200
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend webrtc --iterations 200
```

### Observed Measurements (2026-12-22, Windows 11, CPU Execution, 200 Iterations)

- **Silero VAD ONNX (`--backend silero`, `32 ms` blocks, `6.4s` simulated audio)**:
  - `per_block_latency_ms`: `avg=0.2069`, `p50=0.1895`, `p95=0.2970`, `max=0.6768`
  - `wall_elapsed_s`: `0.0421s` (`151.91x` realtime)
- **WebRTC VAD (`--backend webrtc`, `20 ms` blocks, `4.0s` simulated audio)**:
  - `per_block_latency_ms`: `avg=0.0284`, `p50=0.0214`, `p95=0.0350`, `max=0.7562`
  - `wall_elapsed_s`: `0.0062s` (`648.17x` realtime)

## Planned Benchmarks for Future Phases

1. **Local Whisper Transcription Latency (`LISTEN` Hardware STT)**: End-of-speech to final transcript latency (ms) on real voice utterances for CPU (`int8`) vs CUDA (`float16`).
2. **API Payload Compression (`INFER`)**: Raw frame byte size vs resized/JPEG byte size via `prepare_image_for_api` and provider-reported `usage_metadata` token counts.
3. **Validation Gate Latency (`EXECUTE`)**: `ComputerCommand` + `ActionValidator` timing under stale-version and expired-age cases.

> **Engineering Rule**: Never commit synthetic, extrapolated, or fabricated hardware benchmark numbers. Every hardware metric must come from an executed `--mode hardware` run.
