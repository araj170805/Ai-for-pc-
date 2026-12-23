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

## Gemini Preprocessing & Mocked Pipeline Benchmark (`benchmarks/gemini_benchmark.py`)

`benchmarks/gemini_benchmark.py` measures local image preprocessing, prompt preparation, mocked `GeminiClient.infer_actions()`, JSON parsing, and Pydantic validation latencies using a fast mocked SDK client (**zero real API calls**). Real Gemini network latency is explicitly marked `NOT MEASURED` unless the user opts in manually with `--live-api`.

### Command

```powershell
.venv\Scripts\python.exe benchmarks/gemini_benchmark.py --iterations 50
```

### Observed Measurements (2026-12-22, Windows 11, Mocked SDK, 50 Iterations, 1920x1080 PNG -> 1280x720 JPEG)

- **Payload Size Reduction**: `8594` bytes PNG -> `5686` bytes JPEG (`quality=65`)
- **Image Preprocessing (`prepare_screen_frame_for_api`)**: `avg=68.3887 ms`, `p50=68.3328 ms`, `p95=71.708 ms`, `max=73.6422 ms`
- **Request Preparation (`_build_prompt_text`)**: `avg=0.0214 ms`, `p50=0.0200 ms`, `p95=0.0273 ms`
- **Mocked Inference Pipeline (`infer_actions` end-to-end with mocked SDK)**: `avg=79.9661 ms`, `p50=68.3431 ms`, `p95=72.1783 ms`
- **Response Parsing (`_parse_model_output`)**: `avg=0.0238 ms`, `p50=0.0189 ms`, `p95=0.0478 ms`
- **Pydantic Validation (`GeminiStructuredOutput` -> `CommandBatch`)**: `avg=0.0340 ms`, `p50=0.0292 ms`, `p95=0.0484 ms`
- **Real Gemini API Network Latency**: **NOT MEASURED** (zero live API calls executed)

## Desktop Execution Validation & Mocked Dispatch Benchmark (`benchmarks/execution_benchmark.py`)

`benchmarks/execution_benchmark.py` measures real `time.perf_counter_ns()` latencies for `ActionValidator`, `CoordinateMapper`, mocked `PyAutoGUI` dispatch on the single-thread worker, and end-to-end `ExecutionController.execute_command()` processing (**zero real OS mouse/keyboard input**).

### Command

```powershell
.venv\Scripts\python.exe benchmarks/execution_benchmark.py --iterations 100
```

### Observed Measurements (2026-12-22, Windows 11, Mocked PyAutoGUI, 100 Iterations)

- **Validation Latency (`ActionValidator` + `CoordinateMapper`)**: `avg=0.0090 ms`, `p50=0.0083 ms`, `p95=0.0133 ms`, `max=0.0272 ms`
- **Mocked Dispatch Latency (worker thread handoff + mocked click)**: `avg=0.2052 ms`, `p50=0.1774 ms`, `p95=0.2694 ms`, `max=1.1644 ms`
- **End-to-End `execute_command` Latency**: `avg=0.2169 ms`, `p50=0.1889 ms`, `p95=0.2913 ms`, `max=1.1987 ms`
- **Real OS Automation Latency**: **NOT MEASURED** (mocked PyAutoGUI used)

## Four-Loop Orchestrator Coordination Benchmark (`benchmarks/orchestrator_benchmark.py`)

`benchmarks/orchestrator_benchmark.py` measures real `time.perf_counter_ns()` latencies for cross-loop event delivery (`AsyncEventBus`), `LatestInferenceQueue` coalescing, mocked four-loop cycle throughput (`frame -> instruction -> mocked Gemini -> mocked execution`), and shutdown/cancellation response (**zero live Gemini, microphone, or OS input calls**).

### Command

```powershell
.venv\Scripts\python.exe benchmarks/orchestrator_benchmark.py --iterations 25
```

### Observed Measurements (2026-12-23, Windows 11, Mocked Engines, 25 Iterations)

- **Event Bus Delivery (`AsyncEventBus` publish -> get)**: `avg=0.0029 ms`, `p50=0.0020 ms`, `p95=0.0066 ms`, `max=0.0169 ms`
- **Inference Queue Processing (`LatestInferenceQueue` put -> get)**: `avg=0.0023 ms`, `p50=0.0018 ms`, `p95=0.0041 ms`, `max=0.0087 ms`
- **Mocked Four-Loop Throughput**: `31.43 cycles/sec` (`25` actions executed)
- **Shutdown & Cancellation Latency**: `0.5068 ms`
- **Real Hardware Pipeline Latency**: **NOT MEASURED** (mocked capture/STT/Gemini/PyAutoGUI)

## Phase 6 End-to-End Hardware & Live Latency Status

- **Live Microphone STT Latency**: **NOT MEASURED** (requires manual opt-in via [docs/LIVE_DEMO_GUIDE.md](../docs/LIVE_DEMO_GUIDE.md) Test B).
- **Live Gemini API Network Latency**: **NOT MEASURED** (requires manual opt-in via [docs/LIVE_DEMO_GUIDE.md](../docs/LIVE_DEMO_GUIDE.md) Test C).
- **Live End-to-End Confirmed Notepad Workflow Latency**: **NOT MEASURED** (requires manual opt-in via [docs/LIVE_DEMO_GUIDE.md](../docs/LIVE_DEMO_GUIDE.md) Test D).
- All automated offline stage latencies (`screen_benchmark.py --mode hardware` & `--mode mock`, `audio_benchmark.py`, `gemini_benchmark.py`, `execution_benchmark.py`, `orchestrator_benchmark.py`) remain real `time.perf_counter_ns()` measurements recorded directly on this machine.

> **Engineering Rule**: Never commit synthetic, extrapolated, or fabricated hardware benchmark numbers. Every hardware metric must come from an executed `--mode hardware` or operator-confirmed run.
