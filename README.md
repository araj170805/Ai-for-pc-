# SkyPilot AI

**Real-time Multimodal Computer-Use AI Agent Foundation for Windows 11**

SkyPilot AI is an asynchronous, safety-first Python engineering foundation for a desktop AI agent that observes the Windows 11 screen, listens to live voice instructions locally, reasons over desktop state with Google Gemini, and dispatches strictly validated mouse and keyboard actions.

> **Current Milestone**: **Phase 1 — Local Screen Perception Engine (`IMPLEMENTED`)** on top of the validated project foundation. Live Windows desktop capture (`MSS`) and OpenCV local change detection are working locally with zero Gemini API calls, microphone access, or mouse/keyboard execution. Voice transcription, Gemini inference, PyAutoGUI automation, and full 4-loop orchestration remain `PLANNED`.

---

## Problem Statement

Most prototype computer-use agents couple screen capture, speech recognition, LLM inference, and GUI automation inside a single blocking loop. That causes three production failures:

1. **Stale Actions**: Queued screenshots and slow LLM responses cause clicks against UI elements that have already moved or closed.
2. **Runaway API Cost**: Streaming uncompressed screenshots continuously to a multimodal API burns quota and credits within minutes.
3. **Unsafe Desktop Control**: Executing unvalidated coordinates or unconstrained model outputs on a live OS risks destructive clicks, stuck modifier keys, or arbitrary command execution.

## What the System Does

SkyPilot AI establishes a four-loop concurrent architecture (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`) on `asyncio` with:

- **Latest-frame-wins buffering** (`LatestFrameBuffer`) so inference always operates on the newest screen state instead of a stale backlog.
- **Intent versioning & interruption handling** (`SharedState` + `IntentManager`) so speaking a new instruction immediately invalidates older commands.
- **Strict API budget protection** (`SessionBudgetLimiter` + Pillow resize/JPEG compression) with `AI_ENABLED=false` by default.
- **Pre-execution firewall** (`ActionValidator` + `ComputerCommand`) enforcing action allowlists, command age limits, screen coordinate bounds, confirmation gates, and emergency stop (`EXECUTION_ENABLED=false` by default).

---

## Core Features

### Implemented in Phase 1 (Screen Perception Engine + Foundation)
- **Local Screen Perception (`app/perception/screen.py`)**: `ScreenObserver` with Windows monitor selection, dedicated single-thread `mss.MSS()` GDI worker, `time.perf_counter_ns()` timestamps/latencies, monotonic `frame_id`, OpenCV BGRA->grayscale conversion, downsampled `absdiff` change detection (`UNCHANGED`, `MINOR`, `SIGNIFICANT`), duplicate-frame skipping, conditional JPEG encoding, and `LatestFrameBuffer` publishing.
- **Live Local Observation Demo (`main.py --observe-demo`)**: Captures real Windows desktop frames until `Ctrl+C`, reporting frame ID, resolution, FPS, change classification, capture/processing latency, and buffer replacement count without touching Gemini or desktop input.
- **Screen Benchmark (`benchmarks/screen_benchmark.py`)**: Reproducible `time.perf_counter_ns()` benchmark supporting separated `--mode mock` and `--mode hardware` runs.
- **Validated Configuration (`app/core/config.py`)**: Pydantic v2 `BaseSettings` loading `.env` with bounds checking, `SecretStr` API key protection, credential requirement checks when `AI_ENABLED=true`, and `safe_summary()` redaction.
- **Four-Loop Coordinator Skeleton (`app/core/orchestrator.py`)**: Lifecycle management, graceful cancellation, and `emergency_stop()` with input release hooks.
- **Latest-Frame-Wins & Bounded Event Bus (`app/core/events.py`)**: Single-slot `LatestFrameBuffer` and bounded drop-oldest `AsyncEventBus`.
- **Intent Versioning & Budget Guard (`app/core/state.py`)**: Thread/async-safe `SessionBudgetLimiter` enforcing session caps, per-minute sliding windows, cooldown intervals, and `(frame_hash, intent_version)` deduplication.
- **Strict Action Schema & Safety Validator (`app/intelligence/commands.py`, `app/execution/validator.py`)**: Closed `ActionType` allowlist (`click`, `double_click`, `type`, `press_key`, `scroll`), coordinate bounds, age expiration, stale-version rejection, and confirmation gates.
- **API Payload Optimization & Error Classifier (`app/intelligence/gemini.py`)**: Pillow aspect-preserving resize + JPEG compression and retry classification (never retrying `401`/`403` auth or `429` quota errors).
- **Secret-Redacting Monitoring (`app/monitoring/`)**: `SecretRedactingFilter` log scrubbing, optional JSON logging, and `time.perf_counter()` / `time.perf_counter_ns()` stage metrics without fabricated token counts.

### Planned for Upcoming Milestones
- Live microphone VAD + local `faster-whisper` transcription with CPU fallback (`LISTEN`).
- Live `google-genai` multimodal reasoning + `usage_metadata` capture (`INFER`).
- Live `PyAutoGUI` mouse/keyboard dispatch with `FAILSAFE=True` (`EXECUTE`).
- Full four-loop integration inside `Orchestrator`.

---

## Key Engineering Challenges

1. **Latency vs. Cost Trade-off**: Filtering static screens locally via grayscale diffing and compressing frames before API calls while keeping interactive responsiveness.
2. **Concurrency & Interruptions**: Canceling or rejecting commands from an older `intent_version` when the user changes instructions mid-flight.
3. **Zero-Trust OS Automation**: Ensuring no shell commands, arbitrary Python code, expired actions, or out-of-bounds clicks can reach the Windows desktop.
4. **Windows 11 Compatibility**: Handling DPI/screen dimensions, local microphone permissions, and optional NVIDIA CUDA vs CPU fallback cleanly.

---

## Technology Stack

| Layer | Technologies | Status |
| :--- | :--- | :--- |
| **Core Runtime** | Python 3.12 (`>=3.11,<3.14`), `asyncio`, `pydantic`, `pydantic-settings`, `python-dotenv` | Active in `.venv` |
| **Screen Perception** | `mss`, `opencv-python`, `numpy`, `pillow` | Active in `.venv` (`vision` extra installed) |
| **Voice Perception** | `sounddevice`, `faster-whisper` (CPU fallback + optional CUDA) | `voice` extra defined |
| **Multimodal AI** | `google-genai` (Gemini API) | `ai` extra defined |
| **Desktop Automation** | `pyautogui` | `automation` extra defined |
| **Monitoring & QA** | `logging`, `time.perf_counter`, `pytest`, `pytest-asyncio`, `pytest-mock`, `ruff` | Active in `.venv` |

---

## Architecture Overview

```mermaid
flowchart TD
    Screen["Windows 11 Display"] -->|"IMPLEMENTED: MSS + OpenCV Diff"| Observe["OBSERVE Loop (ScreenObserver)"]
    Mic["Microphone"] -->|"PLANNED: sounddevice + faster-whisper"| Listen["LISTEN Loop"]
    Observe -->|"LatestFrameBuffer (size 1)"| State["SharedState & SessionBudgetLimiter"]
    Listen -->|"intent_version++"| State
    State -->|"Fresh frame + active intent"| Infer["INFER Loop"]
    Infer -->|"Resize + JPEG + Rate Guard"| Gemini["PLANNED: Gemini API"]
    Gemini -->|"Pydantic ComputerCommand"| Validator["ActionValidator"]
    State -->|"intent_version & screen bounds"| Validator
    Validator -->|"Validated action"| Execute["EXECUTE Loop"]
    Execute -->|"PLANNED: PyAutoGUI"| Desktop["Windows 11 Input"]
```

### Four-Loop Explanation

1. **`OBSERVE` (`app/perception/screen.py`)**: Captures desktop frames at configured FPS, computes local change ratio, and pushes changed frames into `LatestFrameBuffer`.
2. **`LISTEN` (`app/perception/audio.py`)**: Captures microphone audio and transcribes locally with `faster-whisper` (CPU `int8` fallback or optional CUDA), advancing `SharedState.intent_version`.
3. **`INFER` (`app/intelligence/gemini.py`)**: Wakes on frame/intent events, enforces `AI_ENABLED`, cooldowns, rate/session caps, and deduplication, prepares resized JPEG payloads, and requests structured `CommandBatch` outputs.
4. **`EXECUTE` (`app/execution/`)**: Validates every command through `ActionValidator` (allowlist, age, intent version, coordinates, confirmation, emergency stop) before dispatching mouse/keyboard events.

### Data Flow

```mermaid
flowchart LR
    Capture["Screen Capture"] --> LocalDiff{"Change >= Threshold?"}
    LocalDiff -->|"No"| Ignore["Drop Locally"]
    LocalDiff -->|"Yes"| Buffer["LatestFrameBuffer"]
    Buffer --> Guard{"AI Enabled & Budget OK?"}
    Guard -->|"No"| Skip["Skip & Count"]
    Guard -->|"Yes"| Prep["JPEG Resize & Compress"]
    Prep --> Model["Gemini Model"]
    Model --> Schema["ComputerCommand Schema"]
    Schema --> Safety["ActionValidator Gate"]
    Safety --> Dispatch["Mouse / Keyboard Executor"]
```

---

## Folder Structure

```text
skypilot-ai/
├── app/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── events.py
│   │   ├── orchestrator.py
│   │   └── state.py
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── audio.py
│   │   └── screen.py
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── commands.py
│   │   ├── gemini.py
│   │   └── intent.py
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── keyboard.py
│   │   ├── mouse.py
│   │   └── validator.py
│   └── monitoring/
│       ├── __init__.py
│       ├── logger.py
│       └── metrics.py
├── tests/
│   ├── conftest.py
│   ├── unit/
│   └── integration/
├── benchmarks/
│   └── README.md
├── artifacts/
│   └── .gitkeep
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT.md
│   └── SECURITY.md
├── .env.example
├── .gitignore
├── AGENTS.md
├── main.py
├── pyproject.toml
├── README.md
├── requirements-dev.txt
└── requirements.txt
```

---

## Windows 11 Setup & Installation

### Prerequisites
- Windows 11 (64-bit)
- Python 3.11 or 3.12 (`>=3.11,<3.14` supported)
- `uv` (recommended) or `pip`, plus `git`

### Virtual Environment Setup

Using `uv` (provisions project-local Python 3.12 without altering system Python):

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
```

### Dependency Installation

Install the foundation, QA, and Phase 1 vision dependencies (`mss` + `opencv-python`, no large ML models or CUDA binaries):

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[vision,dev]"
```

When ready to implement and run live capture, voice, Gemini, and desktop automation:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
```

### `.env` Configuration & Gemini API Setup

1. Create your local `.env` file from the template:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Keep `AI_ENABLED=false` and `EXECUTION_ENABLED=false` during setup and offline testing.
3. When ready to connect Gemini:
   - Create an API key in [Google AI Studio](https://aistudio.google.com/).
   - Check the live list of currently available models for your API key in Google AI Studio or via:
     ```powershell
     Invoke-RestMethod "https://generativelanguage.googleapis.com/v1beta/models?key=$env:GEMINI_API_KEY" | Select-Object -ExpandProperty models | Select-Object name
     ```
   - Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`. Never assume an API call is free without verifying your project's quota and billing tier in Google AI Studio.

---

## Running, Testing, and Benchmarking

### Application Startup Commands

```powershell
# Validate configuration and print redacted summary
.venv\Scripts\python.exe main.py --check-config

# Run foundation dry-run startup (AI and execution disabled by default)
.venv\Scripts\python.exe main.py

# Run live local screen observation demo until Ctrl+C (no Gemini, no automation)
.venv\Scripts\python.exe main.py --observe-demo

# Run bounded 2-second screen observation demo on primary monitor
.venv\Scripts\python.exe main.py --observe-demo --duration 2 --monitor 1

# Emit structured JSON logs
.venv\Scripts\python.exe main.py --json-logs
```

Example `--observe-demo` output observed on Windows 11 (`1920x1080`, monitor 1):

```text
Starting SkyPilot AI local screen observation demo (monitor=1, target_fps=10, threshold=2.0%). Press Ctrl+C to stop.
[frame=0001] 1920x1080 mon=1 | fps= 7.88 | CHANGED  (significant, 100.00%) | cap= 25.79ms proc= 16.62ms | replaced=0
[frame=0002] 1920x1080 mon=1 | fps= 9.22 | FILTERED (unchanged  ,   0.00%) | cap= 24.52ms proc=  2.51ms | replaced=0
[frame=0003] 1920x1080 mon=1 | fps= 9.29 | FILTERED (unchanged  ,   0.00%) | cap= 22.43ms proc=  2.53ms | replaced=0
[frame=0004] 1920x1080 mon=1 | fps= 9.55 | FILTERED (unchanged  ,   0.00%) | cap= 24.68ms proc=  2.26ms | replaced=0

Observation summary: captured=4, published=1, unchanged=3, minor=0, significant=1, replaced=0, effective_fps=9.94, avg_cap=24.35ms, avg_proc=5.98ms
```

### Testing & Linting Commands

```powershell
# Run automated unit + integration test suite (mocked hardware/API, zero API cost)
.venv\Scripts\python.exe -m pytest

# Run opt-in real Windows display hardware smoke test
$env:SKYPILOT_RUN_HARDWARE_TESTS="1"
.venv\Scripts\python.exe -m pytest -m hardware -s

# Run Ruff lint and formatting checks
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

### Benchmark Commands

```powershell
# Synthetic in-memory OpenCV + buffer pipeline benchmark (no display dependency)
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode mock --iterations 60

# Real Windows MSS desktop capture benchmark
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode hardware --iterations 60
```

See [benchmarks/README.md](benchmarks/README.md) for measurement methodology and recorded results.

---

## Security Considerations

- `.env` is ignored by `.gitignore`; `.env.example` holds no secrets.
- API keys are stored in `SecretStr` and scrubbed by `SecretRedactingFilter` across logs and configuration errors.
- AI-generated shell execution and `eval`/`exec` are prohibited by schema (`ComputerCommand`).
- Desktop automation is disabled by default (`EXECUTION_ENABLED=false`) and requires confirmation (`REQUIRE_ACTION_CONFIRMATION=true`).
- Full details are documented in [docs/SECURITY.md](docs/SECURITY.md).

---

## Current Implementation Status, Limitations & Roadmap

- **Current Status**: Phase 1 (`ScreenObserver` local MSS capture + OpenCV change detection + `LatestFrameBuffer` + CLI demo + reproducible benchmarks) and the core foundation/safety architecture are `IMPLEMENTED` and `TESTED`. Live voice STT (`LISTEN`), Gemini inference (`INFER`), PyAutoGUI dispatch (`EXECUTE`), and full 4-loop orchestration remain `PLANNED`.
- **Known Limitations**:
  - `ScreenObserver` operates standalone (`main.py --observe-demo`); wiring it into `Orchestrator._observe_loop()` is deferred until the remaining loops are ready.
  - Mean absolute pixel difference (`SCREEN_CHANGE_THRESHOLD`) can classify small localized UI edits (e.g., a 1-character text change or small icon toggle) as `minor` if total screen area changed is small, while full-screen scrolling triggers `significant`.
  - `mss` captures physical pixels; Windows per-monitor DPI scaling (e.g., 125%/150%) will need coordinate normalization when `EXECUTE` is implemented.
- **Future Improvements**:
  1. Implement `sounddevice` + `faster-whisper` local voice pipeline (`LISTEN`).
  2. Implement `google-genai` structured output client with real `usage_metadata` logging (`INFER`).
  3. Implement `PyAutoGUI` execution with confirmation UI/hotkey, DPI calibration, and emergency-stop global hotkey (`EXECUTE`).
  4. Wire all four loops together inside `Orchestrator`.

---

## Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, 4-loop concurrency, Mermaid diagrams, and 18-point API cost protection architecture.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — Windows 11 environment setup, VS Code config, testing, and troubleshooting.
- [docs/SECURITY.md](docs/SECURITY.md) — Credential hygiene, privacy boundaries, and desktop safety gates.
- [AGENTS.md](AGENTS.md) — Engineering rules for future coding agent sessions.
