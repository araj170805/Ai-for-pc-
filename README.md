# SkyPilot AI

**Safe, Local-First Multimodal Desktop AI Agent for Windows 11**

SkyPilot AI is an asynchronous Windows 11 computer-use agent engineered around **four concurrent `asyncio` loops** (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`). It perceives desktop screen changes locally via MSS/OpenCV, transcribes voice commands locally via VAD + `faster-whisper`, reasons over compressed screenshots via budget-guarded Google Gemini, and executes only strictly validated, operator-confirmed mouse and keyboard actions.

> **Current Status (Phases 0–7)**: All four engines, `Orchestrator` integration, fail-closed `PrivacyGate`, Win32 DPI/monitor geometry validation, `--interactive` CLI, and `--demo-mock` offline walkthrough are `IMPLEMENTED` and verified with offline QA (`pytest`, `ruff`). Live AI (`AI_ENABLED=false`), microphone (`AUDIO_ENABLED=false`), and desktop control (`EXECUTION_ENABLED=false`) remain disabled by default. Combined live 4-loop hardware+Gemini+OS execution is **NOT LIVE VERIFIED** until manually opted in via [docs/LIVE_DEMO_GUIDE.md](docs/LIVE_DEMO_GUIDE.md).

### 60-Second Reviewer Walkthrough (Zero Cost, Zero OS Risk)

```powershell
# 1. Verify safe default configuration (secrets redacted, AI/mic/execution OFF)
.venv\Scripts\python.exe main.py --check-config

# 2. Run offline mocked 4-loop Notepad walkthrough (zero hardware, zero Gemini API cost)
.venv\Scripts\python.exe main.py --demo-mock

# 3. Run full automated QA suite & linter
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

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

### Implemented in Phases 1–6 (Hardened Four-Loop Agent & Interactive Runner)
- **Local Screen Perception (`app/perception/screen.py`)**: `ScreenObserver` with Windows monitor selection, dedicated single-thread `mss.MSS()` GDI worker, `time.perf_counter_ns()` timestamps/latencies, monotonic `frame_id`, OpenCV BGRA->grayscale conversion, downsampled `absdiff` change detection (`UNCHANGED`, `MINOR`, `SIGNIFICANT`), duplicate-frame skipping, conditional JPEG encoding, and `LatestFrameBuffer` publishing.
- **Local Voice Perception (`app/perception/audio.py`, `app/perception/vad.py`)**: `AudioObserver` requiring explicit activation (`AUDIO_ENABLED=true` or interactive/CLI opt-in), non-blocking `sounddevice.InputStream` capture, thread-safe bounded `AudioFrameBuffer` (drop-oldest on saturation), local VAD (`Silero ONNX` via `onnxruntime` primary / `webrtcvad` fallback), stateful `SpeechSegmenter` (pre-roll, min-speech, silence hysteresis, post-roll, max segment duration), lazy-loaded `faster-whisper` (`SpeechTranscriber` on CPU `int8` default or optional CUDA `float16` with automatic CPU fallback), hallucination/duplicate filtering, and `IntentManager` integration updating `SharedState.intent_version`.
- **Live Local Demos (`main.py`)**:
  - `--observe-demo`: captures real Windows desktop frames until `Ctrl+C` (no Gemini, no desktop execution).
  - `--list-audio-devices`: lists local microphone input devices safely without recording.
  - `--listen-demo`: prompts for explicit microphone activation (or `--activate-mic`), runs local VAD + `faster-whisper`, and displays transcripts + latencies without executing commands or calling cloud APIs.
- **Benchmarks (`benchmarks/screen_benchmark.py`, `benchmarks/audio_benchmark.py`)**: Reproducible `time.perf_counter_ns()` benchmarks for screen perception (`--mode mock` / `--mode hardware`) and local VAD/buffer pipeline (`--backend silero` / `--backend webrtc`).
- **Validated Configuration (`app/core/config.py`)**: Pydantic v2 `BaseSettings` loading `.env` with bounds checking, `SecretStr` API key protection, credential requirement checks when `AI_ENABLED=true`, and `safe_summary()` redaction.
- **Full Four-Loop Concurrent Coordinator (`app/core/orchestrator.py`)**: `Orchestrator` (`start()`, `stop()`, `run()`, `request_shutdown()`, `emergency_stop()`, `snapshot_metrics()`) runs `OBSERVE`, `LISTEN`, `INFER`, and `EXECUTE` concurrently with bounded `LatestInferenceQueue` (cap=1 coalescing), `BoundedBatchQueue` (cap=4 drop-oldest), `AsyncEventBus` (cap=64), instruction-before-frame support, stale batch/inference invalidation on new `intent_version`, recoverable capture error restarts, and worker-thread uncertainty protection on cancellation.
- **Safe Windows Desktop Execution (`app/execution/`)**: `ExecutionController` dispatches validated `CommandBatch` actions sequentially on a single dedicated worker thread with explicit per-command lifecycle states (`PROPOSED`, `AWAITING_CONFIRMATION`, `APPROVED`, `RUNNING`, `COMPLETED`, `REJECTED`, `CANCELLED`, `FAILED`, `UNCERTAIN`), single-use confirmation binding with `CONFIRMATION_TIMEOUT_SECONDS` (cancellable on Windows console), live `PrivacyGate` re-verification before every dispatch, duplicate `command_id` blocking, `pyautogui.FAILSAFE = True` enforced, DPI/multi-monitor `CoordinateMapper` uncertainty rejection, `ActionValidator` 8-gate safety checks, dry-run validation (`--execute-dry-run`), `BatchExecutionReport.partial_execution` tracking, and `EmergencyStopController` (non-GUI Win32 hotkey monitor transitioning `Orchestrator` cleanly to `EMERGENCY_STOPPED`). `EXECUTION_ENABLED=false` and `REQUIRE_ACTION_CONFIRMATION=true` remain default.
- **Secret-Redacting Monitoring & Persistent Audit Log (`app/monitoring/`)**: `SecretRedactingFilter` log scrubbing, optional JSON logging, `time.perf_counter()` / `time.perf_counter_ns()` stage metrics, and rotating JSON-lines local audit logging (`AuditLogger` in `app/monitoring/audit.py`, writing to `artifacts/skypilot_audit.jsonl` with secrets, typed text, audio, screenshots, and window titles redacted/omitted).
- **Benchmarks (`benchmarks/screen_benchmark.py`, `benchmarks/audio_benchmark.py`, `benchmarks/gemini_benchmark.py`, `benchmarks/execution_benchmark.py`, `benchmarks/orchestrator_benchmark.py`)**: Reproducible `time.perf_counter_ns()` benchmarks for screen capture, local VAD/buffering, mocked Gemini pipeline, mocked execution, and mocked four-loop orchestration.

- **Sensitive-Window & UAC Privacy Gate (`app/perception/privacy.py`)**: `PrivacyGate` evaluates Win32 foreground windows (`GetForegroundWindow`, `QueryFullProcessImageNameW`, `OpenInputDesktop`), blocks password managers, auth/banking titles, UAC prompts, and unknown windows fail-closed before Gemini inference, redacts window titles in logs/events, and resumes automatically once a safe foreground window returns.
- **Win32 Monitor & DPI Validation (`app/execution/coordinates.py`)**: `WindowsMonitorDiscovery` queries `EnumDisplayMonitors`, `GetMonitorInfoW`, and `GetDpiForMonitor` non-destructively; `CoordinateMapper` distinguishes physical vs logical dimensions and rejects mixed-DPI or mid-flight topology changes instead of clicking ambiguously.
- **Unified Interactive Runner (`main.py --interactive`)**: Explicit capability opt-in flags (`--enable-screen`, `--enable-audio`, `--enable-ai`, `--enable-execution`, `--dry-run`, `--instruction`) paired with mandatory per-capability prompts, redacted config banner, emergency-stop notice, per-action confirmation (`REQUIRE_ACTION_CONFIRMATION=true`), and post-execution visual change verification.

### Pending Manual Live Opt-In Verification
- Interactive live session validation combining live microphone STT, live Gemini API, and confirmed Windows Notepad typing simultaneously (follow [docs/LIVE_DEMO_GUIDE.md](docs/LIVE_DEMO_GUIDE.md); never run automatically).
- Multi-monitor mixed-DPI testing on physical heterogeneous display hardware (verified via mocked Win32 topologies).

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
| **Voice Perception** | `sounddevice`, `faster-whisper`, `webrtcvad-wheels` (CPU `int8` default + optional CUDA `float16`) | Active in `.venv` (`voice` extra installed) |
| **Multimodal AI** | `google-genai` (`3.12.0`, Gemini API) | Active in `.venv` (`ai` extra installed) |
| **Desktop Automation** | `pyautogui` (`0.9.54`, `FAILSAFE=True`) + Win32 `ctypes` emergency hotkey | Active in `.venv` (`automation` extra installed) |
| **Monitoring & QA** | `logging`, `time.perf_counter`, `pytest`, `pytest-asyncio`, `pytest-mock`, `ruff` | Active in `.venv` |

---

## Architecture Overview

```mermaid
flowchart TD
    Screen["Windows 11 Display"] -->|"IMPLEMENTED: MSS + OpenCV Diff"| Observe["OBSERVE Loop (ScreenObserver)"]
    Mic["Microphone"] -->|"IMPLEMENTED: sounddevice + VAD + faster-whisper"| Listen["LISTEN Loop (AudioObserver)"]
    Observe -->|"LatestFrameBuffer (cap=1)"| Privacy{"PrivacyGate (Win32 + UAC)"}
    Privacy -->|"Safe"| State["SharedState & SessionBudgetLimiter"]
    Privacy -->|"Sensitive / Unknown"| Pause["Pause Inference (Redact Logs)"]
    Listen -->|"intent_version++"| State
    State -->|"Fresh frame + active intent"| Infer["INFER Loop (LatestInferenceQueue)"]
    Infer -->|"IMPLEMENTED: Resize + JPEG + Rate Guard"| Gemini["Gemini API (Opt-In)"]
    Gemini -->|"Pydantic CommandBatch"| Validator["ActionValidator + DPI/Topology Check"]
    State -->|"intent_version & screen bounds"| Validator
    Validator -->|"BoundedBatchQueue"| Execute["EXECUTE Loop (Confirmed PyAutoGUI FAILSAFE=True)"]
    Execute -->|"Windows 11 Input"| Desktop["Desktop Outcome -> Re-Verify Frame"]
```

### Four-Loop Explanation

1. **`OBSERVE` (`app/perception/screen.py`)**: Captures desktop frames at configured FPS, computes local change ratio, and pushes changed frames into `LatestFrameBuffer`.
2. **`LISTEN` (`app/perception/audio.py`, `app/perception/vad.py`)**: Captures microphone audio on explicit opt-in via `sounddevice`, buffers blocks in bounded `AudioFrameBuffer`, segments speech with Silero ONNX / WebRTC VAD, transcribes locally with `faster-whisper` (CPU `int8` fallback or optional CUDA `float16`), and updates `SharedState.intent_version` only for validated non-duplicate instructions.
3. **`INFER` (`app/intelligence/gemini.py`, `app/intelligence/commands.py`)**: Wakes on frame/intent events, enforces `AI_ENABLED`, cooldowns, rate/session caps, and payload deduplication, prepares resized JPEG payloads (`prepare_screen_frame_for_api`), requests structured `GeminiStructuredOutput` via `google-genai`, checks mid-flight `intent_version`, and stamps authoritative `CommandBatch` objects.
4. **`EXECUTE` (`app/execution/`)**: Validates every command through `ActionValidator` and `CoordinateMapper` (allowlist, age, intent version, DPI/bounds certainty, confirmation, emergency stop), executes sequentially via `ExecutionController` (`MouseExecutor` / `KeyboardExecutor` on a single worker with `FAILSAFE=True`), supports `dry_run=True`, and supports independent `EmergencyStopController` cancellation + input release.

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
│   │   ├── privacy.py
│   │   ├── screen.py
│   │   └── vad.py
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── commands.py
│   │   ├── gemini.py
│   │   └── intent.py
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── controller.py
│   │   ├── coordinates.py
│   │   ├── emergency.py
│   │   ├── keyboard.py
│   │   ├── mouse.py
│   │   ├── results.py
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
│   ├── README.md
│   ├── audio_benchmark.py
│   ├── execution_benchmark.py
│   ├── gemini_benchmark.py
│   ├── orchestrator_benchmark.py
│   └── screen_benchmark.py
├── artifacts/
│   └── .gitkeep
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT.md
│   ├── LIVE_DEMO_GUIDE.md
│   ├── PHASE_1_AUDIT.md
│   ├── PHASE_2_DESIGN.md
│   ├── PHASE_3_DESIGN.md
│   ├── PHASE_4_DESIGN.md
│   ├── PHASE_5_DESIGN.md
│   ├── PHASE_6_DESIGN.md
│   ├── SECURITY.md
│   └── SECURITY_REVIEW.md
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

Install the complete foundation, QA, vision, voice, Gemini SDK, and Windows automation dependencies:

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[all,dev]"
```

> **Note on Whisper Model Weights & Optional CUDA**: `faster-whisper` lazily downloads model weights (e.g., `base`, ~145 MB) from Hugging Face on the first live transcription unless already cached locally (`WHISPER_LOCAL_FILES_ONLY=true` disables downloads). CPU `int8` works out of the box; `WHISPER_DEVICE=cuda` (`float16`) requires compatible NVIDIA cuBLAS/cuDNN runtime libraries and automatically falls back to CPU `int8` when `WHISPER_DEVICE=auto`.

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

# List available local microphones (does not record audio)
.venv\Scripts\python.exe main.py --list-audio-devices

# Run live local voice perception demo (prompts for explicit mic activation; no AI or execution)
.venv\Scripts\python.exe main.py --listen-demo

# Run non-interactive 10-second voice demo with explicit opt-in flag
.venv\Scripts\python.exe main.py --listen-demo --activate-mic --duration 10

# Validate a sample desktop batch safely in dry-run mode (no OS mouse/keyboard IO)
.venv\Scripts\python.exe main.py --execute-dry-run

# Offline 9-step fallback demo (mocked screen + Gemini + PyAutoGUI; safe for evaluators)
.venv\Scripts\python.exe main.py --demo-mock

# Unified interactive runner (all engines disabled by default unless opted in & confirmed)
.venv\Scripts\python.exe main.py --interactive
.venv\Scripts\python.exe main.py --interactive --enable-screen --enable-ai --dry-run --instruction "Type Hello from SkyPilot into the open Notepad window."
.venv\Scripts\python.exe main.py --interactive --enable-screen --enable-audio --enable-ai --enable-execution --duration 30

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
.venv\Scripts\python.exe -m pytest tests/integration/test_screen_hardware_smoke.py -m hardware -s

# Run opt-in real Windows microphone hardware smoke test (captures brief sample in memory only)
$env:SKYPILOT_RUN_HARDWARE_TESTS="1"
.venv\Scripts\python.exe -m pytest tests/integration/test_audio_hardware_smoke.py -m hardware -s

# Run opt-in Phase 4 display geometry / FAILSAFE dry-run smoke test
$env:SKYPILOT_RUN_HARDWARE_TESTS="1"
.venv\Scripts\python.exe -m pytest tests/integration/test_execution_hardware_smoke.py -m hardware -s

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

# Local VAD + audio buffer latency benchmark (Silero ONNX / WebRTC, no mic required)
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend silero --iterations 200
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend webrtc --iterations 200

# Mocked Gemini preprocessing, parsing, and Pydantic validation benchmark (zero API cost)
.venv\Scripts\python.exe benchmarks/gemini_benchmark.py --iterations 50

# Mocked Phase 4 validation, dispatch, and end-to-end execution benchmark
.venv\Scripts\python.exe benchmarks/execution_benchmark.py --iterations 100

# Mocked Phase 5 four-loop orchestrator coordination benchmark
.venv\Scripts\python.exe benchmarks/orchestrator_benchmark.py --iterations 25
```

See [benchmarks/README.md](benchmarks/README.md) for measurement methodology and recorded results.

---

## Safety Architecture

SkyPilot AI isolates untrusted screen context and LLM outputs from Windows OS input behind six defensive layers:

1. **Opt-In Defaults**: `AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`, and `REQUIRE_ACTION_CONFIRMATION=true`. Enabling AI never enables desktop execution.
2. **Capture-Bound Privacy Gate (`app/perception/privacy.py`)**: Checks foreground Win32 process/title and UAC secure desktops (`OpenInputDesktop`) before & after screen capture, stamps `ScreenFrame.privacy_checked`/`privacy_allowed`, revalidates immediately before Gemini transmission inside both `Orchestrator` and `GeminiClient`, fails closed (`PRIVACY_FAIL_CLOSED=true`), and never logs blocked window titles.
3. **API Credit Protection (`SessionBudgetLimiter`)**: Atomically enforces per-minute caps, session caps, cooldown intervals, image resizing + JPEG compression, request deduplication, and zero retries on `AUTH`/`QUOTA_EXCEEDED` errors.
4. **Intent Versioning & Stale Rejection (`IntentManager`)**: Speaking a new voice/CLI command increments `intent_version`, cancels in-flight inference, and rejects older queued batches or commands exceeding `MAX_COMMAND_AGE_MS`.
5. **Pre-Execution Firewall & DPI Certainty (`ActionValidator` + `CoordinateMapper`)**: Enforces `ComputerCommand` (`extra="forbid"` — zero shell or `eval`/`exec`), explicit action/key allowlists, physical vs logical screen bounds, mixed-DPI and mid-flight monitor topology-change rejection (`WindowsMonitorDiscovery`), `pyautogui.FAILSAFE=True`, and single-worker sequential dispatch with `finally` modifier release.
6. **Out-of-Band Emergency Stop (`EmergencyStopController`)**: Non-GUI Win32 emergency hotkey (`ctrl+alt+shift+escape`) + `Ctrl+C` halts queued commands immediately, releases held buttons/modifiers, and marks mid-flight worker cancellations as uncertain (`execution_uncertain_in_flight`) to block further dispatch.

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/SECURITY_REVIEW.md](docs/SECURITY_REVIEW.md) for full details.

---

## Current Implementation Status, Limitations & Roadmap

- **Current Status**: Core engines, 4-loop `Orchestrator`, terminal session-budget latch (`SessionBudgetLimiter.is_session_budget_exhausted`), `ExecutionLifecycleState` (`CANCELLED` vs `UNCERTAIN` vs `EMERGENCY_STOPPED` separation), rotating `AuditLogger`, `PrivacyGate`, Win32 DPI/monitor discovery, `--interactive` CLI with post-execution outcome verification, and `--demo-mock` offline walkthrough are `IMPLEMENTED` and `TESTED` via offline QA (`126 passed, 3 skipped`).
- **Verification Split**:
  - **Offline & Mocked QA (Verified)**: `126 passed` unit/integration tests, `3` skipped opt-in hardware smoke tests, `ruff check .` (`0` errors), `ruff format --check .` (`80` files formatted), `uv pip check` (`66` packages compatible), `--check-config`, `--demo-mock`, and `--execute-dry-run`.
  - **Live Hardware/API Checks Partially Verified**: Individual live screen (`Test A`), Gemini model discovery + `gemini-3.5-flash-lite` inference (`Tests C1/C2`), confirmed Notepad execution + screen verify (`Test D`), and emergency stop (`Test E`) passed earlier; live mic/Whisper (`Test B`) and simultaneous 4-loop runs (`Test H2` / `H2-R2`) are **PARTIAL / NOT FULL E2E LIVE VERIFIED** (full combined live voice -> Gemini -> Notepad confirmed execution still requires a live operator session per [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)).
- **Known Limitations**:
  - Physical mixed-DPI multi-monitor hardware could not be tested on this single-panel `1920x1080` (`120 DPI`) Windows 11 laptop; mixed-DPI rejection is verified with mocked Win32 monitor snapshots.
  - Cancelling an `asyncio.Task` cannot interrupt a synchronous Win32/PyAutoGUI call already inside the worker thread; `Orchestrator` marks such interruptions uncertain and blocks any further dispatch.
  - Mean absolute pixel difference (`SCREEN_CHANGE_THRESHOLD`) can classify small localized UI edits as `minor` if total screen area changed is small.
  - `faster-whisper` requires downloading model weights (~145 MB for `base`) on first live transcription unless pre-cached.
- **Next Verification / Improvements**:
  1. Run Manual Tests A–E in [docs/LIVE_DEMO_GUIDE.md](docs/LIVE_DEMO_GUIDE.md) against a harmless Notepad window on your hardware.
  2. Add user-curated domain lists for internal corporate apps via `PRIVACY_BLOCKED_APPS` / `PRIVACY_BLOCKED_TITLE_PATTERNS` as needed.

---

## Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, 4-loop concurrency, Mermaid diagrams, and 18-point API cost protection architecture.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Windows 11 installation, dependency extras, permissions, DPI behavior, and troubleshooting guide.
- [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) — Zero-cost offline evaluator demo (`--demo-mock`) and scoped live demonstration guide.
- [docs/TEST_REPORT.md](docs/TEST_REPORT.md) — Final QA validation summary, exact test/lint counts, security checks, and live-verification scope.
- [docs/LIVE_DEMO_GUIDE.md](docs/LIVE_DEMO_GUIDE.md) — Step-by-step manual test procedures A–E and harmless Notepad demo workflow.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — Developer setup, VS Code config, and local QA reference.
- [docs/SECURITY.md](docs/SECURITY.md) — Credential hygiene, privacy boundaries, and desktop safety gates.
- [docs/SECURITY_REVIEW.md](docs/SECURITY_REVIEW.md) — Phase 6 defense-in-depth security review and known limitations.
- [AGENTS.md](AGENTS.md) — Engineering rules for future coding agent sessions.
