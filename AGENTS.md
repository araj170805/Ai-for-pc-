# AGENTS.md — SkyPilot AI Engineering Guide

Read this file completely before modifying any code, configuration, tests, or documentation in **SkyPilot AI**.

---

## 1. Project Objective

SkyPilot AI is a real-time multimodal computer-use AI agent for **Windows 11** built as an engineering project for **Scogo AI**. It observes the desktop screen, listens to live voice commands locally, reasons over screen + intent via Google Gemini, and executes strictly validated mouse and keyboard operations across four concurrent `asyncio` loops:

- `OBSERVE` — Screen capture + local change detection (`LatestFrameBuffer`)
- `LISTEN` — Microphone capture + local Whisper transcription (`IntentManager`)
- `INFER` — Budget-guarded multimodal Gemini reasoning (`GeminiClient`)
- `EXECUTE` — Pre-execution safety validation + desktop dispatch (`ActionValidator`)

---

## 2. Technology Stack

- **Language / Runtime**: Python 3.12 (`.venv` via `uv`, compatible with Python `>=3.11,<3.14`)
- **Core & Validation**: `asyncio`, `pydantic`, `pydantic-settings`, `python-dotenv`, `numpy`, `pillow`
- **Screen Perception (`vision` extra — active in `.venv`)**: `mss`, `opencv-python`
- **Voice Perception (`voice` extra — active in `.venv`)**: `sounddevice`, `faster-whisper`, `webrtcvad-wheels` (CPU `int8` fallback required; CUDA optional)
- **Multimodal AI (`ai` extra — active in `.venv`)**: `google-genai` (`3.12.0`)
- **Desktop Automation (`automation` extra — active in `.venv`)**: `pyautogui` (`0.9.54`, `FAILSAFE=True` mandatory)
- **QA & Tooling**: `pytest`, `pytest-asyncio`, `pytest-mock`, `ruff`, `git`

---

## 3. Folder Conventions

```text
app/
├── core/          # Config, shared state, event/buffer primitives, 4-loop orchestrator
├── perception/    # Screen capture (MSS/OpenCV) and audio/STT (sounddevice/faster-whisper)
├── intelligence/  # Pydantic command schemas, intent versioning, Gemini client & payload prep
├── execution/     # Pre-execution ActionValidator, mouse and keyboard dispatchers
└── monitoring/    # Secret-redacting logging and perf_counter latency/event metrics
tests/
├── unit/          # Fast hardware-independent tests using mocks
└── integration/   # Component wiring tests without live Gemini or live mouse/keyboard IO
benchmarks/        # Reproducible latency & payload benchmark scripts (no fake numbers)
artifacts/         # Runtime/test output directory (contents git-ignored except .gitkeep)
docs/              # ARCHITECTURE.md, DEVELOPMENT.md, SECURITY.md
```

- Keep all application source code inside `app/` and entrypoint in `main.py` at the project root.
- Do not create empty placeholder files; every module must have clear docstrings, typed contracts, and explicit `TODO` markers for deferred milestones.

---

## 4. Architecture Rules

1. **Four-Loop Separation**: Never couple screen capture, audio transcription, Gemini inference, or GUI execution into blocking synchronous chains.
2. **No Unbounded Queues**: Real-time frames must use `LatestFrameBuffer` (capacity = 1, latest-frame-wins). Event queues must be bounded.
3. **Intent Versioning & Stale Rejection**: Every new voice command increments `SharedState.intent_version`. `ActionValidator` must reject commands with outdated `intent_version` or expired `created_at_monotonic` age.
4. **No Arbitrary Sleep Coordination**: Use `asyncio.Event`, `asyncio.wait_for`, and task cancellation rather than blind `time.sleep` or polling loops.
5. **CPU Fallback Required**: Optional NVIDIA GPU acceleration must never prevent CPU execution.
6. **Windows MSS GDI Thread Affinity**: `ScreenObserver` must run `mss.MSS()` initialization, `grab()`, and `close()` on a single dedicated worker thread (`max_workers=1`) so Windows GDI handles never cross threads, and must release resources in `finally:` on cancellation.
7. **Three-Tier Change Filtering**: `app/perception/screen.py` must classify frames as `UNCHANGED`, `MINOR`, or `SIGNIFICANT` on downsampled grayscale arrays and skip full-frame encoding on unchanged/minor frames.
8. **Explicit Microphone Privacy & Bounded Audio**: `AudioObserver` (`app/perception/audio.py`) must remain disabled unless `AUDIO_ENABLED=true` or explicit CLI opt-in is given, must never run VAD/Whisper inside PortAudio callbacks, must bound buffering via `AudioFrameBuffer`, and must update `SharedState.intent_version` only for validated non-duplicate instructions.

---

## 5. Coding Standards & Type Hints

- Follow **PEP 8** enforced by **Ruff** (`line-length = 100`).
- **Type Hints Required**: Every function, method, parameter, and return type must be annotated (`from __future__ import annotations`).
- **Docstrings**: Every module, class, and public function must have a concise, accurate docstring.
- **Small Modular Functions**: Prefer shallow nesting, early returns, and single-responsibility helpers.
- **No Silent Exception Swallowing**: Never write bare `except: pass` or discard errors silently. Log or propagate with sanitized context.

---

## 6. Security & Desktop Safety Rules

- `EXECUTION_ENABLED` must default to `false`.
- `REQUIRE_ACTION_CONFIRMATION` must default to `true`.
- Never execute AI-generated shell commands or arbitrary `eval`/`exec` Python code.
- Every desktop action must validate against `ComputerCommand` (Pydantic `extra="forbid"`), `ActionValidator` (allowlist, key/text safety, screen dimensions, command age, intent version, emergency stop, confirmation gate), and `CoordinateMapper` (rejecting uncertain DPI/aspect mappings).
- Never disable `pyautogui.FAILSAFE`; keep `pyautogui.FAILSAFE = True` before every live dispatch, run automation sequentially on a single dedicated worker thread, and release held modifiers/buttons in `finally` blocks.
- Always provide an emergency stop path (`EmergencyStopController` / `Orchestrator.emergency_stop`) independent of any GUI event loop.
- Keep `PRIVACY_GATE_ENABLED=true` and `PRIVACY_FAIL_CLOSED=true` by default via `PrivacyGate` (`app/perception/privacy.py`); never log sensitive window titles and always pause `INFER` on UAC/unknown/blocked windows.
- Reuse `WindowsMonitorDiscovery` (`app/execution/coordinates.py`) cleanly without changing Windows display resolution or DPI settings programmatically; reject mixed-DPI or mid-flight topology changes.
- In `--interactive` mode (`main.py`), never auto-enable screen, microphone, AI, or execution; require explicit flags plus explicit confirmation prompts.

---

## 7. Environment Variables & API Credit Protection

- `.env` must **never** be committed to Git; `.env.example` must **never** contain real secrets.
- `GEMINI_API_KEY` must use `SecretStr` and be registered with `SecretRedactingFilter`. Never print or log API keys, and never include credentials in exception messages.
- `AI_ENABLED` must default to `false`.
- Never call Gemini during application startup, during `pytest`, or on static unchanged frames.
- Enforce `SessionBudgetLimiter` atomically **before** any Gemini SDK call: session cap, per-minute rate limit, cooldown interval, and `(frame_hash, intent_version)` + compressed payload deduplication.
- Never initialize `google.genai.Client` when `AI_ENABLED=false`; never fall back silently to another paid model; never upload raw microphone audio to Gemini.
- Always parse Gemini responses into `GeminiStructuredOutput` and stamp authoritative `intent_version` / `created_at_monotonic` locally into `CommandBatch`, rejecting stale results if `IntentManager.is_current()` changed mid-flight.
- Resize and JPEG-compress images via `prepare_screen_frame_for_api` / `prepare_image_for_api` before submission (skipping redundant JPEG re-encoding when already within `AI_MAX_IMAGE_DIMENSION`).
- Never retry `AUTH` or `QUOTA_EXCEEDED` errors repeatedly; use bounded exponential backoff with jitter (`AI_MAX_RETRIES=2`) only for `TRANSIENT` / `TIMEOUT` failures.
- Do not hardcode unverified Gemini model names or claim API calls are free.

---

## 8. Testing, Linting & Anti-Fake Rules

### Commands

```powershell
# Run all tests
.venv\Scripts\python.exe -m pytest

# Run lint and format checks
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .

# Validate configuration safely (no API calls, no desktop actions)
.venv\Scripts\python.exe main.py --check-config
```

### Strict Rules

- **No Fake Implementations**: Do not pretend stubbed or `NotImplementedError` boundaries are working live features. Clearly label `IMPLEMENTED` vs `PLANNED`.
- **No Fake Benchmarks or Token Counts**: Never invent token numbers, cost savings, or latency benchmarks. Only report actual `time.perf_counter()` measurements and provider-returned `usage_metadata`.
- **No Real Hardware/API Side Effects in Automated Tests**: Unit and default integration tests must mock `mss_factory`, microphone audio, Gemini network calls, and PyAutoGUI desktop actions. Hardware smoke tests must carry `@pytest.mark.hardware` and remain skipped unless `SKYPILOT_RUN_HARDWARE_TESTS=1`.
- **No Unrequested Screenshot Writes**: Never save screenshots to disk automatically during `ScreenObserver` operation or tests unless explicitly requested.
- **No Display Setting Mutations**: Never alter Windows display resolution or DPI scaling settings programmatically.
- **Git Hygiene**: Verify `git status` and `.gitignore` before committing; never commit `.env`, `.venv/`, or local model weights.
- Keep `LatestInferenceQueue` (capacity 1, preserving `user_instruction` priority) and `BoundedBatchQueue` (capacity 4) bounded; never allow static screen refreshes to flood Gemini inference or stale commands to outlive an updated `intent_version`.
- When `EXECUTE` is cancelled while a synchronous PyAutoGUI worker call may still be in flight, mark `execution_uncertain_in_flight` and refuse further dispatch rather than risking overlapping desktop input.
- Keep `README.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md`, `docs/SECURITY.md`, `docs/SECURITY_REVIEW.md`, and `docs/LIVE_DEMO_GUIDE.md` aligned with actual implemented code and commands.
