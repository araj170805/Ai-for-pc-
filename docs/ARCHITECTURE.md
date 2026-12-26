# SkyPilot AI — Architecture Specification

## 1. Implementation Status Legend

This document clearly distinguishes what is **IMPLEMENTED** in the current foundation versus what is **PLANNED** for upcoming milestones:

- **IMPLEMENTED**: Configuration & secret validation (`app/core/config.py`), latest-frame-wins & bounded event/inference/batch buffers (`app/core/events.py`), shared async state / intent versioning / session budget limiter (`app/core/state.py`), **Phase 5 full four-loop concurrent `Orchestrator` (`app/core/orchestrator.py`)**, **Phase 1 local screen perception (`app/perception/screen.py`)**, **Phase 6 sensitive-window & UAC fail-closed `PrivacyGate` (`app/perception/privacy.py`)**, **Phase 2 local voice perception (`app/perception/audio.py` + `app/perception/vad.py`)**, **Phase 3 budget-guarded Gemini intelligence (`app/intelligence/gemini.py` + `app/intelligence/commands.py`)**, **Phase 4 & 6 safe desktop execution & Win32 multi-monitor DPI discovery (`app/execution/controller.py`, `coordinates.py`, `validator.py`, `mouse.py`, `keyboard.py`, `emergency.py`, `results.py`)**, **Phase 6 unified `--interactive` CLI & post-execution visual outcome check (`main.py`)**, secret-redacting logger & `perf_counter`/`perf_counter_ns` metrics (`app/monitoring/`).
- **LIVE OPERATOR VALIDATION PENDING**: Interactive end-to-end execution with live Gemini + live Windows desktop + live microphone simultaneously requires explicit human opt-in following [LIVE_DEMO_GUIDE.md](LIVE_DEMO_GUIDE.md) (never executed unattended or during automated `pytest`).

---

## 2. High-Level Architecture

SkyPilot AI separates perception, speech recognition, multimodal reasoning, and desktop execution into four independently managed `asyncio` tasks coordinated by `Orchestrator` and `SharedState`.

```mermaid
flowchart TD
    Screen["Windows 11 Desktop Screen"] -->|"IMPLEMENTED: MSS Capture"| Observe["OBSERVE Loop (ScreenObserver)"]
    Mic["Microphone Audio"] -->|"IMPLEMENTED: sounddevice + VAD + faster-whisper"| Listen["LISTEN Loop (AudioObserver)"]

    Observe -->|"IMPLEMENTED: LatestFrameBuffer (cap=1)"| Shared["SharedState & Buffers"]
    Listen -->|"IMPLEMENTED: IntentManager (intent_version++)"| Shared

    Shared -->|"Frame + ActiveIntent"| Infer["INFER Loop (GeminiClient)"]
    Infer -->|"IMPLEMENTED: SessionBudgetLimiter & Resize/JPEG"| Gemini["IMPLEMENTED (Mock-Tested): Google Gemini API"]
    Gemini -->|"Structured CommandBatch"| Validate["IMPLEMENTED: ActionValidator"]

    Shared -->|"Current intent_version & screen_dimensions"| Validate
    Validate -->|"Approved ComputerCommand"| Execute["EXECUTE Loop (Mouse / Keyboard Executors)"]
    Execute -->|"IMPLEMENTED (Mock-Tested): PyAutoGUI FAILSAFE=True"| Desktop["Windows 11 Input Events"]

    Emergency["Emergency Stop / Interruption"] -->|"IMPLEMENTED: emergency_stop_event"| Shared
    Emergency -->|"IMPLEMENTED: release held inputs"| Execute
```

---

## 3. Component Responsibilities

| Module | Status | Responsibility |
| :--- | :--- | :--- |
| `app/core/config.py` | IMPLEMENTED | Loads `.env`, enforces bounds, validates `AI_ENABLED` credentials, parses `ALLOWED_ACTIONS`, masks secrets. |
| `app/core/events.py` | IMPLEMENTED | Defines `ScreenFrame`, `TranscriptEvent`, `EventType`, `LatestFrameBuffer`, `LatestInferenceQueue` (cap=1 coalescing), `BoundedBatchQueue` (cap=4), and `AsyncEventBus` (cap=64). |
| `app/core/state.py` | IMPLEMENTED | Holds `SharedState` (`asyncio.Lock`), `latest_screen_frame`, monotonic `intent_version`, `emergency_stop_event`, and `SessionBudgetLimiter`. |
| `app/core/orchestrator.py` | IMPLEMENTED | Supervises all 4 concurrent loops (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`), lifecycle (`start`, `stop`, `run`, `request_shutdown`), error isolation, stale pruning, and `emergency_stop()`. |
| `app/perception/screen.py` | IMPLEMENTED | Captures Windows monitors via dedicated `mss.MSS()` worker, computes OpenCV grayscale diff & 3-tier change levels, publishes to `LatestFrameBuffer`. |
| `app/perception/privacy.py` | IMPLEMENTED | Evaluates foreground Win32 window process/title & UAC `OpenInputDesktop` state (`PRIVACY_FAIL_CLOSED=true`), pausing Gemini inference and redacting titles when sensitive/unknown. |
| `app/perception/audio.py` & `vad.py` | IMPLEMENTED | Explicit mic activation, `sounddevice` capture into bounded `AudioFrameBuffer`, Silero ONNX/WebRTC VAD segmentation, lazy `faster-whisper` STT (CPU `int8` + CUDA fallback), transcript validation, and `IntentManager` updates. |
| `app/intelligence/commands.py` | IMPLEMENTED | Strict Pydantic v2 `ComputerCommand` (`extra="forbid"`) and `CommandBatch` schemas. |
| `app/intelligence/intent.py` | IMPLEMENTED | Updates `intent_version` on new instructions and checks whether prior versions are superseded. |
| `app/intelligence/gemini.py` | IMPLEMENTED | Lazy `google-genai` (`3.12.0`) client, `prepare_screen_frame_for_api`, atomic `SessionBudgetLimiter` reservation, duplicate suppression, bounded transient retries with jitter, mid-flight stale rejection, and `usage_metadata` extraction (verified with mocked SDK). |
| `app/execution/validator.py` & `coordinates.py` | IMPLEMENTED | Independent 8-gate safety firewall (`EXECUTION_ENABLED`, emergency stop, allowlist, intent version, command age, key/text validation, DPI/bounds certainty, confirmation) + `WindowsMonitorDiscovery` (`EnumDisplayMonitors`/`GetDpiForMonitor`) & mixed-DPI/topology-change rejection. |
| `app/execution/controller.py`, `mouse.py`, `keyboard.py`, `emergency.py`, `results.py` | IMPLEMENTED | Sequential `ThreadPoolExecutor(max_workers=1)` PyAutoGUI (`FAILSAFE=True`) dispatch, explicit `ExecutionLifecycleState` transitions (`PROPOSED` through `COMPLETED`/`CANCELLED`/`UNCERTAIN`), single-use confirmation binding with timeout/cancellation, live `PrivacyGate` re-check before every dispatch, `partial_execution` tracking, guaranteed modifier/button release, worker-executor `shutdown(wait=True)` prior to `STOPPED`, and Win32 emergency hotkey monitor triggering `EMERGENCY_STOPPED`. |
| `app/monitoring/logger.py`, `metrics.py`, `audit.py` | IMPLEMENTED | Secret-redacting formatter/filter, JSON logging, `perf_counter` stage latency tracking, real event counters, and non-blocking rotating JSONL `AuditLogger` (`artifacts/skypilot_audit.jsonl`, secrets/typed text/raw media redacted). |

---

## 4. Four Asynchronous Loops & Concurrent Coordination

```mermaid
flowchart LR
    subgraph ConcurrentLoops["Orchestrator Managed Tasks"]
        O["OBSERVE Loop (10 FPS target)"]
        L["LISTEN Loop (VAD + Local Whisper)"]
        I["INFER Loop (Event-Driven)"]
        E["EXECUTE Loop (Guarded Queue)"]
    end

    O -->|"update_screen_frame()"| SS["SharedState (latest_screen_frame + intent_version)"]
    L -->|"submit_instruction() bumps version"| SS
    O -->|"LatestInferenceQueue (cap=1)"| I
    L -->|"LatestInferenceQueue (priority)"| I
    I -->|"BoundedBatchQueue (cap=4)"| E
    SS -->|"emergency_stop_event"| E
```

### Communication Between Loops

- **No Shared Mutable Globals Without Synchronization**: `SharedState` guards mutations with `asyncio.Lock`, while `SessionBudgetLimiter` uses `threading.Lock` so preflight checks remain safe across async tasks or worker threads.
- **Event-Driven Wakeups**: `LatestFrameBuffer`, `LatestInferenceQueue`, `BoundedBatchQueue`, and `SharedState.intent_changed_event` use `asyncio.Event` rather than busy-wait polling sleeps.
- **Bounded Command Batches**: `Orchestrator.batch_queue` uses `BoundedBatchQueue(maxsize=4)` with drop-oldest backpressure and stale-version pruning whenever `intent_version` advances.

---

## 5. Voice Instruction & Interruption Sequence

```mermaid
sequenceDiagram
    participant User
    participant Listen as "LISTEN Loop"
    participant State as "SharedState"
    participant Infer as "INFER Loop"
    participant Gemini as "GeminiClient"
    participant Validator as "ActionValidator"
    participant Execute as "EXECUTE Loop"

    User->>Listen: Speaks instruction A ("Open Notepad")
    Listen->>State: update_intent("Open Notepad") -> intent_version = 1
    State-->>Infer: intent_changed_event.set()
    Infer->>Gemini: preflight_check(frame, intent v1)
    Gemini-->>Infer: CommandBatch(intent_version=1)
    Infer->>Execute: enqueue ComputerCommand(intent_version=1)

    Note over User,Listen: User interrupts before execution completes
    User->>Listen: Speaks instruction B ("Cancel, open Calculator")
    Listen->>State: update_intent("Cancel, open Calculator") -> intent_version = 2
    Execute->>Validator: validate(command v1, current_intent_version=2)
    Validator-->>Execute: ValidationResult(is_valid=False, reason="stale_intent_version")
    Note over Execute: Stale v1 command discarded safely
```

---

## 6. Data-Flow Diagram

```mermaid
flowchart TD
    RawScreen["Raw Desktop Pixels"] -->|"Local grayscale absdiff"| DiffCheck{"change_score >= threshold?"}
    DiffCheck -->|"No (static screen)"| DropLocal["Discard locally (0 API cost)"]
    DiffCheck -->|"Yes"| PrivGate{"PrivacyGate Allowed?"}
    PrivGate -->|"No / UAC / Unknown"| PrivPause["Clear frame & pause inference"]
    PrivGate -->|"Yes"| FrameBuf["LatestFrameBuffer (overwrites unread older frame)"]

    FrameBuf -->|"Pop latest frame"| AgeCheck{"age_ms <= FRAME_MAX_AGE_MS?"}
    AgeCheck -->|"Expired"| DropExpired["Drop stale frame"]
    AgeCheck -->|"Fresh"| BudgetCheck{"SessionBudgetLimiter allows?"}

    BudgetCheck -->|"Blocked (budget/cooldown/duplicate)"| SkipInfer["Skip Gemini call & log counter"]
    BudgetCheck -->|"Allowed"| Compress["prepare_image_for_api (resize + JPEG)"]
    Compress -->|"HTTPS (AI_ENABLED=true)"| Model["Gemini Multimodal Model"]
    Model -->|"JSON -> ComputerCommand"| ExecGate["ActionValidator (allowlist, version, age, bounds/DPI, confirm)"]
    ExecGate -->|"Approved (EXECUTION_ENABLED=true)"| OSInput["Windows Input Dispatch + Screen Verify"]
    ExecGate -->|"Rejected"| AuditLog["Increment rejection metric & log reason"]
```

---

## 7. Buffering, Backpressure, Versioning & Cancellation

### Screen Observation Architecture & Frame Lifecycle (Phase 1 — IMPLEMENTED)

`ScreenObserver` (`app/perception/screen.py`) implements local, non-blocking desktop observation tailored for Windows 11:

1. **Thread-Affine Capture Worker**: On Windows, `mss` stores GDI device contexts in thread-local storage. `ScreenObserver` creates a single dedicated `ThreadPoolExecutor(max_workers=1)` so `mss.MSS()`, `grab()`, and `close()` always execute on the exact same OS thread without blocking the `asyncio` event loop.
2. **Frame Lifecycle**:
   - `capture_once()` grabs BGRA pixels on the worker thread and timestamps completion with `time.perf_counter_ns()`.
   - `convert_bgra_to_grayscale()` (`cv2.cvtColor`) and `downsample_grayscale()` (`cv2.INTER_AREA`, max width `320px`) reduce comparison cost and suppress minor rendering jitter.
   - SHA-256 hashing of the downsampled grayscale buffer detects exact duplicates (`ChangeLevel.UNCHANGED`, `is_duplicate=True`) immediately, skipping full-frame encoding.
   - Otherwise, `compute_mean_abs_diff_percent()` (`cv2.absdiff`) classifies `ChangeLevel.MINOR` (`0 < score < SCREEN_CHANGE_THRESHOLD`) or `ChangeLevel.SIGNIFICANT` (`score >= SCREEN_CHANGE_THRESHOLD`).
   - Only `SIGNIFICANT` frames are JPEG-encoded in memory (`cv2.imencode`) and pushed into `LatestFrameBuffer`.
3. **Threshold & Limitations**:
   - `SCREEN_CHANGE_THRESHOLD` (default `2.0%`) measures global mean absolute pixel intensity change across the downsampled frame.
   - **Trade-off**: It cleanly suppresses blinking cursors and idle clocks without wasting API calls, but tiny localized UI edits (e.g., typing a single character in a quiet corner) can fall below `2.0%` (`MINOR`), while high-motion scrolling easily exceeds it.
   - **Windows DPI Note**: `mss` captures physical monitor pixels; future `EXECUTE` coordinate mapping must account for Windows display scaling (e.g., 125% / 150%).

### Latest-Frame-Wins Buffering (`LatestFrameBuffer`)
Real-time screen capture produces frames faster than multimodal inference can consume them. Queuing frames in a FIFO list causes multi-second visual lag ("acting on the past"). `LatestFrameBuffer` holds **at most one `ScreenFrame`**. Calling `put(frame)` replaces any unread frame and increments `dropped_frames`, guaranteeing `INFER` always sees the freshest desktop state.

### Backpressure Handling
- **Perception -> Inference**: Absorbed via `LatestFrameBuffer` (drop-oldest-in-1-slot).
- **Internal Events**: `AsyncEventBus` uses a bounded `collections.deque` (`maxsize=64`) with explicit eviction tracking (`dropped_events`).
- **Inference -> Execution**: Bounded `asyncio.Queue(maxsize=8)`.

### Intent Versioning & Stale-Command Rejection
Every new voice instruction increments `SharedState.intent_version` monotonically (`1, 2, 3, ...`). Every `ComputerCommand` embeds the `intent_version` and `created_at_monotonic` timestamp from the inference turn that produced it. Before any OS action runs, `ActionValidator.validate()` rejects commands where:
- `command.intent_version != current_intent_version` (`stale_intent_version`)
- `(now - command.created_at_monotonic) * 1000 > MAX_COMMAND_AGE_MS` (`command_expired`)

### Cancellation, Worker Completion & Emergency Stop Separation
- **`Orchestrator.stop()`**: Transitions to `STOPPING`, marks `ExecutionController` as shutting down, sets `_stop_event` and `_listen_stop_event` (draining/flushing any pending active voice segment on explicit `stop_audio_capture()`), cancels remaining tasks, awaits `_close_subsystems()` (which runs `ExecutionController.close()` -> `_worker_executor.shutdown(wait=True)` so no synchronous worker thread continues after `STOPPED`), and closes `AuditLogger`.
- **Confirmation Cancellation vs. In-Flight Worker (`UNCERTAIN`)**: Cancelling while awaiting confirmation cleanly records `ExecutionStatus.CANCELLED` (`worker_completed=True`, `uncertain=False`), whereas cancelling mid-worker (`mouse_executor`/`keyboard_executor`) releases held inputs immediately and latches `ExecutionStatus.UNCERTAIN` (`execution_uncertain_in_flight=True`).
- **Emergency Stop**: Calling `Orchestrator.emergency_stop(reason)` or pressing `EXECUTION_EMERGENCY_HOTKEY` (`EmergencyStopController.trigger_sync()`) immediately sets `emergency_stop_event`, releases held mouse buttons/modifiers, wakes/stops all loops via callback, and records terminal `AgentLifecycleState.EMERGENCY_STOPPED` (distinct from `STOPPED`).

### Terminal Session Budget Exhaustion Latch
Once `SessionBudgetLimiter.session_calls >= max_calls_per_session` (for example `AI_MAX_CALLS_PER_SESSION=1` after a transient `503` failure with `AI_MAX_RETRIES=0`), `Orchestrator._latch_inference_budget_exhausted()` clears `inference_queue`, emits one `EventType.INFERENCE_BUDGET_EXHAUSTED` event and one warning, parks `_infer_loop` cleanly at `_stop_event.wait()`, blocks any subsequent voice intents or screen updates from triggering extra inference calls, and exposes `inference_failure_reason` in `snapshot_metrics()` / `Interactive summary`. Starting a new `Orchestrator` session allocates a fresh `SessionBudgetLimiter`.

---

## 8. Gemini Inference Lifecycle & Error Handling

1. **Preflight (`GeminiClient.preflight_check` & `infer_actions`)**: Verifies `AI_ENABLED=true`, non-empty `GEMINI_API_KEY`, `GEMINI_MODEL`, and `intent.instruction`, frame presence/validity/freshness (`FRAME_MAX_AGE_MS`), and `IntentManager.is_current(intent.version)`.
2. **Payload Preparation (`prepare_screen_frame_for_api`)**: Validates frame dimensions without mutating the source `ScreenFrame`, avoids re-encoding JPEGs already within `AI_MAX_IMAGE_DIMENSION` (`1280` default), or scales via Lanczos and encodes JPEG at `AI_IMAGE_JPEG_QUALITY` (`65` default).
3. **Atomic Budget & Deduplication (`try_acquire`)**: Suppresses duplicate `(compressed_sha256, normalized_instruction, intent_version)` uploads, then reserves a slot atomically under `SessionBudgetLimiter._lock` before lazy `genai.Client` creation.
4. **Bounded Retry & Error Classification (`classify_gemini_error`)**:
   - `AUTH` (`401`/`403`/invalid key): **never retried**.
   - `QUOTA_EXCEEDED` (`429`/`RESOURCE_EXHAUSTED`): **never retried**.
   - `INVALID_REQUEST` (`400`): **never retried**.
   - `TRANSIENT` (`500`/`502`/`503`/`504`) and `TIMEOUT`: bounded exponential backoff with jitter up to `AI_MAX_RETRIES` (`2` default), re-checking budget before each retry.
5. **Structured Validation & Stale Rejection**: Parses JSON into `GeminiStructuredOutput`, checks `IntentManager.is_current(intent.version)` post-response (marking `BatchStatus.STALE` with empty `commands` if interrupted), and stamps `CommandBatch` with authoritative `request_id`, `intent_version`, and `created_at_monotonic`.

---

## 9. API Cost Optimization Design (18 Protections)

Because Gemini API credits are strictly limited, SkyPilot AI embeds cost protection at the architecture level rather than as an afterthought:

| # | Protection | Implementation / Design Mechanism | Status |
| :--- | :--- | :--- | :--- |
| 1 | `AI_ENABLED` defaults to `false` | `AppSettings.ai_enabled = False`; `GeminiClient` raises `GeminiInferenceBlockedError` when disabled. | IMPLEMENTED |
| 2 | Zero API calls at startup | `main.py` and `Orchestrator.start_dry_run()` never invoke `GeminiClient.infer_actions`. | IMPLEMENTED |
| 3 | Do not send every screenshot | `OBSERVE` filters unchanged/minor frames locally and `PrivacyGate` blocks sensitive/unknown frames before `INFER`. | IMPLEMENTED |
| 4 | Local OpenCV change detection | `ScreenObserver` + `cv2.absdiff` + `SCREEN_CHANGE_THRESHOLD` filter static/minor frames locally. | IMPLEMENTED |
| 5 | Local speech recognition | `AudioObserver` + `VoiceActivityDetector` + `SpeechTranscriber` run locally with CPU `int8` fallback (no cloud audio). | IMPLEMENTED |
| 6 | Send frames only on new decision | `Orchestrator` triggers `INFER` on new `USER_INSTRUCTION_UPDATED` or `SIGNIFICANT` `SCREEN_FRAME_UPDATED` with active intent. | IMPLEMENTED |
| 7 | Resize images before submission | `prepare_image_for_api()` downscales longest edge to `AI_MAX_IMAGE_DIMENSION`. | IMPLEMENTED |
| 8 | JPEG compression | `prepare_image_for_api()` encodes optimized JPEG at `AI_IMAGE_JPEG_QUALITY`. | IMPLEMENTED |
| 9 | Request deduplication | `SessionBudgetLimiter` rejects identical `(frame_hash, intent_version)` pairs (`duplicate_frame_and_intent`). | IMPLEMENTED |
| 10 | Avoid repeated system prompts | `GeminiClient` passes `_SYSTEM_INSTRUCTION` once via `GenerateContentConfig.system_instruction`. | IMPLEMENTED |
| 11 | Configurable inference cooldown | `AI_MIN_REQUEST_INTERVAL_SECONDS` enforced in `SessionBudgetLimiter`. | IMPLEMENTED |
| 12 | Per-minute & per-session caps | `AI_MAX_CALLS_PER_MINUTE` sliding window + `AI_MAX_CALLS_PER_SESSION` hard cap. | IMPLEMENTED |
| 13 | Request timeouts | `AI_REQUEST_TIMEOUT_SECONDS` enforced in both `HttpOptions(timeout=ms)` and `asyncio.wait_for`. | IMPLEMENTED |
| 14 | Bounded retry & backoff | `AI_MAX_RETRIES=2` + exponential backoff with jitter for `TRANSIENT` and `TIMEOUT` only. | IMPLEMENTED |
| 15 | No retry on quota/auth errors | `AUTH` (`401`/`403`) and `QUOTA_EXCEEDED` (`429`) return `should_retry_error() == False`. | IMPLEMENTED |
| 16 | Log real provider token usage | `MetricsCollector.record_provider_token_usage()` accepts only provider `usage_metadata`; no fake estimators exist. | IMPLEMENTED |
| 17 | No unverified free-tier claims | Documentation and `.env.example` direct users to verify model/billing tier in Google AI Studio. | DOCUMENTED |
| 18 | Auto-stop on session budget | `SessionBudgetLimiter.try_acquire()` returns `("False", "session_budget_exhausted")` once cap is hit. | IMPLEMENTED |

---

## 10. Performance Considerations & Security Boundaries

- **CPU Fallback**: `VoiceListener.resolve_whisper_runtime()` falls back to `("cpu", "int8")` whenever CUDA is unavailable or `WHISPER_DEVICE=cpu`.
- **High-Resolution Timing**: `MetricsCollector` uses `time.perf_counter()` exclusively for monotonic elapsed durations.
- **Security Boundaries**:
  - No shell or raw Python execution from model outputs (`ComputerCommand` validates closed `ActionType` enum only).
  - Secret redaction in logs and configuration exceptions (`SecretRedactingFilter` + `redact_text`).
  - Default-safe `EXECUTION_ENABLED=false` and `REQUIRE_ACTION_CONFIRMATION=true`.
  - See [SECURITY.md](SECURITY.md) for the complete threat-control checklist.
