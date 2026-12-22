# Phase 5 Design — Full Concurrent Orchestration Engine (`OBSERVE` + `LISTEN` + `INFER` + `EXECUTE`)

## 1. Objective & Scope

Phase 5 integrates SkyPilot AI's four independently built engines—**Screen Perception (`OBSERVE`)**, **Local Voice Perception (`LISTEN`)**, **Budget-Guarded Gemini Intelligence (`INFER`)**, and **Safe Windows Desktop Execution (`EXECUTE`)**—into a single event-driven, concurrency-safe `Orchestrator` (`app/core/orchestrator.py`).

**Safety Defaults Preserved**:
- `AI_ENABLED=false`
- `AUDIO_ENABLED=false`
- `EXECUTION_ENABLED=false`
- `REQUIRE_ACTION_CONFIRMATION=true`

No live microphone stream, Gemini API call, or OS desktop input occurs unless explicitly enabled by configuration or operator opt-in.

---

## 2. Four-Loop Concurrent Architecture

```mermaid
flowchart TD
    subgraph ObserveLoop["OBSERVE Loop (ScreenObserver)"]
        O1["MSS Thread-Affine Capture"] --> O2["OpenCV Grayscale Diff"]
        O2 -->|"SIGNIFICANT frame"| O3["LatestFrameBuffer (cap=1)"]
    end

    subgraph ListenLoop["LISTEN Loop (AudioObserver)"]
        L1["sounddevice InputStream (opt-in)"] --> L2["AudioFrameBuffer (bounded)"]
        L2 --> L3["Silero/WebRTC VAD + SpeechSegmenter"]
        L3 --> L4["faster-whisper Local STT"]
    end

    subgraph SharedCore["SharedState & Event Coordination"]
        SS["SharedState (asyncio.Lock): active_intent, intent_version, latest_screen_frame, emergency_stop_event"]
        EB["AsyncEventBus (bounded max=64, drop-oldest)"]
        IQ["LatestInferenceQueue (cap=1, latest-wins)"]
        BQ["Bounded Batch Queue (cap=4, drop-oldest)"]
    end

    subgraph InferLoop["INFER Loop (GeminiClient)"]
        I1["Await LatestInferenceQueue"] --> I2["Preflight + Frame Freshness + Intent Check"]
        I2 -->|"AI_ENABLED=true"| I3["SessionBudgetLimiter + Resize/JPEG + Gemini SDK"]
        I3 -->|"Verify intent_version post-call"| I4["Validated CommandBatch"]
    end

    subgraph ExecuteLoop["EXECUTE Loop (ExecutionController)"]
        E1["Pop CommandBatch"] --> E2["Verify intent_version & Emergency Latch"]
        E2 --> E3["ActionValidator (8 safety gates) + CoordinateMapper"]
        E3 --> E4["Single Automation Worker (PyAutoGUI FAILSAFE=True)"]
    end

    O3 -->|"update_screen_frame() + SCREEN_FRAME_UPDATED"| SS
    O3 -->|"Enqueue if active_intent != None"| IQ
    L4 -->|"IntentManager.submit_instruction() -> intent_version++"| SS
    L4 -->|"SPEECH_TRANSCRIBED / USER_INSTRUCTION_UPDATED"| EB
    L4 -->|"Enqueue priority inference trigger"| IQ
    SS -->|"Latest frame + intent"| I1
    I4 -->|"COMMAND_BATCH_READY"| BQ
    BQ --> E1

    ES["EmergencyStopController (Hotkey / Programmatic)"] -->|"Latch + Cancel + Release Inputs"| SS
    ES -->|"Cancel active tasks & release buttons/keys"| E4
```

---

## 3. Cross-Loop Communication & Queue Policies

### Event Vocabulary (`EventType`)
All cross-loop milestones are emitted to `AsyncEventBus` (bounded `maxsize=64`, drop-oldest eviction):
- `SCREEN_FRAME_UPDATED`
- `SPEECH_TRANSCRIBED`
- `USER_INSTRUCTION_UPDATED`
- `INFERENCE_REQUESTED`
- `INFERENCE_COMPLETED`
- `COMMAND_BATCH_READY`
- `COMMAND_EXECUTION_STARTED`
- `COMMAND_EXECUTION_COMPLETED`
- `EMERGENCY_STOP_TRIGGERED`
- `SYSTEM_SHUTDOWN`

### Queue & Backpressure Policies
| Queue / Buffer | Capacity | Policy | Purpose |
| :--- | :--- | :--- | :--- |
| `LatestFrameBuffer` | `1` slot | Latest-frame-wins | Prevents stale screenshot backlog between `OBSERVE` and consumers. |
| `AudioFrameBuffer` | `AUDIO_QUEUE_SIZE` (`128`) | Drop-oldest (`threading.Lock`) | Keeps PortAudio callbacks non-blocking with bounded RAM. |
| `LatestInferenceQueue` | `1` pending slot | Latest-wins + instruction preservation | Screen updates never flood inference; newer instructions supersede obsolete pending triggers, and `SharedState.active_intent` is never lost if a screen frame arrives later. |
| `batch_queue` | `4` batches | Bounded drop-oldest | Prevents stale command batch buildup; older batches are evicted and stale versions rejected before dispatch. |
| `AsyncEventBus` | `64` events | Bounded drop-oldest | Prevents observability events from growing memory unbounded. |

---

## 4. Instruction-Before-Frame & Interruption Handling

1. **Instruction Arrives Before First Valid Frame**:
   - `LISTEN` updates `SharedState.active_intent` (`intent_version = 1`) and submits an `InferenceRequest`.
   - `INFER` sees `latest_screen_frame is None`, records `_pending_intent_version = 1`, and yields cleanly on `LatestInferenceQueue` (no polling loop, zero Gemini call).
   - As soon as `OBSERVE` captures the first valid frame, it updates `SharedState.latest_screen_frame` and sees `_pending_intent_version` / `active_intent`, waking `INFER` immediately with both the fresh frame and `intent_version = 1`.
2. **Instruction Changes Mid-Flight (Interruption)**:
   - `IntentManager.submit_instruction()` atomically increments `SharedState.intent_version` under `asyncio.Lock`.
   - `Orchestrator` clears obsolete pending `batch_queue` items, cancels any active `_inflight_infer_task` (if safe/pending), and wakes `INFER` with the new `intent_version`.
   - Even if an earlier Gemini call completes simultaneously, `INFER` verifies `intent_manager.is_current(intent.version)` post-response and discards stale results (`stale_inference_count++`).
   - `EXECUTE` checks `intent_manager.is_current(cmd.intent_version)` immediately before *every* command inside `ExecutionController`.

---

## 5. Worker-Thread Cancellation & Emergency Stop Semantics

Cancelling an `asyncio.Task` does **not** forcibly terminate a synchronous C/Win32 `PyAutoGUI` call already executing inside `ThreadPoolExecutor(max_workers=1)`. To guarantee safety:
- `ExecutionController` serializes all OS dispatches behind `_execution_lock` and checks `emergency_controller.is_stopped` immediately before every action.
- If `EXECUTE` is cancelled while a worker future is running, `Orchestrator` marks the in-flight status as uncertain (`execution_uncertain_in_flight`), refuses to dispatch any subsequent action, calls `mouse_executor.emergency_release()` and `keyboard_executor.emergency_release()`, and waits (with bounded timeout) for the worker thread during `stop()` so no worker threads leak.
- `EmergencyStopController` latches `SharedState.emergency_stop_event`, cancels active loop/execution tasks, triggers `request_shutdown()`, and releases held mouse buttons and modifier keys.

---

## 6. Lifecycle Management (`start`, `stop`, `run`, `request_shutdown`)

- **`start()`**: Transitions `IDLE/STOPPED -> STARTING -> RUNNING`, validates not already running (`is_running`), optionally starts the Win32 emergency hotkey monitor (when enabled), and creates the four supervised `asyncio.Task` loops (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`). On partial failure, cleans up all started tasks/resources and re-raises the original exception.
- **`stop()`**: Idempotent, concurrency-safe shutdown (`STOPPING -> STOPPED` or `EMERGENCY_STOPPED`). Signals `_stop_event`, wakes all queues/buffers/events, cancels and awaits all loop tasks, closes `ScreenObserver`, `AudioObserver`, `GeminiClient`, and `ExecutionController` cleanly, records `shutdown_duration_ms`, and emits `SYSTEM_SHUTDOWN`.
- **`run(duration_seconds=...)`**: Calls `start()`, runs until `_stop_event` or `duration_seconds` expires (or supervisor detects fatal unexpected error), and guarantees `stop()` in `finally:`.
- **`request_shutdown(reason=...)`**: Safe non-blocking shutdown request usable from callbacks or signal handlers.
