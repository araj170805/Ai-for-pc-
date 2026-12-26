# SkyPilot AI — Live Environment Setup & Real-World Test Report

**Test Environment**: Windows 11 (64-bit), Python `3.12.14` (`.venv`), single-panel `1920x1080` display (`120 DPI` / `125%` scaling).  
**Final Automated Baseline Verified**: `pytest` **`117 passed, 3 skipped`**, `ruff check .` (`0` errors), `ruff format --check .` (`78 files already formatted`), `main.py --check-config` (`0` exit, all secrets redacted, safe defaults preserved).

---

## Summary Classification Matrix

| Test Stage | Classification | Notes |
| :--- | :--- | :--- |
| **Test A — Screen Observation (`OBSERVE` + `PrivacyGate` + Win32 DPI)** | **PASS** | Executed live on Windows 11 (`1920x1080`, monitor `1`). |
| **Test B — Microphone, Silero VAD & Local Whisper (`LISTEN`)** | **PARTIAL PASS** *(Capture/VAD/STT active; post-fix voice retry **NOT TESTED**)* | Live `Microphone Array 1` (`48 kHz -> 16 kHz`), Silero VAD (`max_prob=0.958–0.989`), and `base` CPU `int8` transcription ran live (`'Time Hello from sky palette'`, `intent_v=1`); exact sentence passed on offline TTS pipeline after `WHISPER_LANGUAGE=en` + `20x` normalization; final post-fix live human speech retry **NOT TESTED**. |
| **Test C1 — Gemini Connectivity & Model Discovery** | **PASS** | Read-only `models.list()` succeeded (`959.0 ms`, `34` models). |
| **Test C2 — Controlled Gemini Multimodal Inference (`gemini-2.5-flash`)** | **FAIL** (`404 NOT_FOUND`) | API reported `models/gemini-2.5-flash` is no longer available to new users, directing migration to `models/gemini-3.5-flash-lite`. |
| **Test C2 — Controlled Gemini Multimodal Inference (`gemini-3.5-flash-lite`)** | **PASS** | Live `CommandBatch` returned (`infer_ms=5604.64 ms`, `1412` tokens, budget `1/1`, allowlist firewall verified). |
| **Test D — Confirmed Desktop Execution (Windows Notepad + Screen Verify)** | **PASS** *(after initial focus-drift **SAFE ABORT**)* | Confirmed `click(300,300)` + `type('Hello from SkyPilot AI')` into isolated `Notepad.exe` window (`executed=2`), verified `screen_changed=True` (`change_score=24.0447%`). |
| **Test E — Emergency Stop & Cancellation** | **PASS** | Verified Win32 `GetAsyncKeyState` probe, hotkey trigger (`32.23 ms`), input release (`mouseUp`/`keyUp`), subsequent rejection (`emergency_stop_active`), mandatory reset, and uncertain in-flight worker blocking. |
| **Test H1 — Offline 4-Loop Integration & Fault Matrix** | **PASS** | Verified concurrent `OBSERVE + LISTEN + INFER + EXECUTE`, per-action confirmation & denial, stale-intent rejection, bounded queues under saturation, mic-missing/Gemini-timeout/screen-error isolation, PrivacyGate app-switch blocking, emergency-stop & in-flight cancellation, zero secret leakage, and zero leaked tasks/threads (`112 passed, 3 skipped`). |
| **Test H2 — Controlled Live 4-Loop Integration (Mic -> Gemini -> Notepad)** | **PARTIAL PASS** *(Live 4-loop concurrency, drain/flush & budget protection verified; no speech above ambient floor on retry)* | Initial `30 s` run (`301` frames, `940` blocks, `max_vad=0.7069`, `speech_blocks=9`, `segmentation_incomplete`) and `45 s` H2 retry (`452` frames, `1410/1410` blocks evaluated, `0` drops, `raw_peak_max=0.00552`, `max_vad=0.2293`, `low_volume_speech`, `0/1` Gemini budget protected, `1.258 ms` shutdown, `leaked_tasks=[]`) verified live concurrency, drain/flush, and safety gates; full simultaneous voice -> Gemini -> Notepad execution remains **NOT TESTED** live without audible spoken input (`--interactive --duration 45` ready for operator desktop run). |

---

## 1. Environment Configuration Changes (`.env` — Local, Git-Ignored)

- Appended missing Phase 3–6 documented keys from `.env.example` using safe defaults (`AI_MAX_RETRIES=2`, `AI_RETRY_BASE_DELAY_SECONDS=0.5`, `EXECUTION_PAUSE_SECONDS=0.05`, `EXECUTION_MAX_TYPE_LENGTH=500`, `EXECUTION_EMERGENCY_HOTKEY=ctrl+alt+shift+escape`, `PRIVACY_GATE_ENABLED=true`, `PRIVACY_FAIL_CLOSED=true`, `PRIVACY_BLOCKED_PROCESSES=`, `PRIVACY_BLOCKED_APPS=`, `PRIVACY_BLOCKED_TITLE_PATTERNS=`).
- Configured verified microphone & language settings: `AUDIO_DEVICE_ID=Microphone Array 1`, `WHISPER_LANGUAGE=en`.
- Configured verified Gemini model after Test C1/C2: `GEMINI_MODEL=gemini-3.5-flash-lite`.
- **Safety Defaults Preserved**: `AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`, `REQUIRE_ACTION_CONFIRMATION=true`, `PRIVACY_GATE_ENABLED=true`, `PRIVACY_FAIL_CLOSED=true`.

---

## 2. Dependencies & Code Fixes Repaired

No extra PyPI packages were installed; existing `.venv` packages were verified (`python 3.12.14`, `pyautogui 0.9.54`, `mss 10.2.0`, `opencv-python 5.1.0.95`, `sounddevice 0.5.6`, `faster-whisper 1.2.1`, `onnxruntime 1.32.0`, `webrtcvad-wheels 2.0.14.post1`, `google-genai 3.12.0`, `pydantic 2.14.4`, `pydantic-settings 2.16.4`, `numpy 2.5.5`, `pillow 13.0.0`, `ctranslate2 4.9.4`). With explicit user authorization, `Systran/faster-whisper-base` (~145 MB) was cached locally in Hugging Face Hub.

Root-cause bugs discovered and resolved during live Windows testing:
1. **Circular Import ([app/core/__init__.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/core/__init__.py))**: Changed eager `Orchestrator` import to lazy `__getattr__` so direct `app.execution.*` / `app.perception.*` imports never trigger circular initialization.
2. **Windows 125% DPI Awareness Shift ([app/execution/coordinates.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/execution/coordinates.py), [app/core/orchestrator.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/core/orchestrator.py))**: Updated `CoordinateMapper` to target physical monitor dimensions `(width, height)` when `process_dpi_awareness >= 1` (`SetProcessDPIAware` / `mss`), and refreshed baseline topology once DPI awareness stabilizes at session start.
3. **CUDA Missing Runtime DLL Fallback & 48 kHz Mic Resampling ([app/perception/audio.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/perception/audio.py))**: Added Windows `cublas64_12.dll` / `cublasLt64_12.dll` checks before selecting CUDA, physical-mic preference skipping `Stereo Mix`, `48000 Hz -> 16000 Hz` downsampling with non-finite sample sanitization, cache-first `WhisperModel` loading (`local_files_only=True` fallback to `False` to prevent Hugging Face network startup hangs), and bounded finalized-segment peak normalization (`target=0.7`, `max_gain=20x`, `0.005 <= peak <= 0.35`).
4. **Gemini REST Schema Compatibility ([app/intelligence/gemini.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/intelligence/gemini.py))**: Added `GeminiClient._build_response_schema()` stripping unsupported `additional_properties` keys from wire schemas while preserving local Pydantic `extra="forbid"`.
5. **External `EmergencyStopController` Wiring ([app/execution/controller.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/app/execution/controller.py))**: Attached `mouse_executor` and `keyboard_executor` onto externally passed `EmergencyStopController` instances so hotkey/sync triggers always invoke `emergency_release()`.

---

## 3. Hardware Detected

- **Display**: Primary `\\.\DISPLAY1`, `1920x1080` physical pixels at `120 DPI` (`125%` scaling; virtualizes to `1536x864` at `awareness=0`, physical `1920x1080` at `awareness=1/2`).
- **GPU**: `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB, `nvcuda.dll` present; `cublas64_12.dll` / `cudnn` absent -> CPU `int8` used safely).
- **Audio Input**: Selected `[13] Microphone Array 1 (AMDAfdInstall Wave Microphone - 1)` (`Windows WDM-KS`, `48000 Hz` capture downsampled in memory to `16000 Hz` mono). `[14] Microphone Array 2` delivered all-zeros (`-240 dBFS`); `[9] Realtek HD Audio Mic input` emitted non-finite WDM-KS floats (`raw_peak=7.93e+34`, `max_vad_prob=0.107`).

---

## 4. Screen Observation Results (Test A — **PASS**)

- **Command**: `.venv\Scripts\python.exe main.py --observe-demo --duration 2 --monitor 1` + hardware smoke tests + `ScreenObserver` + `PrivacyGate` + `CoordinateMapper` check.
- **Results**: `captured=20, published=4, unchanged=9, minor=7, significant=4, replaced=3, effective_fps=9.97, avg_cap=23.64ms, avg_proc=4.95ms`.
- `PrivacyGate`: foreground `chrome.exe`, `secure_desktop=False`, `privacy_checked=True`, `privacy_allowed=True`, mapped center `(960, 540) -> (960, 540)` (`scale_x=1.0`). Zero Gemini calls, zero disk writes.

---

## 5. Microphone & Local Whisper Results (Test B — **PARTIAL PASS**)

- **Whisper Cache & Stream Startup Timing (`--listen-diagnostic`)**:
  - `WhisperModel` load (`base`, CPU `int8`, local cache): `1412.0 ms`; warmup: `1534.8 ms`; Silero VAD init: `160.5 ms`; device resolution (`Microphone Array 1`): `588.2 ms`; stream open + first `AudioFrame`: `35.4 ms` (**total `3.73 s`**).
- **Live Speech & Diagnostic Runs**:
  - 5s capture diagnostic on `Microphone Array 1`: `rms=0.002647` (`-51.55 dBFS`), `peak=0.032532` (`-29.75 dBFS`), `max_vad_prob=0.989`.
  - Earlier 25s `--listen-demo` (`task-995`, pre-normalization / `beam_size=1`): `blocks=782, dropped=0, segments=1, seg=2080ms, stt=2091.7ms, avg_cap=6.31ms, avg_vad=0.69ms`, emitted `[intent_v=1] text='Time Hello from sky palette'`.
  - Subsequent 45s user diagnostic reported `max_vad_prob=0.958`, `139` speech blocks, zero drops/NaNs/clips, and transcripts `"Hello, right door."`, `"Hello."`, `"How are you?"`.
- **Offline Synthetic Ablation (`test_offline_synthetic_speech_pipeline_with_cached_whisper`)**: Verified exact Windows SAPI `"Type Hello from SkyPilot."` (`48 kHz -> 16 kHz`, `WHISPER_LANGUAGE=en`, `20x` normalization) -> `intent_version=1`.
- **Gap**: Final live human speech re-test after adding `WHISPER_LANGUAGE=en` + `20x` segment normalization has **NOT TESTED** live at the microphone yet.

---

## 6. Actual Gemini Inference Results (Test C1 & C2)

- **Test C1 (Model Discovery — **PASS**)**: `models.list()` latency `959.0 ms`, `34` models returned (`23` Gemini `generateContent` candidates including `gemini-2.5-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, etc.).
- **Test C2 (`gemini-2.5-flash` — **FAIL**)**: HTTP `404 NOT_FOUND` (`models/gemini-2.5-flash` unavailable to new users; zero retries triggered).
- **Test C2 (`gemini-3.5-flash-lite` — **PASS**)**:
  - `PRE_FRAME`: `1920x1080` (`217,166` bytes) -> compressed `1280x720` JPEG (`119,279` bytes, `prep_ms=77.17 ms`).
  - `infer_ms`: **`5604.64 ms`** (`attempts=1`, `is_stale=False`), budget `1/1`.
  - `usage_metadata`: `prompt_tokens=1317`, `output_tokens=95`, `total_tokens=1412`.
  - `ExecutionController` (`dry_run=True`): returned `wait(100ms)` rejected safely against `.env` allowlist (`action_not_allowed:wait`).

---

## 7. Desktop Execution Results (Test D — **PASS**)

- **Initial Run (`task-1343`, Safe Abort Verified)**: Focus drifted to `chrome.exe` / Notepad minimized (`rect=(-32000,-32000,...)`) during the `4.92 s` Gemini request; confirmation gate safely blocked (`approved=False`, `executed=0`, `rejected=1`).
- **Authorized Confirmed Notepad Run (**PASS**)**:
  - Target isolated `Notepad.exe` (`skypilot_test_d.txt - Notepad`), `PRE_FRAME` (`id=1`, `1920x1080`, `hash=795d4e04b8fc`).
  - `gemini-3.5-flash-lite` (`infer_ms=2888.07 ms`, `1321` prompt / `168` output / `1489` total tokens) proposed `click(300,300)` + `type('Hello from SkyPilot AI')`.
  - Per-action confirmation approved both inside verified Notepad bounds (`rect=(217,194,1657,934)`).
  - Execution: `executed=2, rejected=0, failed=0` (`click` `val=0.482ms, disp=60.752ms`; `type` `val=0.428ms, disp=106.876ms`). Typed text omitted from logs.
  - Post-execution `ScreenObserver` check: `POST_FRAME` (`id=2`, `hash=3190eae99f98`, **`change_level=significant`**, **`change_score=24.0447%`**, **`screen_changed=True`**).

---

## 8. Emergency Stop Results (Test E — **PASS**)

- Verified real Win32 `_win32_is_combo_pressed` (`0x11, 0x12, 0x10, 0x1B` -> `False` at rest).
- Background hotkey monitor thread (`skypilot-emergency-hotkey`) detected simulated trigger in **`32.23 ms`**, set `reason='hotkey:ctrl+alt+shift+escape'`, cancelled pending batch before `TYPE('should_never_execute')` ran, released tracked held inputs (`active_modifiers=set()`, `active_buttons=set()`, `mouseUp`/`keyUp` dispatched cleanly), and blocked subsequent dispatch (`emergency_stop_active`).
- Verified `Orchestrator.start()` raises `RuntimeError` until explicit `emergency_ctrl.reset()`.
- Verified cancelling mid-worker `click()` sets `execution_uncertain_in_flight=True` and triggers `mouseUp`.

---

## 9. Actual Measured Latencies & Token Usage Summary

| Operation | Measured Latency / Metric | Notes |
| :--- | :--- | :--- |
| Screen Capture (`1920x1080` MSS -> OpenCV) | `avg_cap=23.64 ms`, `avg_proc=4.95 ms` (`9.97 FPS` target `10`) | Test A live |
| Audio Capture Callback & Silero VAD | `avg_cap=6.12–6.50 ms`, `avg_vad=0.47–1.18 ms` | Test B live (`32 ms` blocks) |
| Local Whisper `base` CPU `int8` STT | `2091.7 ms` (`seg=2080 ms`) | Test B live (`task-995`) |
| Gemini `models.list()` | `959.0 ms` | Test C1 live (`34` models) |
| Gemini Image Preprocessing (`1080p -> 720p` JPEG) | `77.17 ms` (`119,279` bytes) | Test C2 live |
| Gemini `gemini-3.5-flash-lite` Inference | `2888.07 – 5604.64 ms` (`1412 – 1489` total tokens) | Test C2 & Test D live |
| Action Validation & Live OS Dispatch | `val=0.428–0.482 ms`, `click=60.752 ms`, `type=106.876 ms` | Test D live (Notepad) |
| Emergency Stop Hotkey Detection | `32.23 ms` (`poll_interval_s=0.03`) | Test E |

---

## 10. Unresolved Issues & Risks

1. **Combined Simultaneous Live Session (`NOT TESTED`)**: Simultaneous `AudioObserver` + `ScreenObserver` + `GeminiClient` + `ExecutionController` in a single `--interactive` run was not executed; offline mocked contract (`--demo-mock`, `test_live_pipeline_contract.py`) passes.
2. **Post-Fix Live Voice Re-Test (`NOT TESTED`)**: `WHISPER_LANGUAGE=en` + `20x` normalization improved offline synthetic noisy speech (`'Hi, hello from SkyPilot.'` -> `'Type Hello from SkyPilot.'`), but was not re-run live at the laptop mic.
3. **CUDA Runtime Libraries Not Installed**: RTX 4050 GPU falls back safely to CPU `int8` due to missing CUDA 12 `cublas`/`cudnn` DLLs.
4. **Windows Focus Competition**: Background Chrome/user focus changes during 3–5 s Gemini RTT abort execution safely via confirmation gate; operator should keep target window focused during live execution.

---

## 11. Security Observations

- **API Key Protection**: `.env` is ignored by `.gitignore`; `git log --all` verified zero historical `GEMINI_API_KEY` commits; `--check-config` and runtime logs masked `***REDACTED***`.
- **Execution Safety**: Safe defaults remain `AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`, `REQUIRE_ACTION_CONFIRMATION=true`, and `PRIVACY_GATE_ENABLED=true`. No raw microphone audio was saved, and typed text payloads were omitted from logs.

---

## 12. Overall Live-Testing Status

SkyPilot AI's core Windows 11 perception, privacy, budget-guarded Gemini `gemini-3.5-flash-lite` inference, confirmed Notepad desktop automation, visual verification, emergency-stop subsystems, and offline four-loop integration matrix (`Test H1`) are **verified working**. **Test H2 (Controlled Live 4-Loop Integration)** achieved **PARTIAL PASS**: live concurrent 4-loop operation, privacy filtering, budget protection, and clean teardown succeeded, while live voice -> Gemini -> Notepad triggering did not complete because no `SpeechSegment` finalized (`segmentation_incomplete`) during the `30 s` window. A standalone post-normalization live voice retry also remains `NOT TESTED`.

---

## 13. Test H — Four-Loop Integration Validation (Phase H1 & Phase H2)

### Phase H1 — Offline Four-Loop Integration Validation (**PASS**)
Executed in [tests/integration/test_h1_four_loop_matrix.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/integration/test_h1_four_loop_matrix.py), [tests/integration/test_four_loop_pipeline.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/integration/test_four_loop_pipeline.py), [tests/integration/test_emergency_interruption.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/integration/test_emergency_interruption.py), [tests/integration/test_orchestrator_lifecycle.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/integration/test_orchestrator_lifecycle.py), [tests/integration/test_privacy_gate.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/integration/test_privacy_gate.py), and [tests/unit/test_orchestrator.py](file:///c:/Users/adity/Desktop/agentic%20ai%20for%20pc/tests/unit/test_orchestrator.py):
- **End-to-End Mocked 4-Loop Flow**: `ScreenObserver` published `640x360` frames (filtering duplicate static frames to 1 Gemini call); `AudioObserver` emitted validated `TranscriptEvent` (`intent_version=1`); `GeminiClient` received prompt + screen resolution and produced validated `CommandBatch`; `ExecutionController` prompted per action (`click(200,150)` -> `type('Hello from SkyPilot AI')`) with monotonic timestamps, redacting registered API keys from logs.
- **Confirmation Denial Gate**: Rejected unapproved actions cleanly (`actions_rejected >= 1`) without instantiating desktop input.
- **Bounded Queue Saturation**: Verified `LatestFrameBuffer` (`cap=1`, `dropped=19/20`), `AudioFrameBuffer` (`cap=4`, `dropped=10/14`), `LatestInferenceQueue` (`cap=1`, `user_instruction` priority preserved over `screen_updated`), `BoundedBatchQueue` (`cap=4`, `dropped=4/8`), and `AsyncEventBus` (`cap=64`, `dropped=16/80`).
- **Fault Isolation & Privacy Switching**: Verified peer loops keep running cleanly across missing microphone (`AudioDeviceError`), simulated Gemini timeout (`loop_failures >= 2`), transient `ScreenCaptureError` restart, and live app switching (`notepad.exe` -> `1password.exe` -> `privacy_frames_blocked >= 1`, buffered frame cleared -> resumed on `notepad.exe`).
- **Emergency Stop & Clean Shutdown**: Verified emergency stop during slow worker execution releases `mouseUp`, blocks subsequent `Orchestrator.start()`, and leaves `0` leaked `loop-`/`infer-`/`wait-` `asyncio` tasks and `<= baseline + 1` active threads.

### Phase H2 — Controlled Live Integration Run (**PARTIAL PASS — Executed After Operator Approval**)
- **Persistent `.env` Safety Verified (`main.py --check-config`)**:
  - `AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`, `REQUIRE_ACTION_CONFIRMATION=true`, `PRIVACY_GATE_ENABLED=true`, `PRIVACY_FAIL_CLOSED=true`
  - `GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_API_KEY=***REDACTED***`, `AUDIO_DEVICE_ID=Microphone Array 1`, `WHISPER_LANGUAGE=en`, `EXECUTION_EMERGENCY_HOTKEY=ctrl+alt+shift+escape`
- **Controlled Execution Scope**: Launched an isolated Notepad scratch window (`artifacts/skypilot_test_h2.txt`), verified `PrivacyGate` foreground (`Notepad.exe`), pre-warmed Whisper `base` (`cpu/int8`) + Silero VAD, armed `ctrl+alt+shift+escape`, and ran live `Orchestrator` (`OBSERVE + LISTEN + INFER + EXECUTE`) for a capped `30 s` window (`AI_MAX_CALLS_PER_SESSION=1`, `AI_MAX_RETRIES=0`, exiting `0` cleanly on `[H2_TIMEOUT]`; total command runtime `37 s` including warmup).
- **Measured Per-Loop & Resource Metrics**:
  - `OBSERVE`: `frames_captured=301`, `frames_significant_change=6`, `frames_published=6`, `frames_minor_change=140`, `frames_unchanged=155`, `frames_replaced=5`, `frame_buffer_dropped=5`; `screen_capture avg_ms=27.96` (`min=19.087`, `max=46.149`), `screen_process avg_ms=3.048` (`min=2.021`, `max=15.341`).
  - `LISTEN`: `[13] Microphone Array 1 (AMDAfdInstall Wave Microphone - 1)`, `blocks_captured=940` (`31.23 Hz`, `blocks_dropped=0`), `avg_capture_latency_ms=6.25`, `avg_processing_latency_ms=0.54`, `audio_vad_segment count=938` (`avg_ms=0.541`, `max_ms=2.049`), `raw_peak_max=0.17868`, `max_vad_probability=0.7069`, `speech_blocks=9`, `segments_detected=0`, `segments_discarded_noise=0`, `transcripts_accepted=0`, `diag_code='segmentation_incomplete'`.
  - `INFER`: `budget_used=0/1`, `observed_tokens={'prompt_tokens': 0, 'output_tokens': 0}` (confirmed zero wasted Gemini requests while idle/unfinalized).
  - `EXECUTE & Emergency Stop`: `EXEC_REPORTS=[]`, `EMERGENCY_STATE={'is_stopped': False, 'reason': None}`, emergency hotkey listener remained armed throughout.
  - **Cleanup**: `orchestrator_shutdown=38.248 ms`, `lifecycle='stopped'`, `leaked_tasks=[]`, `threads_delta=1`; scratch Notepad window and `artifacts/skypilot_test_h2.txt` deleted cleanly, and `.env` defaults remained unmodified.
- **Controlled H2 Retry (`45 s` Capture Window + End-of-Window Drain/Flush — `PARTIAL PASS`)**:
  - **Root Cause Fix Verified Live**: After fixing end-of-window buffer draining (`AudioObserver.run()`), `Orchestrator.stop_audio_capture()` flush separation, static-screen on-demand capture refresh in `_infer_loop()`, and `main.py --interactive` warmup/tail coordination (`117 passed, 3 skipped`), ran the controlled `45 s` live retry on isolated `skypilot_test_h2.txt - Notepad` (`AI_MAX_CALLS_PER_SESSION=1`, `AI_MAX_RETRIES=0`, `ctrl+alt+shift+escape` armed).
  - **Retry Telemetry**: `OBSERVE` (`452` frames, `3` published, `326` minor, `123` unchanged, `screen_capture avg_ms=26.179`, `screen_process avg_ms=2.803`); `LISTEN` (`[13] Microphone Array 1`, **`1410` blocks captured = `1410` VAD blocks evaluated**, `0` dropped, `effective_block_rate_hz=31.23 Hz`, `avg_cap=6.265 ms`, `avg_vad=0.482 ms`); signal level stayed at ambient floor (`raw_peak_max=0.00552`, `max_vad_probability=0.2293`, `speech_blocks=0`, `diag_code='low_volume_speech'`), `[H2_FLUSH] has_intent=False` exited immediately without wasting Gemini quota (`0/1`) or touching Notepad (`EXEC_REPORTS=[]`, `orchestrator_shutdown=1.258 ms`, `leaked_tasks=[]`).
  - **Run Command Directly in Interactive PowerShell When Speaking at Keyboard**:
  ```powershell
  $env:AI_MAX_CALLS_PER_SESSION="1"; $env:AI_MAX_RETRIES="0"; .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-audio --enable-ai --enable-execution --duration 45
  ```
