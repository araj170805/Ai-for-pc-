# SkyPilot AI — Performance & Reliability Benchmarks

**Release Commit Audited**: `2c4b7a8` (`feat: finalize SkyPilot AI release`)  
**Scope Notice**: This report compiles actual observed measurements from repository offline benchmarks (`benchmarks/README.md`), verified offline QA (`docs/TEST_REPORT.md`), and prior controlled live Windows 11 sessions (`docs/LIVE_TEST_REPORT.md` and prior audio diagnostics). No synthetic hardware numbers are fabricated, and unavailable metrics are explicitly marked **`Not measured`**.

---

## 1. Executive Summary

SkyPilot AI is a local-first, four-loop (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`) multimodal desktop agent for Windows 11 designed to minimize unnecessary cloud API calls while keeping local perception and desktop validation deterministic and bounded.

Key observed performance characteristics on the target Windows 11 laptop (`AMD Ryzen 7 7840HS`, `15.29 GiB RAM`, `1920x1080` single display):

- **Fast local safety & filtering gates**: Downsampled OpenCV grayscale diffing (`2.80–4.95 ms` avg in live tests), Silero ONNX VAD (`0.2069 ms`/block avg in synthetic benchmark; `0.482–0.69 ms` in live loops), and local `ActionValidator` + `CoordinateMapper` (`0.0090 ms` avg) introduce negligible overhead compared to cloud inference.
- **External latency dominated by LLM round-trip**: Two individual live `gemini-3.5-flash-lite` inference calls measured **`2888.07 ms`** and **`5604.64 ms`**, making Gemini API RTT roughly 3x–6x larger than local Whisper STT (`837.79 ms` historical avg; `2091.7 ms` in an earlier un-normalized `25 s` test) and orders of magnitude larger than local validation/dispatch (`< 110 ms`).
- **Offline QA & Stability (`2c4b7a8`)**: **`129` tests collected (`126 passed`, `0 failed`, `3 skipped`)**, `ruff check .` (`0` errors), `ruff format --check .` (`83` files formatted), `uv pip check` (`66` packages compatible), `--check-config` (`0`), `--execute-dry-run` (`0`), and `--demo-mock` (`0`).

---

## 2. System Under Test

| Subsystem | Module(s) | Key Performance & Resource Controls |
| :--- | :--- | :--- |
| **Configuration & State** | `app/core/config.py`, `app/core/state.py`, `app/core/events.py` | Bounded buffers (`LatestFrameBuffer` cap=1, `LatestInferenceQueue` cap=1 coalescing, `BoundedBatchQueue` cap=4, `AsyncEventBus` cap=64) and lock-guarded `SessionBudgetLimiter`. |
| **Screen Perception (`OBSERVE`)** | `app/perception/screen.py`, `app/perception/privacy.py` | Single-worker `mss.MSS()` GDI thread, downsampled grayscale SHA-256 + `absdiff` 3-tier filtering (`UNCHANGED` / `MINOR` / `SIGNIFICANT`), JPEG encoding only on `SIGNIFICANT`, and Win32 fail-closed `PrivacyGate`. |
| **Voice Perception (`LISTEN`)** | `app/perception/audio.py`, `app/perception/vad.py` | Non-blocking `sounddevice` callback, `48 kHz -> 16 kHz` in-memory downsampling, bounded `AudioFrameBuffer` (128 blocks), Silero ONNX / WebRTC VAD, bounded `20x` segment normalization, CPU `int8` `faster-whisper`, hallucination & punctuation-normalized duplicate suppression. |
| **Multimodal Reasoning (`INFER`)** | `app/intelligence/gemini.py`, `commands.py`, `intent.py` | Lazy `google-genai` client, `prepare_screen_frame_for_api` resizing/JPEG compression (`1280px` / `q=65`), atomic budget & dedup check, bounded transient backoff, and terminal session budget exhaustion latch. |
| **Desktop Execution (`EXECUTE`)** | `app/execution/controller.py`, `validator.py`, `coordinates.py`, `mouse.py`, `keyboard.py`, `emergency.py`, `results.py` | Sequential `ThreadPoolExecutor(max_workers=1)`, `pyautogui.FAILSAFE=True`, 8-gate `ActionValidator`, Win32 DPI certainty checks, single-use confirmation binding with `30 s` timeout, independent Win32 emergency hotkey (`ctrl+alt+shift+escape`), explicit `ExecutionLifecycleState` (`CANCELLED` vs `UNCERTAIN` vs `EMERGENCY_STOPPED`). |
| **Audit & Metrics** | `app/monitoring/audit.py`, `logger.py`, `metrics.py` | `time.perf_counter_ns()` telemetry, `SecretRedactingFilter`, non-blocking rotating JSONL `AuditLogger` (`artifacts/skypilot_audit.jsonl`, typed text & secrets omitted). |

---

## 3. Hardware & Software Environment

All environment metadata below was directly verified on the evaluation host unless noted otherwise:

| Component | Verified Specification |
| :--- | :--- |
| **Operating System** | Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit) |
| **Python Runtime** | Python `3.12.14` (`.venv` provisioned via `uv`) |
| **CPU** | AMD Ryzen 7 7840HS w/ Radeon 780M Graphics (`8` cores / `16` logical processors) |
| **System RAM** | `15.29 GiB` usable (`16 GB` nominal) |
| **GPUs** | NVIDIA GeForce RTX 4050 Laptop GPU (Driver `32.0.16.1091`, `6141 MiB` VRAM reported by `nvidia-smi` in `docs/LIVE_TEST_REPORT.md`); AMD Radeon Graphics integrated |
| **Display Geometry** | Single-panel primary display (`\\.\DISPLAY1`), `1920x1080` physical pixels, `120 DPI` (`125%` scaling; virtualizes to `1536x864` at `awareness=0`) |
| **Microphone Input** | `[13] Microphone Array 1 (AMDAfdInstall Wave Microphone - 1)` (`Windows WDM-KS`, `48000 Hz` hardware capture -> `16000 Hz` mono internal) |
| **AI Model Used (Live)** | `gemini-3.5-flash-lite` via `google-genai 3.12.0` (`AI_ENABLED=false` by default) |
| **Audio Transcription Mode** | `faster-whisper 1.2.1` (`base`, `ctranslate2 4.9.4`) running in **CPU `int8`** mode (`CUDA` 12 `cublas64_12.dll`/`cudnn` absent -> automatic CPU fallback); VAD via `onnxruntime 1.32.0` Silero ONNX / `webrtcvad-wheels 2.0.14.post1` |
| **Core Library Versions** | `pydantic 2.14.4`, `pydantic-settings 2.16.4`, `mss 10.2.0`, `opencv-python 5.1.0.95`, `sounddevice 0.5.6`, `pyautogui 0.9.54`, `numpy 2.5.5`, `pillow 13.0.0`, `pytest 9.2.0`, `ruff 0.17.8` |
| **Power Profile / Thermal State** | `Not measured` (Windows power plan and thermal throttling logs were not recorded during prior runs) |

---

## 4. Benchmark Methodology

Benchmarks in this repository strictly separate five evidence classes using `time.perf_counter_ns()` and `time.process_time_ns()` without synthetic estimates:

1. **Live Hardware Measurements**: Executed against real Windows 11 display (`mss`), real microphone (`sounddevice`), and real PyAutoGUI Win32 dispatch on an isolated Notepad target (`docs/LIVE_TEST_REPORT.md` Tests A, B, D, E, H2; `benchmarks/screen_benchmark.py --mode hardware`).
2. **Live API Measurements**: Single-request `google-genai` observations (`models.list()` and isolated `gemini-3.5-flash-lite` calls) with provider-returned `usage_metadata`.
3. **Offline Synthetic Tests**: Reproducible multi-iteration scripts fed with deterministic in-memory PNG/NumPy arrays (`benchmarks/audio_benchmark.py`, `benchmarks/screen_benchmark.py --mode mock`) or local Windows SAPI waveforms (`test_offline_synthetic_speech_pipeline_with_cached_whisper`).
4. **Mocked Integration Tests**: Concurrent four-loop `Orchestrator` pipelines (`test_h1_four_loop_matrix.py`, `benchmarks/orchestrator_benchmark.py`, `--demo-mock`) substituting test doubles for MSS, microphone callbacks, Gemini SDK, and PyAutoGUI.
5. **Automated Unit Tests**: Fast hardware-free tests validating configuration, buffers, VAD hysteresis, error classification, audit rotation/redaction, and safety gates (`pytest`).

---

## 5. Screen Observation Benchmarks

### A. Live Desktop Test A (`--observe-demo --duration 2 --monitor 1`)

Result from a specific `2 s` live test run recorded in `docs/LIVE_TEST_REPORT.md` (not a universal guarantee across changing workloads or GPUs):

| Metric | Observed Value |
| :--- | :--- |
| **Resolution / Monitor** | `1920x1080`, monitor `1` (`PrivacyGate`: `chrome.exe`, `privacy_allowed=True`) |
| **Captured Frames** | `20` |
| **Published Frames (`SIGNIFICANT`)** | `4` |
| **Unchanged Frames (`UNCHANGED`)** | `9` (`45.0%` filtered without full encode) |
| **Minor Changes (`MINOR`)** | `7` (`35.0%` filtered without full encode) |
| **Significant Changes (`SIGNIFICANT`)** | `4` (`20.0%` published to `LatestFrameBuffer`) |
| **Replaced Frames (`dropped_frames`)** | `3` (1 unread slot preserved via latest-frame-wins) |
| **Effective FPS** | `9.97 FPS` (target `SCREEN_CAPTURE_FPS=10`) |
| **Average Capture Latency** | `23.64 ms` |
| **Average Processing Latency** | `4.95 ms` |

*Context from subsequent live 4-loop runs (`docs/LIVE_TEST_REPORT.md`)*: During `30 s` (`301` frames) and `45 s` (`452` frames) live runs on a mostly static Notepad window, capture averaged `27.96 ms` and `26.18 ms`, processing averaged `3.05 ms` and `2.80 ms`, and static/minor filtering suppressed `295/301` (`98.0%`) and `449/452` (`99.3%`) frames respectively.

### B. Reproducible Scripted Benchmarks (`benchmarks/screen_benchmark.py`, 60 Iterations)

Recorded on `2026-12-22` (`benchmarks/README.md`, `1920x1080`, JPEG encode):

| Mode | Effective FPS | Capture Latency (avg / p50 / p95 / max) | Processing Latency (avg / p50 / p95 / max) | Published / Replaced |
| :--- | :--- | :--- | :--- | :--- |
| **Hardware MSS (`--mode hardware`)** | `35.61 FPS` | `23.374 / 23.018 / 26.922 / 29.268 ms` | `3.120 / 2.678 / 3.891 / 16.219 ms` | `1` published (`59` static filtered) / `0` replaced |
| **Mock In-Memory (`--mode mock`, alternating frames)** | `93.23 FPS` | `0.001 / 0.001 / 0.002 / 0.004 ms` | `10.055 / 9.808 / 12.048 / 16.096 ms` | `60` published / `59` replaced |

*Interpretation*: Mock mode forces a visual diff and JPEG encode on every frame (`~10.06 ms` avg processing), whereas real static desktop captures filter redundant frames in `~2.68 ms` (`p50`) after frame 1.

---

## 6. Audio Pipeline Benchmarks

### A. Pipeline Configuration & Resampling Behavior
- **Capture**: Explicit opt-in only (`AUDIO_ENABLED=false` by default). Hardware stream on `[13] Microphone Array 1` opens at `48000 Hz`, converts to mono float32, sanitizes non-finite samples (`np.nan_to_num`), and downsamples by integer `3x` block averaging to `16000 Hz` inside `_on_audio_callback()` (`32 ms` blocks, `512` samples @ `16 kHz`).
- **Buffering & VAD**: `AudioFrameBuffer(maxsize=128)` uses drop-oldest eviction; `SpeechSegmenter` applies Silero VAD (`threshold=0.5`, `pre_roll=300 ms`, `min_speech=250 ms`, `silence=600 ms`, `post_roll=150 ms`, `max_segment=15000 ms`).
- **Normalization & Execution**: `normalize_segment_for_whisper()` runs only on finalized segments with `0.005 <= peak <= 0.35`, targeting `0.7` peak with a hard `20x` gain cap, leaving original segments unchanged and passing `WHISPER_LANGUAGE=en` to CPU `int8` `faster-whisper` `base`.

### B. Prior Live Diagnostic Observation *(Pre-Final Release — Historical Diagnostic Run)*

> **Important Scope Clarification**: The measurements below come from an earlier live diagnostic session conducted prior to the final Stage B–D release (`2c4b7a8`). They are **not** measurements from post-final-release live execution.

| Metric | Observed Value (Previous Live Diagnostic) |
| :--- | :--- |
| **Input / Processing Sample Rate** | `48000 Hz` -> `16000 Hz` mono |
| **Execution Mode** | `faster-whisper` `base` on **CPU `int8`** (`Silero VAD`) |
| **Audio Blocks Processed / Dropped** | `1407` processed / `0` dropped |
| **Non-Finite / Clipped Samples** | `0` non-finite / `0` clipped |
| **Maximum VAD Probability** | `0.9831` (`threshold=0.5`) |
| **Speech Blocks Flagged** | `197` |
| **Accepted Transcripts** | `8` |
| **Average STT Latency** | `837.79 ms` *(whisper segment transcription)* |

*(Additional repository-logged runs in `docs/LIVE_TEST_REPORT.md`: Whisper cache+warmup+Silero+stream startup took `3.73 s` in `--listen-diagnostic` [1412.0 ms model load + 1534.8 ms warmup + 160.5 ms Silero + 588.2 ms device resolve + 35.4 ms first AudioFrame]; an earlier pre-normalization 25 s `--listen-demo` processed `782` blocks with `0` drops, `avg_cap=6.31 ms`, `avg_vad=0.69 ms`, and `2091.7 ms` STT on a `2080 ms` segment; Phase H2 `30 s` and `45 s` runs recorded `0` drops across `940` and `1410` blocks at `31.23 Hz`.)*

### C. Reproducible Synthetic VAD & Buffer Benchmark (`benchmarks/audio_benchmark.py`, 200 Iterations)

Recorded on `2026-12-22` (`benchmarks/README.md`, CPU execution, excludes Whisper STT):

| VAD Backend | Simulated Audio | Per-Block Latency (avg / p50 / p95 / max) | Wall Time & Realtime Factor |
| :--- | :--- | :--- | :--- |
| **Silero ONNX (`32 ms` blocks)** | `6.4 s` | `0.2069 / 0.1895 / 0.2970 / 0.6768 ms` | `0.0421 s` (`151.91x` realtime) |
| **WebRTC VAD (`20 ms` blocks)** | `4.0 s` | `0.0284 / 0.0214 / 0.0350 / 0.7562 ms` | `0.0062 s` (`648.17x` realtime) |

---

## 7. Gemini Inference Benchmarks

### A. Configuration & Budget Controls
- **Model**: `gemini-3.5-flash-lite` (Note: earlier Test C2 attempt against `gemini-2.5-flash` failed with HTTP `404 NOT_FOUND`).
- **Budget & Retry Settings**: Controlled live tests enforced `AI_MAX_CALLS_PER_SESSION=1` and `AI_MAX_RETRIES=0` (`SessionBudgetLimiter` defaults in `.env` are `50` calls/session, `6` calls/min, `2 s` cooldown, `AI_MAX_RETRIES=2`, `AI_REQUEST_TIMEOUT_SECONDS=15`).
- **Exhaustion & Validation**: Once `session_calls >= max_calls_per_session`, `Orchestrator._latch_inference_budget_exhausted()` terminates inference for that session without repeated SDK calls or warning spam; responses are parsed into `GeminiStructuredOutput` -> `CommandBatch` and stale `intent_version` outputs are discarded locally.

### B. Individual Live Observations (`docs/LIVE_TEST_REPORT.md` Tests C2 & D)

> **Statistical Note**: Only **two** successful live inference observations (plus one `959.0 ms` read-only `models.list()` lookup and one `503 UNAVAILABLE` failure in `H2-R2`) exist. Sample size `n = 2` is **not** statistically significant; `p95`, variance, and average live latency are **`Not measured`** and intentionally omitted.

| Observation | Context | Preprocessing Latency | Inference Latency (RTT) | Tokens (Prompt / Output / Total) | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live Test C2** | `1920x1080` (`217,166 B`) -> `1280x720` JPEG (`119,279 B`, `q=65`) | `77.17 ms` | **`5604.64 ms`** | `1317` / `95` / `1412` | `1/1` budget; proposed `wait(100ms)` rejected safely by allowlist |
| **Live Test D** | Isolated `Notepad.exe`, prompt `"Type Hello from SkyPilot AI"` | `Not separately logged` | **`2888.07 ms`** | `1321` / `168` / `1489` | Confirmed `click` + `type` executed (`2/2`) |
| **Live Test H2-R2 (First Retry)** | Interactive voice session (`AI_MAX_CALLS_PER_SESSION=1`, `AI_MAX_RETRIES=0`) | `Not separately logged` | `Not measured` *(503 overload)* | `0` *(failed `503`)* | `503 UNAVAILABLE` consumed `1/1`; drove terminal latch fix |

### C. Mocked Pipeline & Preprocessing Benchmark (`benchmarks/gemini_benchmark.py`, 50 Iterations)

Recorded on `2026-12-22` (`benchmarks/README.md`, `1920x1080` synthetic PNG `8594 B` -> `1280x720` JPEG `5686 B`, mocked SDK):

| Stage | Avg (ms) | P50 (ms) | P95 (ms) | Max (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **`prepare_screen_frame_for_api`** | `68.3887` | `68.3328` | `71.7080` | `73.6422` |
| **`_build_prompt_text`** | `0.0214` | `0.0200` | `0.0273` | `Not recorded in summary` |
| **Mocked `infer_actions` (E2E mocked)** | `79.9661` | `68.3431` | `72.1783` | `Not recorded in summary` |
| **`_parse_model_output`** | `0.0238` | `0.0189` | `0.0478` | `Not recorded in summary` |
| **Pydantic Validation (`CommandBatch`)** | `0.0340` | `0.0292` | `0.0484` | `Not recorded in summary` |

*(Real Gemini network latency in `gemini_benchmark.py` is **`Not measured`** because `--live-api` was intentionally never invoked.)*

---

## 8. Desktop Execution Benchmarks

### A. Safety Controls, Confirmation & Cancellation Mechanics
- **Pre-Dispatch Firewall**: `ActionValidator` + `CoordinateMapper` check allowlist, age, `intent_version`, DPI uniformity/bounds, key/text constraints, `PrivacyGate`, and single-use confirmation before every action.
- **Confirmation Latency Overhead**: **`Not measured`** (interactive CLI wait time depends entirely on human response latency; automated timeout defaults to denial after `CONFIRMATION_TIMEOUT_SECONDS=30`).
- **Cancellation & Input Release**: Cancelling while `AWAITING_CONFIRMATION` resolves cleanly as `CANCELLED` (`worker_completed=True`, `uncertain=False`). Cancelling during worker execution marks `UNCERTAIN`, immediately calls `mouse_executor.emergency_release()` (`mouseUp`) and `keyboard_executor.emergency_release()` (`keyUp`), and awaits `_worker_executor.shutdown(wait=True)` on `stop()` so no worker continues past `STOPPED`.

### B. Observed Live Execution & Emergency-Stop Measurements (`docs/LIVE_TEST_REPORT.md`)

- **Confirmed Notepad Execution (`Test D`, 2 commands — single observation, not a multi-iteration benchmark)**:
  - `click(300, 300)`: validation `0.482 ms`, OS dispatch `60.752 ms`
  - `type('Hello from SkyPilot AI')`: validation `0.428 ms`, OS dispatch `106.876 ms`
  - Post-execution `ScreenObserver` check: **`24.0447%`** visual change (`ChangeLevel.SIGNIFICANT`, `screen_changed=True`).
  - *Note*: Aggregate multi-iteration live PyAutoGUI p50/p95/avg latency across varying UI workloads is **`Not measured`**.
- **Emergency Stop (`Test E` — `ctrl+alt+shift+escape`)**:
  - Background Win32 `GetAsyncKeyState` poll (`poll_interval_s=0.03`): **`32.23 ms`** detection latency.
  - Tracked held inputs (`mouse` buttons and `keyboard` modifiers) were released via `mouseUp`/`keyUp`, pending commands (`TYPE('should_never_execute')`) were cancelled before execution, and subsequent dispatch stayed blocked until explicit `reset()`.

### C. Mocked Execution Controller Benchmark (`benchmarks/execution_benchmark.py`, 100 Iterations)

Recorded on `2026-12-22` (`benchmarks/README.md`, `_NoOpPyAutoGUI` double, single worker thread):

| Stage | Avg (ms) | P50 (ms) | P95 (ms) | Max (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **`ActionValidator` + `CoordinateMapper`** | `0.0090` | `0.0083` | `0.0133` | `0.0272` |
| **Worker Handoff + Mocked Dispatch** | `0.2052` | `0.1774` | `0.2694` | `1.1644` |
| **End-to-End `execute_command` (mocked)** | `0.2169` | `0.1889` | `0.2913` | `1.1987` |

*(Real OS mouse/keyboard distribution statistics across varied applications: **`Not measured`**.)*

---

## 9. Orchestration & Reliability Benchmarks

### A. Synthetic Four-Loop Coordination Benchmark (`benchmarks/orchestrator_benchmark.py`, 25 Iterations)

Recorded on `2026-12-23` (`benchmarks/README.md`, mocked capture/Gemini/PyAutoGUI):

| Metric | Observed Value |
| :--- | :--- |
| **`AsyncEventBus` Delivery (`publish -> get`)** | `avg=0.0029 ms`, `p50=0.0020 ms`, `p95=0.0066 ms`, `max=0.0169 ms` |
| **`LatestInferenceQueue` Coalescing (`put -> get`)** | `avg=0.0023 ms`, `p50=0.0018 ms`, `p95=0.0041 ms`, `max=0.0087 ms` |
| **Mocked 4-Loop Throughput** | `31.43 cycles/sec` (`25` actions executed) |
| **Shutdown & Cancellation Latency** | `0.5068 ms` |

### B. Live Shutdown & Offline H1 Fault/Queue Evidence
- **Live Teardown Latencies (`docs/LIVE_TEST_REPORT.md`)**: `38.248 ms` (`Test H2`, `30 s` run with `0` leaked asyncio tasks) and `1.258 ms` (`Test H2` retry, `45 s` run with `0` leaked asyncio tasks).
- **Bounded Queue Saturation & Cleanup (`tests/integration/test_h1_four_loop_matrix.py`)**: Verified `LatestFrameBuffer` (`19/20` dropped, cap=1), `AudioFrameBuffer` (`10/14` dropped, cap=4), `LatestInferenceQueue` (preserves `user_instruction` priority over `screen_updated`, cap=1), `BoundedBatchQueue` (`4/8` dropped, cap=4), `AsyncEventBus` (`16/80` dropped, cap=64), `PrivacyGate` window switching (blocks & clears frame on `1password.exe`, resumes on `notepad.exe`), mic/Gemini-timeout/screen-error fault isolation, and `0` leaked `loop-`/`infer-`/`wait-` tasks + thread count returning to baseline.

---

## 10. Automated Testing Results

Latest verified QA run on release commit `2c4b7a8` (`docs/TEST_REPORT.md`, offline/mocked external hardware and APIs):

| Verification Command | Collected | Passed | Failed | Skipped | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `.venv\Scripts\python.exe -m pytest -q` | `129` | **`126`** | **`0`** | `3` | `16.06 s` runtime; `3` skipped are `@pytest.mark.hardware` smoke tests (`test_audio_hardware_smoke.py`, `test_execution_hardware_smoke.py`, `test_screen_hardware_smoke.py`). |
| `.venv\Scripts\python.exe -m ruff check .` | — | **PASS** | `0` | — | `All checks passed!` |
| `.venv\Scripts\python.exe -m ruff format --check .` | `83` files | **PASS** | `0` | — | `83 files already formatted` |
| `uv pip check --python .venv\Scripts\python.exe` | `66` pkgs | **PASS** | `0` | — | `All installed packages are compatible` (`9 ms`) |
| `.venv\Scripts\python.exe main.py --check-config` | — | **PASS** | `0` | — | Safe defaults verified, `GEMINI_API_KEY` redacted |
| `.venv\Scripts\python.exe main.py --execute-dry-run` | — | **PASS** | `0` | — | `dry_run_count=2`, zero OS IO |
| `.venv\Scripts\python.exe main.py --demo-mock` | — | **PASS** | `0` | — | Mocked 4-loop Notepad walkthrough (`outcome_verified=True`) |

**Live vs. Mocked Distinction**: The `126` passing tests prove correctness of local state machines, concurrency, budget guards, schema/safety validation, privacy fail-closed logic, and rotating audit logging under deterministic test doubles. They do **not** establish real-world hardware WER or live Gemini API SLA.

---

## 11. Performance Analysis & Findings

1. **Fast, Deterministic Local Gates**: Local validation (`0.0090 ms`), event/queue handoffs (`0.0023–0.0029 ms`), Silero ONNX VAD (`0.2069 ms`/block), and downsampled grayscale diffing (`~2.7–5.0 ms`) consume negligible CPU budget relative to frame capture (`~23–28 ms`) and downstream inference.
2. **External Gemini Latency Dominates End-to-End Responsiveness**: Live `gemini-3.5-flash-lite` RTT (`2888.07 ms` and `5604.64 ms`) accounts for the majority of voice-command-to-action latency (~`2.9–5.6 s` network + inference vs. `~68–77 ms` JPEG prep and `< 0.5 ms` local parsing/validation). Because interactive confirmation adds human review time on top, SkyPilot targets **safe asynchronous task execution**, not sub-second closed-loop gaming/cursor servoing.
3. **Whisper STT Dependency on CPU `int8` & Audio Gain**: Without compatible CUDA 12 runtime DLLs on Windows (`cublas64_12.dll`/`cudnn`), `faster-whisper` runs safely in CPU `int8` mode (~`837.79 ms` avg in prior diagnostic vs. `2091.7 ms` on an earlier un-normalized `2.08 s` segment). Segment normalization (`20x` cap on `0.005–0.35` peak) addresses quiet array microphones without amplifying noise floors, while `WHISPER_LANGUAGE=en` removes per-segment language detection ambiguity.
4. **Coalescing & Bounded Queues Control Memory & Cost**: `LatestFrameBuffer` (capacity 1) and local `UNCHANGED`/`MINOR` filtering eliminated `98%–99.3%` of static frames during `30 s` and `45 s` idle Notepad sessions, keeping RAM bounded and preventing static desktops from flooding `INFER` or spending Gemini tokens (`0/1` spent during idle H2 runs).
5. **Safety & Audit Overhead**: Per-action `PrivacyGate` probing, `WindowsMonitorDiscovery` snapshot checks, rotating JSONL audit writes, and explicit `[y/N]:` confirmation intentionally trade raw speed for fail-closed OS safety. Automated validation + audit overhead stays well under `1 ms` per command (`0.428–0.482 ms` validation observed live), while operator confirmation latency is bounded via `CONFIRMATION_TIMEOUT_SECONDS=30`.

*Note: No comparative measurements against third-party computer-use agents were performed, and no cross-system speed superiority claims are made.*

---

## 12. Known Bottlenecks & Optimization Opportunities

| Bottleneck | Impact | Potential Engineering Optimization (Future Work) |
| :--- | :--- | :--- |
| **Cloud Gemini Round-Trip (`~2.9–5.6 s`)** | Primary determinant of end-to-end latency; transient `503` failures can exhaust tight `1/session` budgets. | Keep frame payloads compact (`AI_MAX_IMAGE_DIMENSION`), use targeted context prompts, and tune `AI_MAX_CALLS_PER_SESSION` / `AI_MAX_RETRIES` for production quotas. |
| **CPU `int8` Whisper Execution** | `~0.8–2.1 s` per utterance when CUDA 12 runtime libraries are absent. | Provision matching CUDA 12 (`cublas64_12`, `cudnn`) on NVIDIA RTX 4050 hosts to enable `float16` GPU inference automatically via `WHISPER_DEVICE=auto`. |
| **PIL PNG-to-JPEG Resize (`~68–77 ms`)** | Runs per `INFER` attempt when `ScreenFrame` isn't already within `AI_MAX_IMAGE_DIMENSION`. | Encode screen captures directly to `<= 1280px` JPEG inside `ScreenObserver` when `SIGNIFICANT` to skip double compression. |
| **Synchronous PyAutoGUI Worker Cancellation** | `asyncio.Task.cancel()` cannot preempt an active Win32 call until `shutdown(wait=True)` completes. | Short-interval atomic actions + `UNCERTAIN` flagging already isolate risk cleanly; chunking long `write()` strings could bound worst-case wait. |
| **Global Diff Threshold (`2.0%`)** | Very small localized changes (single typed line) may classify as `MINOR` (`~0.1–1.5%`). | `_infer_loop()` already captures an on-demand encoded frame if the cached frame exceeds `FRAME_MAX_AGE_MS`; lower `SCREEN_CHANGE_THRESHOLD` carefully only if continuous UI tracking is needed. |

---

## 13. Limitations & Benchmark Validity

1. **No Statistically Significant Repeated Live Dataset**: Multi-iteration live distributions (`p50`/`p95`/`p99`) exist **only** for offline/synthetic benchmarks (`benchmarks/*.py`) and hardware `ScreenObserver` capture; live STT (`837.79 ms` avg in one diagnostic session) and live Gemini (`n = 2` calls) are point observations, not repeated statistical benchmarks.
2. **Gemini Measurements Are Individual Observations**: Only `2` successful `gemini-3.5-flash-lite` requests were executed during controlled live testing (`5604.64 ms` and `2888.07 ms`), alongside `1` `models.list()` (`959.0 ms`) and `1` transient `503` failure.
3. **Full End-to-End Live 4-Loop Path Not Revalidated Post-Fix**: While Stages A, C1, C2, D, and E passed individually and mocked 4-loop QA (`126 passed`) verifies the Stage B–D H2-R2 fixes (`AuditLogger`, `ExecutionLifecycleState`, terminal budget latch), combined live `Mic -> Whisper -> Gemini -> Confirmed Notepad -> Audit Log -> Outcome Verification` has **not** been re-run live on commit `2c4b7a8`.
4. **Mixed-DPI Multi-Monitor Hardware Not Live Verified**: Tested on a single `1920x1080` (`120 DPI`) panel only; mixed-DPI rejection (`CoordinateMapper`) is verified through mocked `MonitorTopologySnapshot` tests.
5. **CPU vs. GPU Benchmarks Not Run Systematically**: Whisper CUDA `float16` throughput was not benchmarked because CUDA 12 `cublas`/`cudnn` runtime DLLs were not installed in the host environment.
6. **Mocked Tests Validate Logic, Not Hardware Timing**: `gemini_benchmark.py`, `execution_benchmark.py`, `orchestrator_benchmark.py`, and `--demo-mock` replace network/hardware latency with `< 0.3 ms` in-memory stubs.

---

## 14. Reproducibility Instructions

### A. Zero-Cost, Zero-Hardware Verification Commands (Safe Anywhere)

```powershell
# 1. Validate redacted configuration & safe defaults
.venv\Scripts\python.exe main.py --check-config

# 2. Verify dependency compatibility & code quality
uv pip check --python .venv\Scripts\python.exe
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .

# 3. Run full automated offline test suite (mocks hardware & Gemini)
.venv\Scripts\python.exe -m pytest -q

# 4. Run validation dry-run & offline mocked 4-loop Notepad demo
.venv\Scripts\python.exe main.py --execute-dry-run
.venv\Scripts\python.exe main.py --demo-mock
```

### B. Reproducible Synthetic / Offline Component Benchmarks (`benchmarks/`)

```powershell
# Synthetic screen diff + JPEG processing benchmark (no display dependency)
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode mock --iterations 60

# Local Silero ONNX and WebRTC VAD per-block latency (no microphone required)
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend silero --iterations 200
.venv\Scripts\python.exe benchmarks/audio_benchmark.py --backend webrtc --iterations 200

# Mocked Gemini preprocessing & schema parsing benchmark (0 API calls)
.venv\Scripts\python.exe benchmarks/gemini_benchmark.py --iterations 50

# Mocked execution validation & worker dispatch benchmark (0 OS input)
.venv\Scripts\python.exe benchmarks/execution_benchmark.py --iterations 100

# Mocked 4-loop orchestrator coordination benchmark
.venv\Scripts\python.exe benchmarks/orchestrator_benchmark.py --iterations 25
```

### C. Explicit Opt-In Local Diagnostics *(Zero Gemini Credits, Zero OS Input)*

Run only when intentionally evaluating local Windows screen/audio hardware:

```powershell
# List input microphones without recording
.venv\Scripts\python.exe main.py --list-audio-devices

# Bounded 2-second screen capture & OpenCV diff telemetry (requires unlocked desktop)
.venv\Scripts\python.exe main.py --observe-demo --duration 2 --monitor 1

# Reproducible hardware screen capture benchmark (60 iterations)
.venv\Scripts\python.exe benchmarks/screen_benchmark.py --mode hardware --iterations 60

# Read-only audio/VAD diagnostic (prompts interactively unless --activate-mic is passed)
.venv\Scripts\python.exe main.py --listen-diagnostic --duration 15
```

*(Live Gemini `--enable-ai` and live desktop `--enable-execution` commands require explicit operator opt-in and confirmation per [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) and are omitted from default benchmark reproduction.)*

---

## 15. Final Assessment

SkyPilot AI meets its architectural performance and reliability goals for a Windows 11 safety-first multimodal desktop agent: local perception filtering, bounded buffers, fail-closed `PrivacyGate`, deterministic execution validation/cancellation states, rotating redacted `AuditLogger`, and terminal session-budget protection impose sub-millisecond coordination overhead while cleanly isolating multi-second cloud Gemini and local Whisper latencies. Complete offline QA (`126 passed, 0 failed, 3 skipped`), Ruff checks (`0` issues across `83` files), and synthetic stage benchmarks support **submission readiness**, with live post-fix 4-loop E2E and mixed-DPI hardware runs transparently scoped as pending operator hardware verification.
