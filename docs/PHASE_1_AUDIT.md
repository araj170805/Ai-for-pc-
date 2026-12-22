# Phase 1 Code, Security & Performance Audit — SkyPilot AI

**Audit Scope**: Local Screen Perception Engine (`app/perception/screen.py`, `app/core/events.py`, `main.py`, `benchmarks/screen_benchmark.py`, `tests/unit/test_screen_perception.py`, `tests/integration/test_screen_hardware_smoke.py`, `.env.example`, `.gitignore`, `docs/ARCHITECTURE.md`, `README.md`, `AGENTS.md`).  
**Baseline Verified Before Audit Edits**: `39 passed, 1 skipped` (`pytest`), `0` Ruff lint/format errors.

---

## 1. Verified Working Functionality

- **Thread-Affine Windows Capture (`ScreenObserver`)**: `mss.MSS()` creation, `grab()`, and `close()` execute exclusively on a single-worker `ThreadPoolExecutor(max_workers=1, thread_name_prefix="skypilot-screen")`, keeping Windows GDI handles thread-affine and off the `asyncio` event loop.
- **Monitor Selection & Geometry**: Validates `SCREEN_MONITOR_INDEX` against `sct.monitors`, rejects out-of-range indices and non-positive dimensions with `InvalidMonitorError`, and closes the temporary `mss` handle on failure.
- **OpenCV Local Change Detection**:
  - `convert_bgra_to_grayscale()` handles both 4-channel BGRA and 3-channel BGR inputs.
  - `downsample_grayscale()` downscales frames to `max_width=320` using `cv2.INTER_AREA`.
  - SHA-256 hashing of downsampled grayscale bytes detects exact duplicates (`ChangeLevel.UNCHANGED`, `is_duplicate=True`) without encoding JPEG bytes.
  - `compute_mean_abs_diff_percent()` uses `cv2.absdiff` to separate `UNCHANGED`, `MINOR`, and `SIGNIFICANT` frames against `SCREEN_CHANGE_THRESHOLD`.
- **Latest-Frame-Wins Buffer (`LatestFrameBuffer`)**: Capacity-1 buffer overwrites unread frames on `put()`, tracks `dropped_frames` and `total_received`, uses `asyncio.Event` wakeups without busy polling, and handles `get_latest(timeout=...)` cancellation/timeouts cleanly.
- **Timing & Metrics**: `ScreenFrame` timestamps capture end via `time.perf_counter_ns()` and tracks `capture_latency_ms` and `processing_latency_ms`.

---

## 2. Security Audit Findings (A6)

| ID | Severity | Finding & Verification | Status / Recommendation |
| :--- | :--- | :--- | :--- |
| SEC-01 | **CRITICAL** (Historical Working-Tree Exposure) | A previous session report noted a non-empty `GEMINI_API_KEY` had briefly existed in `.env.example` in the working tree. Inspection of Git commits `84258dc` and `9185a63` confirmed `GEMINI_API_KEY` length was `0` in **both** committed snapshots (`git rev-list --all`), and `.env.example` currently has `GEMINI_API_KEY=` (`len=0`). No `.env` file is tracked (`git ls-files`), and `.gitignore` excludes `.env`, `.env.*` (`!.env.example`), `*.pem`, `*.key`, and `artifacts/*`. | **Action Required by User**: Because the credential appeared in a prior local working-tree diff/report, **rotate that Gemini API key in Google AI Studio** as a precaution. No Git history rewrite is needed because neither commit in history ever contained the key. |
| SEC-02 | **MEDIUM** | `app/monitoring/logger.py` regex `_SECRET_PATTERNS[0]` matches `AIza...` keys, while newer Google token formats (e.g., `AQ....`) rely on explicit registration in `SecretRedactingFilter(secrets=...)`. | Keep `SecretRedactingFilter(secrets=settings.secret_values())` mandatory on all loggers; optionally extend regex patterns in a future security hardening pass. |

---

## 3. Bugs, Edge Cases & Architectural Findings

| ID | Severity | Component | Finding | Action |
| :--- | :--- | :--- | :--- | :--- |
| BUG-01 | **HIGH** | `app/perception/screen.py` (`ScreenObserver.run`) | Calling `run()` a second time on the same `ScreenObserver` instance resets `_run_started_ns` and `_run_cpu_started_ns`, but does **not** reset `_frames_captured`, `_frames_published`, `_frames_unchanged`, `_frames_minor_change`, `_frames_significant_change`, `_capture_latency_total_ms`, or `_processing_latency_total_ms`. Subsequent runs report inflated `effective_fps` and skewed averages. | **Fixed in Phase 1** (reset per-run counters at start of `run()`). |
| BUG-02 | **HIGH** | `app/perception/screen.py` (`_grab_and_process_on_worker`) | Empty, `None`, or malformed frames returned by `grab()` (e.g., shape `(0, 0, 4)` or 2-D array) raise `ValueError` or `cv2.error` instead of `ScreenCaptureError`, bypassing structured capture error handling. | **Fixed in Phase 1** (validate `raw_shot` shape/non-empty size and wrap conversion errors into `ScreenCaptureError`). |
| BUG-03 | **HIGH** | `app/perception/screen.py` (`ScreenObserver.close`) | `close()` calls `executor.shutdown(wait=True, cancel_futures=True)`. If `close()` is awaited inside a `finally:` block during task cancellation and `await loop.run_in_executor(..., _close_on_worker)` is interrupted, `cancel_futures=True` could drop cleanup before `_sct.close()` finishes. | **Fixed in Phase 1** (shield `_close_on_worker` execution and use `cancel_futures=False` after queuing cleanup). |
| BUG-04 | **MEDIUM** | `app/perception/screen.py` (`should_publish_frame`) | When `SCREEN_CHANGE_THRESHOLD=0.0` and `change_score == 0.0` (`is_duplicate=False`), `classify_change()` returns `ChangeLevel.UNCHANGED` (so JPEG bytes are not encoded), yet `should_publish_frame()` returned `True`, publishing an unencoded `UNCHANGED` frame. | **Fixed in Phase 1** (publish only when `classify_change(...) == ChangeLevel.SIGNIFICANT`). |
| BUG-05 | **MEDIUM** | `app/perception/screen.py` (`_grab_and_process_on_worker`) | Same-aspect-ratio resolution changes (e.g., `1920x1080` -> `2560x1440`) downsample to identical `(320, 180)` dimensions, causing an unchanged screen at a new resolution to be misclassified as `UNCHANGED` instead of notifying downstream consumers of the new geometry. | **Fixed in Phase 1** (track `_prev_frame_size` and treat resolution changes as `SIGNIFICANT`). |
| ARCH-01 | **MEDIUM** | `app/core/events.py` (`LatestFrameBuffer`) | `LatestFrameBuffer` uses `asyncio.Event` and plain attributes without a `threading.Lock`; it is safe only when `put()` / `get_latest()` are called from the `asyncio` event loop thread (currently true in `ScreenObserver.capture_once()`). Calling `put()` directly from a background thread (e.g., `sounddevice` callback) would be unsafe. | **Documented**; Phase 2 audio buffer will use explicit `threading.Lock` + `loop.call_soon_threadsafe` boundary. |
| ARCH-02 | **MEDIUM** | `app/perception/screen.py` (`_active_monitor`) | `_active_monitor` geometry is cached once during `initialize()`. If Windows display resolution or monitor layout changes mid-run, `grab()` continues using stale dimensions until re-initialized. | **Documented** (known Windows limitation; re-init required after display topology change). |
| ARCH-03 | **LOW** | `app/perception/screen.py` (`ScreenObserver.run`) | `on_frame` callback runs inline before the next frame schedule; slow async callbacks can reduce effective capture rate below `SCREEN_CAPTURE_FPS`. | **Documented** (keep `on_frame` lightweight). |

---

## 4. Performance & Benchmark Review (A5)

Measured runs from `benchmarks/screen_benchmark.py` (Windows 11, 1920x1080 primary monitor, 60 iterations, JPEG quality 65):

- **Real Hardware (`--mode hardware`)**:
  - `effective_fps`: `35.61 FPS` (`1.6851s` wall, `1.6875s` CPU).
  - `capture_latency_ms`: `avg=23.374`, `p50=23.018`, `p95=26.922`, `max=29.268`.
  - `processing_latency_ms`: `avg=3.120`, `p50=2.678`, `p95=3.891`, `max=16.219`.
  - **Static-Screen Filtering Efficiency**: On an idle desktop, 1 of 60 frames was published (`98.3%` filtered locally via SHA-256 grayscale deduplication, skipping 59 JPEG encodes).
- **Synthetic Mock (`--mode mock`, alternating changed frames)**:
  - `effective_fps`: `93.23 FPS` (`0.6436s` wall, `2.8281s` process CPU across OpenCV worker threads).
  - `capture_latency_ms`: `avg=0.001` (in-memory array return — **not comparable to real GDI capture**).
  - `processing_latency_ms`: `avg=10.055`, `p95=12.048` (reflects full `1920x1080` BGRA->BGR + JPEG compression cost when every frame changes).
  - `frame_replacements`: `59` of `60` published frames replaced unread predecessors in `LatestFrameBuffer`.
- **Memory Profile**: `LatestFrameBuffer` stores at most 1 `ScreenFrame` (`~50–150 KB` JPEG at 1080p); `_prev_gray_small` holds one `320x180` uint8 array (`~57.6 KB`). No unbounded screenshot list exists.

---

## 5. Test Coverage Gaps Identified (A4)

Existing `tests/unit/test_screen_perception.py` covered basic initialization, 3-tier diffing, buffer replacement, cancellation, and invalid monitor index, but lacked dedicated tests for:
1. Empty/malformed frame (`(0, 0, 4)` or `None`) returned by `grab()`.
2. Repeated `initialize()` -> `close()` -> `initialize()` and consecutive `run()` cycles (stats reset verification).
3. Completely black, completely white, and sudden black-to-white full-screen transitions.
4. Very small localized 1px/2px screen change (`MINOR` classification without falsifying `SCREEN_CHANGE_THRESHOLD`).
5. Dynamic resolution change across consecutive `grab()` calls (`1920x1080` -> `1280x720`).
6. Concurrent producer (`ScreenObserver.run`) + slow consumer (`LatestFrameBuffer.get_latest`) verifying non-blocking event loop and monotonic `frame_id`.

These gaps are addressed alongside the Phase 1 bug fixes before starting Phase 2.
