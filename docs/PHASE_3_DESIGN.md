# Phase 3 Design — Budget-Guarded Multimodal Gemini Intelligence Engine (`INFER`)

## 1. Objective & Scope

Phase 3 implements the **budget-guarded multimodal reasoning engine (`INFER`)** for **SkyPilot AI** using the official `google-genai` SDK (`3.12.0`). It accepts a captured `ScreenFrame` from Phase 1 (`ScreenObserver`), a validated `ActiveIntent` from Phase 2 (`IntentManager` / `SharedState`), and optional execution context, then returns a strictly validated `CommandBatch` for the future `EXECUTE` loop.

**Strict Phase 3 Boundaries**:
- **No Desktop Execution**: `GeminiClient` never executes mouse or keyboard actions (`EXECUTION_ENABLED=false`).
- **No Raw Audio Upload**: Only text transcripts from Phase 2 and compressed desktop frames are sent to Gemini.
- **No Automatic Live API Calls**: `AI_ENABLED` defaults to `false`; no Gemini requests happen at startup, during `pytest`, or in benchmarks unless explicitly opted in.

---

## 2. Verified `google-genai` SDK Surface (`3.12.0`)

Inspected directly against the installed `.venv` package (`google-genai==3.12.0`):
- **Client**: `google.genai.Client(api_key=..., http_options=types.HttpOptions(timeout=timeout_ms))`
  - Note: `HttpOptions.timeout` is specified in **milliseconds** (`int`), not seconds.
- **Async Inference**: `await client.aio.models.generate_content(model=..., contents=..., config=...)`
- **Multimodal Image Part**: `types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")`
- **Structured Output**: `types.GenerateContentConfig(system_instruction=..., temperature=0.1, response_mime_type="application/json", response_schema=GeminiStructuredOutput)`
- **Usage Metadata**: `response.usage_metadata` exposes `prompt_token_count`, `candidates_token_count`, `total_token_count`, `cached_content_token_count`, and `thoughts_token_count`.
- **Typed SDK Errors**: `google.genai.errors.APIError` exposes HTTP `code` and `status`.

---

## 3. Multimodal Request Flow & Lifecycle

```mermaid
flowchart TD
    Input["ScreenFrame + ActiveIntent + Context"] --> Preflight["Preflight Checks (AI_ENABLED, key/model, non-empty intent, valid non-expired frame)"]
    Preflight -->|"Failed"| Blocked["Raise GeminiInferenceBlockedError / Typed Error"]
    Preflight -->|"Passed"| ImgPrep["prepare_screen_frame_for_api() (Validate, Skip Re-encode if JPEG <= max_dim, else Lanczos Resize + JPEG)"]

    ImgPrep --> Budget["Atomic SessionBudgetLimiter.try_acquire() (session cap, RPM window, cooldown, frame+intent dedup)"]
    Budget -->|"Blocked"| BudgetErr["Raise GeminiInferenceBlockedError (0 API cost)"]
    Budget -->|"Reserved"| LazyInit["Lazy genai.Client Init (only when AI_ENABLED=true)"]

    LazyInit --> Call["await client.aio.models.generate_content() (with timeout_ms & asyncio.wait_for)"]
    Call -->|"TRANSIENT / TIMEOUT"| Retry{"Attempts <= AI_MAX_RETRIES?"}
    Retry -->|"Yes + budget permits"| Backoff["Exponential Backoff + Jitter"] --> Call
    Retry -->|"No"| Fail["Raise GeminiApiError (no blind fallback to other models)"]
    Call -->|"AUTH / QUOTA / INVALID"| FailImmediate["Fail Immediately (0 retries)"]

    Call -->|"Raw JSON / parsed"| Validate["Pydantic Validate GeminiStructuredOutput -> Stamp CommandBatch"]
    Validate --> VersionCheck{"IntentManager.is_current(intent.version)?"}
    VersionCheck -->|"Mismatch (interrupted)"| Stale["Mark BatchStatus.STALE, empty commands, reject stale output"]
    VersionCheck -->|"Current"| Metrics["Record real usage_metadata tokens & latency -> Return GeminiResponse"]
```

---

## 4. Structured Command Schema (`app/intelligence/commands.py`)

To prevent the model from forging timestamps, intent versions, or arbitrary code:
1. **Model-Facing Schema (`GeminiStructuredOutput` / `GeminiStructuredCommand`)**: Defines only `status`, `explanation`, and bounded `commands` (`action`, `coordinates`, `text`, `key`, `scroll_direction`, `scroll_amount`, `wait_ms`, `confidence`, `reasoning_summary`) with `extra="forbid"`.
2. **Authoritative Application Schema (`CommandBatch` / `ComputerCommand`, alias `Command`)**: After Pydantic validation of the model JSON, `GeminiClient` stamps `request_id`, `intent_version` (from the request's `ActiveIntent`), and `created_at_monotonic` locally.
3. **Supported Action Allowlist**:
   - `click` / `double_click`: require valid non-negative `coordinates` (`x`, `y`).
   - `type`: requires non-empty `text` (bounded `max_length=500`).
   - `press_key`: requires a validated key specification (`a-z`, `0-9`, `f1-f12`, navigation/modifier keys, or `ctrl+c` style combos against an explicit safe key allowlist — never shell scripts).
   - `scroll`: requires `scroll_direction` (`up`, `down`, `left`, `right`) and bounded non-zero `scroll_amount` (`1..5000`).
   - `wait`: requires bounded `wait_ms` (`50..10000`).

---

## 5. Image Preprocessing & Redundant-Upload Avoidance

- `prepare_image_for_api(image_bytes, max_dimension=..., jpeg_quality=...)` validates non-empty bytes, rejects corrupt images with `MalformedScreenshotError` (subclass of `ValueError` for backward compatibility), avoids re-encoding if an image is already a JPEG within `max_dimension`, and otherwise scales the longest edge via Lanczos resampling and encodes optimized JPEG without mutating the source `ScreenFrame`.
- `prepare_screen_frame_for_api(frame, ...)` checks `frame.width > 0`, `frame.height > 0`, `frame.image_bytes`, and `frame.is_expired(FRAME_MAX_AGE_MS)` before touching `SessionBudgetLimiter`.
- `SessionBudgetLimiter` deduplicates `(frame_hash, intent_version)` AND `GeminiClient` tracks `(compressed_image_sha256, normalized_instruction, intent_version)` so identical frames with unchanged instructions are never uploaded twice.

---

## 6. Budget Protection & Retry Policy

- **Atomic Pre-Call Reservation**: `SessionBudgetLimiter.try_acquire()` runs under `threading.Lock` *before* any `google-genai` client construction or network call, preventing concurrent `asyncio.gather()` tasks from exceeding `AI_MAX_CALLS_PER_SESSION` or `AI_MAX_CALLS_PER_MINUTE`.
- **Bounded Retries**: `AI_MAX_RETRIES=2` (default) applies strictly to `TRANSIENT` (`500`/`502`/`503`/`504`) and `TIMEOUT` errors using exponential backoff with jitter (`AI_RETRY_BASE_DELAY_SECONDS * 2**attempt + jitter`), and re-checks session budget before each retry attempt.
- **No Retry on Auth/Quota/Schema**: `AUTH` (`401`/`403`), `QUOTA_EXCEEDED` (`429`/`RESOURCE_EXHAUSTED`), and `INVALID_REQUEST` (`400`) fail immediately without burning quota or retrying endlessly.
- **Real Token Accounting Only**: `MetricsCollector.record_provider_token_usage()` records only provider-returned `usage_metadata` counts and leaves them `None`/`0` when unavailable.

---

## 7. Intent Versioning & Stale-Result Rejection

- Every `infer_actions(...)` request captures `intent.version` at submission.
- If `IntentManager` / `SharedState` receives a newer voice instruction while the Gemini HTTP call is in flight (`not await intent_manager.is_current(intent.version)`), `GeminiClient` refuses to return executable commands: it stamps `CommandBatch(status=BatchStatus.STALE, commands=[], ...)` (or raises `StaleIntentError` when requested via `raise_on_stale=True`) and increments `ai_responses_stale`, ensuring outdated results never overwrite newer state or reach execution.
