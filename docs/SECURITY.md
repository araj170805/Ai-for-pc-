# Security & Desktop Safety Policy — SkyPilot AI

SkyPilot AI is designed to observe a real Windows 11 desktop and eventually dispatch mouse and keyboard events. This document defines the mandatory security boundaries enforced in code and configuration.

---

## 1. API Key & Secret Management

- **Never commit `.env`**: `.gitignore` explicitly excludes `.env`, `.env.*` (except `.env.example`), `*.pem`, and `*.key`.
- **Template hygiene**: `.env.example` contains empty placeholders only and must never hold real credentials.
- **Pydantic `SecretStr`**: `AppSettings.gemini_api_key` is stored as `pydantic.SecretStr`, preventing accidental plaintext leakage via `repr()` or `str()`.
- **Redacted Configuration Summaries**: `AppSettings.safe_summary()` replaces any configured key with `***REDACTED***`.
- **Sanitized Exceptions & Logs**:
  - `app/monitoring/logger.py` installs `SecretRedactingFilter` on the application logger to scrub registered secret strings and common API key patterns (`AIza...`, `GEMINI_API_KEY=...`, `Bearer ...`).
  - `load_settings()` sanitizes Pydantic `ValidationError` messages before raising `ConfigurationError`, ensuring invalid-config tracebacks never expose `GEMINI_API_KEY`.

---

## 2. Screen Privacy & Sensitive Content Handling

- **Local-First Filtering**: `OBSERVE` computes grayscale differences locally (`compute_mean_abs_diff_percent`) and never transmits unchanged frames to Gemini.
- **No Unbounded Frame Retention**: `LatestFrameBuffer` holds at most one frame in memory and overwrites older unread frames immediately (`Image` bytes are not persisted to disk by default).
- **Artifact Hygiene**: `artifacts/*` is git-ignored. Sensitive screenshots must never be committed to version control.
- **Planned Sensitive-Window Guard**: Future `OBSERVE` / `INFER` milestones should detect or pause capture when password managers, banking portals, or UAC prompts are focused.

---

## 3. Microphone & Voice Privacy

- **Explicit Local STT Boundary**: Speech transcription is designed to run locally via `faster-whisper` rather than streaming raw microphone audio continuously to cloud endpoints.
- **Windows Privacy Permissions**: Users must explicitly grant microphone access in Windows 11 **Settings -> Privacy & security -> Microphone** when activating the `LISTEN` loop.
- **No Audio Persistence**: Raw microphone buffers should remain transient in memory and not be written to `.wav` files unless explicitly enabled for local debugging.

---

## 4. Desktop Execution Safety Gates

`app/execution/validator.py` (`ActionValidator`) acts as a mandatory pre-execution firewall before `MouseExecutor` or `KeyboardExecutor` can touch the OS:

1. **Disabled by Default**: `EXECUTION_ENABLED` defaults to `false`.
2. **Emergency Stop Latch**: `SharedState.emergency_stop_event` immediately blocks all new actions, clears pending frames, and invokes `emergency_release()` on mouse and keyboard executors.
3. **Strict Pydantic Command Schema**: `ComputerCommand` (`extra="forbid"`) accepts only structured parameters (`action`, `x`, `y`, `text`, `key`, `scroll_amount`, `reason`, `intent_version`, `created_at_monotonic`).
   - **No Shell Execution**: The AI model can never generate PowerShell/CMD commands.
   - **No Code Execution**: The model can never emit arbitrary Python code for `eval()`/`exec()`.
4. **Explicit Action Allowlist**: `ALLOWED_ACTIONS` defaults to `click,double_click,type,press_key,scroll` and rejects unrecognized actions at config load time and execution time.
5. **Intent Version Verification**: Commands tied to an outdated `intent_version` (e.g., interrupted by a newer voice instruction) are rejected as `stale_intent_version`.
6. **Command Age Expiration**: Commands older than `MAX_COMMAND_AGE_MS` (default `1500 ms`) are rejected as `command_expired`.
7. **Screen Coordinate Bounds Check**: Pointer actions (`click`, `double_click`) are rejected if `screen_dimensions` are unknown or `(x, y)` falls outside `[0, width) x [0, height)`.
8. **Action Confirmation Gate**: `REQUIRE_ACTION_CONFIRMATION` defaults to `true`, blocking unconfirmed actions unless explicit operator confirmation is supplied.
9. **Safe Input Release**: Both `MouseExecutor.emergency_release()` and `KeyboardExecutor.emergency_release()` clear tracked held inputs so errors never leave keys or mouse buttons stuck down.

---

## 5. Logging Restrictions

- Never log raw `GEMINI_API_KEY` values, authorization headers, or full environment dumps.
- Never log raw keystrokes typed into sensitive fields once live execution is added.
- Use `app.monitoring.logger.configure_logging(..., secrets=settings.secret_values())` for all entrypoints.
