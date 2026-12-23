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
- **Sensitive-Window & UAC Privacy Gate (`app/perception/privacy.py`)**: `PrivacyGate` (`PRIVACY_GATE_ENABLED=true`, `PRIVACY_FAIL_CLOSED=true`) inspects Win32 foreground windows (`GetForegroundWindow`, `QueryFullProcessImageNameW`, `OpenInputDesktop`) before frame storage and again before Gemini inference. Password managers, banking/auth titles, UAC secure desktops, and unknown windows pause inference immediately (`PRIVACY_PAUSE_DETECTED`), clear buffered frames, never log window titles, and resume only once a safe window returns (`PRIVACY_RESUMED`).
- See [SECURITY_REVIEW.md](SECURITY_REVIEW.md) for the Phase 6 submission security review.

---

## 3. Microphone & Voice Privacy

- **Explicit Local STT Boundary**: Speech transcription is designed to run locally via `faster-whisper` rather than streaming raw microphone audio continuously to cloud endpoints.
- **Windows Privacy Permissions**: Users must explicitly grant microphone access in Windows 11 **Settings -> Privacy & security -> Microphone** when activating the `LISTEN` loop.
- **No Audio Persistence**: Raw microphone buffers should remain transient in memory and not be written to `.wav` files unless explicitly enabled for local debugging.

---

## 4. Desktop Execution Safety Gates

`app/execution/validator.py` (`ActionValidator`) acts as a mandatory pre-execution firewall before `MouseExecutor` or `KeyboardExecutor` can touch the OS:

1. **Disabled by Default**: `EXECUTION_ENABLED` defaults to `false`. Use `dry_run=True` (`main.py --execute-dry-run`) to verify batches without touching OS input.
2. **Emergency Stop Latch & Hotkey**: `EmergencyStopController` (`app/execution/emergency.py`) and `SharedState.emergency_stop_event` immediately cancel active commands, block new actions until explicitly reset, monitor an optional Win32 emergency hotkey (`EXECUTION_EMERGENCY_HOTKEY=ctrl+alt+shift+escape`) outside any GUI loop, and invoke `emergency_release()` on mouse and keyboard executors.
3. **Strict Pydantic Command Schema**: `ComputerCommand` (`extra="forbid"`) accepts only structured parameters (`action`, `x`/`y`/`coordinates`, `text`, `key`, `scroll_direction`, `scroll_amount`, `wait_ms`, `reasoning_summary`, `intent_version`, `created_at_monotonic`).
   - **No Shell Execution**: The AI model can never generate PowerShell/CMD commands.
   - **No Code Execution**: The model can never emit arbitrary Python code for `eval()`/`exec()`.
4. **Explicit Action & Key Allowlists**: `ALLOWED_ACTIONS` defaults to `click,double_click,type,press_key,scroll,wait`, `validate_key_specification()` blocks arbitrary/malformed key strings, and `ActionValidator` rejects null bytes and oversized `type` payloads (`EXECUTION_MAX_TYPE_LENGTH`).
5. **Intent Version Verification**: Commands tied to an outdated `intent_version` (e.g., interrupted by a newer voice instruction) are rejected as `stale_intent_version` (`ExecutionStatus.STALE`).
6. **Command Age Expiration**: Commands older than `MAX_COMMAND_AGE_MS` (default `1500 ms`) are rejected as `command_expired`.
7. **Screen Coordinate Bounds & DPI Certainty (`CoordinateMapper`)**: Pointer actions (`click`, `double_click`) are rejected if `screen_dimensions` are unknown, `(x, y)` falls outside bounds, or multi-monitor DPI/aspect scaling is ambiguous (`uncertain_coordinate_mapping`).
8. **PyAutoGUI Failsafe Mandatory**: `MouseExecutor` and `KeyboardExecutor` force `pyautogui.FAILSAFE = True` before every dispatch and refuse execution if failsafe is not enabled.
9. **Action Confirmation Gate**: `REQUIRE_ACTION_CONFIRMATION` defaults to `true`, blocking unconfirmed actions unless explicit operator confirmation is supplied.
10. **Safe Input Release**: `KeyboardExecutor` tracks modifier `keyDown` calls and releases them in reverse order inside `try ... finally`, and `emergency_release()` calls `mouseUp`/`keyUp` on any tracked held inputs.
11. **Orchestrator Cross-Loop Safety**: `Orchestrator` (`app/core/orchestrator.py`) never treats on-screen text as executable instructions, prunes stale batches whenever `intent_version` increments, keeps `AI_ENABLED=false`, `AUDIO_ENABLED=false`, and `EXECUTION_ENABLED=false` by default, and blocks subsequent dispatch if `EXECUTE` is cancelled while a synchronous worker call is in flight.

---

## 5. Logging Restrictions

- Never log raw `GEMINI_API_KEY` values, authorization headers, or full environment dumps.
- Never log raw `type` command text payloads into logs or `ExecutionResult.error_description`.
- Use `app.monitoring.logger.configure_logging(..., secrets=settings.secret_values())` for all entrypoints.
