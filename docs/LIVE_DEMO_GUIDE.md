# SkyPilot AI — Live Demo & Manual Verification Guide (Phase 6)

This guide defines controlled manual test procedures for evaluating **SkyPilot AI** on a Windows 11 laptop. All automated CI tests remain mocked/offline; the procedures below require **explicit human operator opt-in and live confirmation**.

> [!IMPORTANT]
> Never leave `AI_ENABLED=true` or `EXECUTION_ENABLED=true` unattended in `.env`. Keep `.env` defaults disabled (`AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`, `REQUIRE_ACTION_CONFIRMATION=true`) and enable capabilities only per interactive session via explicit CLI flags and confirmation prompts.

---

## Offline Fallback Demonstration (`--demo-mock`, Zero API / Hardware Risk)

If microphone access, physical hardware, or Gemini API quota is unavailable during evaluation, run the deterministic 9-step Notepad walkthrough offline using mocked Screen, Gemini SDK, and PyAutoGUI layers while preserving real interactive confirmation prompts (auto-scripted if run non-interactively):

```powershell
.venv\Scripts\python.exe main.py --demo-mock
```

This verifies safe startup (`AI_ENABLED=false` / `EXECUTION_ENABLED=false` default baseline), explicit capability opt-in prompts, PrivacyGate evaluation, `CommandBatch` proposal display, per-action confirmation, mocked Notepad typing, post-execution `ScreenObserver` change verification (`outcome_verified=True`), and clean shutdown without consuming API quota or touching OS inputs.

---

## Reproducible Harmless Notepad Workflow (Live Overview)

The standard internship demonstration uses a benign pre-opened **Windows Notepad** window:

1. Start `.venv\Scripts\python.exe main.py --interactive` with zero capability flags first to show every engine starts `DISABLED`.
2. Restart with explicit flags (`--interactive --enable-screen --enable-ai --enable-execution`, optionally adding `--enable-audio` for live voice or `--instruction "Open the existing Notepad window and type Hello from SkyPilot."`).
3. Confirm each capability individually at the CLI prompt (`[y/N]`, and `ENABLE EXECUTION` for live desktop input).
4. Speak or submit the harmless instruction (`"Open the existing Notepad window and type Hello from SkyPilot."`).
5. Ensure the **PrivacyGate** confirms the active window is `notepad.exe` (not a password manager, login portal, banking tab, or UAC prompt).
6. Review the proposed `CommandBatch` printed cleanly by SkyPilot (`[PROPOSED ACTION] action=type, text_len=..., reasoning_summary=...`).
7. Approve only safe actions (`y`).
8. Observe `[VERIFY] Post-execution screen change observed` after `ScreenObserver` captures the updated Notepad text.
9. Stop cleanly via `Ctrl+C` (or the configured emergency hotkey `ctrl+alt+shift+escape`).

---

## Manual Test A — Screen Observation Only (`OBSERVE`)

- **Preconditions**:
  - `.venv` installed (`uv pip install --python .venv\Scripts\python.exe -e ".[all,dev]"`).
  - Windows desktop unlocked on display `1`.
  - `.env` keeps `AI_ENABLED=false`, `AUDIO_ENABLED=false`, `EXECUTION_ENABLED=false`.
- **Exact Command**:
  ```powershell
  .venv\Scripts\python.exe main.py --observe-demo --duration 5 --monitor 1
  ```
  Or via unified interactive runner (all other loops disabled):
  ```powershell
  .venv\Scripts\python.exe main.py --interactive --enable-screen --duration 5
  ```
- **Expected Result**:
  - Prompts `Confirm enabling Screen Observation (OBSERVE)? [y/N]:` in `--interactive` mode.
  - Captures real monitor dimensions and FPS (e.g., `1920x1080 mon=1`), filters static frames (`UNCHANGED`), reports change events when windows move, and shuts down cleanly after 5 seconds with zero Gemini calls or disk screenshot writes.
- **Safety Precautions**:
  - Privacy Gate remains active in `--interactive` mode; do not display sensitive credentials even in screen demos if screen output is shared.
- **Cleanup Procedure**:
  - Wait for `--duration 5` exit or press `Ctrl+C`; confirm exit code `0`.

---

## Manual Test B — Microphone & Local Voice Transcription (`LISTEN`)

- **Preconditions**:
  - Windows 11 **Settings -> Privacy & security -> Microphone** enabled for desktop apps.
  - Verify device discovery first without recording:
    ```powershell
    .venv\Scripts\python.exe main.py --list-audio-devices
    ```
  - Note: First-ever live speech transcription downloads `faster-whisper` (`base`, ~145 MB) locally from Hugging Face unless already cached (`WHISPER_LOCAL_FILES_ONLY=true`).
- **Exact Command**:
  ```powershell
  .venv\Scripts\python.exe main.py --listen-demo --duration 15
  ```
- **Expected Result**:
  - CLI explicitly asks permission before opening `sounddevice.InputStream`.
  - Silero ONNX / WebRTC VAD detects speech segments, transcribes spoken instructions locally on CPU `int8` (or CUDA `float16` if available), displays transcript text and latency (`stt=...ms`), increments `intent_v`, and ignores silence/isolated noise. Zero audio leaves the machine.
- **Safety Precautions**:
  - Verify `AI_ENABLED=false` and `EXECUTION_ENABLED=false` so recognized speech is never sent to Gemini or executed.
  - Speak in a quiet environment to confirm background noise does not trigger hallucinated transcripts.
- **Cleanup Procedure**:
  - Wait 15 seconds or press `Ctrl+C`; verify summary prints `mic_status=disabled` and no `.wav` files exist in `artifacts/`.

---

## Manual Test C — Budget-Guarded Gemini Inference Only (`INFER` Dry-Run)

- **Preconditions**:
  - Valid `GEMINI_API_KEY` and verified `GEMINI_MODEL` set in local `.env` (never committed).
  - Recommended safety caps set in `.env`: `AI_MAX_CALLS_PER_MINUTE=6`, `AI_MAX_CALLS_PER_SESSION=10`, `AI_MIN_REQUEST_INTERVAL_SECONDS=2`.
  - Open **Notepad** (`notepad.exe`) and make it the active foreground window (NOT a password manager, login page, or terminal with secrets).
- **Exact Command**:
  ```powershell
  .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-ai --dry-run --instruction "Type Hello from SkyPilot into the open Notepad window."
  ```
- **Expected Result**:
  - Displays redacted config (`gemini_api_key: "***REDACTED***"`) and engine status `OBSERVE=ENABLED | LISTEN=DISABLED | INFER=ENABLED | EXECUTE=DRY-RUN | PRIVACY_GATE=ENABLED`.
  - Prompts for confirmation before enabling screen capture and before enabling Gemini API inference.
  - Resizes/JPEG-compresses frame, reserves 1 call against `SessionBudgetLimiter`, obtains structured `CommandBatch`, prompts per action (`Approve executing this action? [y/N]:`), and runs in `DRY-RUN` mode (`[EXECUTE] executed=0, dry_run=1`) with **zero real OS mouse/keyboard events**.
- **Safety Precautions**:
  - Always pass `--dry-run` before running any live execution test so proposed coordinates/actions can be reviewed first.
  - Switch briefly to a sensitive title (e.g., an incognito browser or password manager) only if testing PrivacyGate, or verify `PrivacyGate` logs `[PRIVACY] Paused frame inference` and makes 0 Gemini calls while active.
- **Cleanup Procedure**:
  - Answer `n` or wait for completion; verify total session calls in budget summary and press `Ctrl+C` if still running.

---

## Manual Test D — Full End-to-End Confirmed Notepad Workflow (`OBSERVE + INFER + EXECUTE`)

- **Preconditions**:
  - Test C (`--dry-run`) succeeded cleanly and monitor DPI scaling is uniform (check `--monitor 1`; mixed-DPI multi-monitor setups are intentionally rejected by `CoordinateMapper`).
  - Open an empty **Notepad** window (`notepad.exe`) and focus its text area. Close password managers, terminals containing secrets, and sensitive browser tabs.
  - Optionally pass `--enable-audio` to speak instead of `--instruction`.
- **Exact Command (Typed Instruction)**:
  ```powershell
  .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-ai --enable-execution --instruction "Open the existing Notepad window and type Hello from SkyPilot."
  ```
  Or voice-driven:
  ```powershell
  .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-audio --enable-ai --enable-execution --duration 30
  ```
- **Expected Result**:
  1. Confirms Screen (`y`), Microphone if requested (`y`), Gemini (`y`), and Live Execution (`ENABLE EXECUTION`).
  2. Displays `[PROPOSED ACTION] action=type, text_len=..., reasoning_summary=...`.
  3. Prompts `Approve executing this action? [y/N]:` -> user types `y`.
  4. `ExecutionController` validates bounds/DPI/intent/Failsafe, types `"Hello from SkyPilot"` into Notepad cleanly on the dedicated worker thread.
  5. `[VERIFY] Post-execution screen change observed (frame_id=...)` confirms the desktop screen visually updated after typing.
  6. Exits cleanly with `outcome_verified=True`.
- **Safety Precautions**:
  - Do not run unattended (`REQUIRE_ACTION_CONFIRMATION=true` is enforced).
  - Keep mouse away from screen corners unless intentionally triggering PyAutoGUI FAILSAFE (`0, 0`).
  - Do not move or unplug external monitors mid-batch (`monitor_topology_changed` will safely reject stale coordinates).
- **Cleanup Procedure**:
  - Close Notepad without saving (or clear the test line), verify `.env` still has `AI_ENABLED=false` and `EXECUTION_ENABLED=false`.

---

## Manual Test E — Emergency-Stop Interruption

- **Preconditions**:
  - Same setup as Test D (active session with `--enable-execution`), or run interactive mode with multiple proposed steps (`wait` + `type`).
- **Exact Command**:
  ```powershell
  .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-ai --enable-execution --duration 30
  ```
- **Expected Result**:
  - While running or before confirming/completing an action, press the configured emergency hotkey (`ctrl+alt+shift+escape`), press `Ctrl+C`, or swipe mouse pointer to corner `(0, 0)` (PyAutoGUI FAILSAFE).
  - `[EMERGENCY STOP] Triggered` appears, pending `CommandBatch` actions are rejected, tracked mouse buttons/modifiers are released cleanly, `Orchestrator` exits with zero leaked tasks, and further actions cannot execute until restarting in a clean session.
- **Safety Precautions**:
  - Always test the emergency hotkey or `Ctrl+C` path in a safe Notepad window before attempting any longer workflow.
- **Cleanup Procedure**:
  - Verify cursor/keyboard modifiers are responsive (`Shift`/`Ctrl`/`Alt` not stuck) and inspect session exit log.
