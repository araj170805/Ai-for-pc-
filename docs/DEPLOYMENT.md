# SkyPilot AI — Windows 11 Deployment Guide

Exact instructions for deploying and validating **SkyPilot AI** on a clean Windows 11 machine while keeping all live AI, microphone, and desktop-control features safely **disabled by default**.

---

## 1. System Requirements

- **OS**: Windows 11 (64-bit)
- **Python**: Python `3.11` or `3.12` (`>=3.11,<3.14` in `pyproject.toml`; tested on Python `3.12.14`)
- **Tools**: `uv` (recommended) or Python `venv` + `pip`, Git for Windows
- **Optional Hardware**:
  - Physical microphone input (Windows Privacy settings enabled for desktop apps)
  - NVIDIA GPU (CUDA optional; CPU `int8` Whisper fallback works out of the box)

---

## 2. Clean Environment Setup

### Option A: `uv` (Recommended)

```powershell
# 1. Create Python 3.12 virtual environment
uv venv --python 3.12 .venv

# 2. Install full runtime (all extras) or runtime + QA tools
uv pip install --python .venv\Scripts\python.exe -e ".[all]"
# Include pytest and ruff for QA verification:
uv pip install --python .venv\Scripts\python.exe -e ".[all,dev]"

# 3. Verify package dependency compatibility
uv pip check --python .venv\Scripts\python.exe
```

### Option B: Standard `python -m venv` + `pip`

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional QA dependencies:
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Note: A minimal runtime installation (`-e ".[all]"` or `-r requirements.txt`) omits `pytest` and `ruff`. Never bundle `.env`, `.venv/`, or local Whisper weights in release archives.

---

## 3. Environment Configuration (`.env`)

Create `.env` locally (ignored by `.gitignore`):

```powershell
Copy-Item .env.example .env
```

Verify safe default settings in `.env`:

- `AI_ENABLED=false`
- `AUDIO_ENABLED=false`
- `EXECUTION_ENABLED=false`
- `REQUIRE_ACTION_CONFIRMATION=true`
- `PRIVACY_GATE_ENABLED=true`
- `PRIVACY_FAIL_CLOSED=true`

Validate configuration safely without touching hardware or APIs:

```powershell
.venv\Scripts\python.exe main.py --check-config
```

Expected: exit code `0`, `gemini_api_key` masked (`***REDACTED***` or `<unset>`), and all opt-in flags `false` / safety gates `true`.

---

## 4. Windows 11 Hardware, Audio, and Display Notes

1. **Microphone Permissions & Selection**:
   - Ensure **Windows Settings → Privacy & security → Microphone → Let desktop apps access your microphone** is `On`.
   - Discover input devices without recording:
     ```powershell
     .venv\Scripts\python.exe main.py --list-audio-devices
     ```
   - Set `AUDIO_DEVICE_ID` in `.env` to a physical microphone name substring (e.g., `Microphone Array 1`) rather than a volatile numeric index or `Stereo Mix`.
   - `48000 Hz` hardware streams are automatically resampled in memory to `16000 Hz` mono for VAD and Whisper.
2. **Whisper Runtime (`CPU` Fallback vs. `CUDA`)**:
   - `WHISPER_DEVICE=auto` probes CUDA and Windows `cublas64_12.dll` / `cublasLt64_12.dll`. If CUDA runtime libraries are absent, SkyPilot automatically falls back to CPU `int8` (`faster-whisper`).
   - Pre-cached Hugging Face models load locally first (`local_files_only=True` attempt before network fallback); set `WHISPER_LOCAL_FILES_ONLY=true` to block all model downloads.
3. **Display Scaling & DPI**:
   - SkyPilot never modifies Windows display resolution or DPI scaling.
   - `WindowsMonitorDiscovery` reads Win32 `GetDpiForMonitor` and `GetProcessDpiAwareness`. Mixed-DPI multi-monitor configurations are intentionally rejected by `CoordinateMapper` to prevent mis-targeted clicks.
4. **Gemini Setup**:
   - Obtain a `GEMINI_API_KEY` from Google AI Studio and set `GEMINI_MODEL` (currently validated with `gemini-3.5-flash-lite`). Leave `AI_ENABLED=false` in `.env` and enable AI only per interactive session.

---

## 5. Offline Verification & Safe Startup Commands

```powershell
# 1. Validate redacted configuration
.venv\Scripts\python.exe main.py --check-config

# 2. Run dry-run foundation check
.venv\Scripts\python.exe main.py

# 3. Run offline test suite & Ruff checks (requires dev extra)
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .

# 4. Run zero-cost mocked Notepad 4-loop walkthrough
.venv\Scripts\python.exe main.py --demo-mock

# 5. Start interactive session (all engines DISABLED unless explicitly flagged & confirmed)
.venv\Scripts\python.exe main.py --interactive
```

---

## 6. Common Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `AudioDeviceError` / `Stereo Mix` selected | Missing mic or privacy permission blocked | Enable Windows microphone permission and set `AUDIO_DEVICE_ID` to a physical mic from `--list-audio-devices`. |
| `Missing dependency` on `mss`/`sounddevice`/`google-genai`/`pyautogui` | Installed foundation only (`-e .`) | Install full runtime (`uv pip install --python .venv\Scripts\python.exe -e ".[all]"`). |
| `404 NOT_FOUND` on Gemini model | Configured `GEMINI_MODEL` deprecated or unavailable on key | Query Google AI Studio model list and update `GEMINI_MODEL` (e.g., `gemini-3.5-flash-lite`). |
| `uncertain_coordinate_mapping` / `mixed_dpi` | Multi-monitor setup has differing DPI scaling | Run targeting primary display with uniform scaling across active monitors. |
| Audit log location | Persistent audit logging enabled by default | Local JSONL events are written to `artifacts/skypilot_audit.jsonl` (gitignored, secrets & typed text omitted). |
