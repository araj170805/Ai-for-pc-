# Development Setup Guide — SkyPilot AI

This guide documents exact steps to set up, verify, lint, test, and run the **SkyPilot AI** foundation on **Windows 11**.

---

## 1. Windows 11 Prerequisites

- **OS**: Windows 11 (64-bit)
- **Git**: Git for Windows (`git --version`)
- **Python**: Python 3.11 or 3.12 recommended (`>=3.11,<3.14` supported)
- **Package Manager**: `uv` (recommended) or standard `pip` + `venv`
- **Editor**: Visual Studio Code with Python and Ruff extensions
- **Optional Hardware**:
  - Microphone (for future `LISTEN` loop)
  - NVIDIA GPU + CUDA driver (optional acceleration for future `faster-whisper`; CPU fallback is always supported)

---

## 2. Python Installation Verification

Check installed Python versions and `uv`:

```powershell
py --list
python --version
uv --version
git --version
```

> **Note**: If your system globally has Python 3.13 (e.g., `Python 3.13.9`) instead of 3.11/3.12, `uv` can provision a project-local Python 3.12 virtual environment without altering system-wide settings or PATH.

---

## 3. Virtual Environment Setup

From the project root (`skypilot-ai`):

### Option A: Using `uv` (Recommended — pins Python 3.12 locally)

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
```

### Option B: Using standard Python `venv`

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Verify the active interpreter inside `.venv`:

```powershell
python --version
```

---

## 4. Dependency Installation

### A. Foundation & QA Dependencies (Initial Setup)

Installs core configuration, validation, image preparation, testing, and linting packages without downloading large ML models or CUDA libraries:

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Or with `pip` inside the activated `.venv`:

```powershell
python -m pip install -e ".[dev]"
```

### B. Full Runtime Dependencies (When Implementing Live Loops)

When moving beyond the foundation milestone to live capture, Whisper STT, Gemini inference, and PyAutoGUI automation:

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Or install selective extras via `pyproject.toml`:

```powershell
python -m pip install -e ".[vision,voice,ai,automation,dev]"
```

---

## 5. Environment File Creation

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Keep `AI_ENABLED=false` and `EXECUTION_ENABLED=false` while developing or testing locally.

To select a Gemini model when you are ready to enable `AI_ENABLED=true`:
1. Open [Google AI Studio](https://aistudio.google.com/) and check the models currently enabled for your account and tier.
2. Or query the live Gemini API models list with your key in PowerShell:
   ```powershell
   Invoke-RestMethod "https://generativelanguage.googleapis.com/v1beta/models?key=$env:GEMINI_API_KEY" | Select-Object -ExpandProperty models | Select-Object name
   ```
3. Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env` (never in `.env.example` or source code).

---

## 6. VS Code Setup

1. Open the workspace folder in VS Code.
2. Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.\.venv\Scripts\python.exe`.
3. Install recommended extensions:
   - **Python** (`ms-python.python`)
   - **Ruff** (`charliermarsh.ruff`)
4. Enable format-on-save with Ruff so code matches `pyproject.toml` (`line-length = 100`).

---

## 7. Running Tests, Linting, and the Application

### Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

### Run Linting and Formatting Checks

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

### Run Configuration Check & Safe Foundation Entrypoint

```powershell
# Print redacted configuration summary and exit
.venv\Scripts\python.exe main.py --check-config

# Run foundation dry-run initialization (AI and execution disabled by default)
.venv\Scripts\python.exe main.py
```

---

## 8. Common Windows Installation Issues

1. **PowerShell Execution Policy Blocks `Activate.ps1`**:
   Run `.venv\Scripts\python.exe` directly, or allow local scripts for your user session:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
2. **Multiple Python Versions (`py` vs `python`)**:
   Use `.venv\Scripts\python.exe` explicitly to guarantee commands hit the project environment.
3. **`faster-whisper` / CUDA Libraries**:
   Do not install CUDA toolkits unless GPU transcription is actively needed. Keep `WHISPER_DEVICE=cpu` or `auto` during initial development; the runtime falls back cleanly to CPU (`int8`).
4. **Windows Display Scaling & Coordinates**:
   When implementing `MSS` and `PyAutoGUI` in later milestones, verify DPI awareness so screen capture dimensions match mouse coordinate space.
