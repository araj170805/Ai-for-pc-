# Phase 6 Design — Privacy Gate, Windows DPI Geometry, Interactive CLI & Demo Readiness

## 1. Objective & Scope

Phase 6 hardens and validates SkyPilot AI for controlled, demonstrable real-world operation on **Windows 11** without rewriting the four core engines (`OBSERVE`, `LISTEN`, `INFER`, `EXECUTE`) or enabling unsafe unattended execution.

---

## 2. Priority 1 — Sensitive-Window Privacy Gate (`app/perception/privacy.py`)

```mermaid
flowchart TD
    Observe["OBSERVE (ScreenObserver)"] -->|"Raw ScreenFrame"| Gate["PrivacyGate.evaluate() (Independent of Gemini)"]
    Win32["Win32 Foreground Probe (GetForegroundWindow, QueryFullProcessImageNameW, OpenInputDesktop)"] --> Gate

    Gate -->|"Secure Desktop / UAC / Unknown Identity (fail-closed)"| Block["BLOCKED (PAUSE INFER & discard frame)"]
    Gate -->|"Matches blocked app, process, or title pattern"| Block
    Gate -->|"Confirmed safe foreground window"| Allow["ALLOWED -> Update SharedState & Wake INFER"]
```

### Design Guarantees
1. **Win32 Foreground Inspection**: Uses `ctypes.windll.user32.GetForegroundWindow`, `GetWindowTextW`, `GetWindowThreadProcessId`, `kernel32.OpenProcess` + `QueryFullProcessImageNameW`, and `user32.OpenInputDesktop` (for UAC/lock-screen secure desktop detection) with zero extra dependencies.
2. **Fail-Closed Policy (`PRIVACY_FAIL_CLOSED=true`)**:
   - If `OpenInputDesktop` returns `0`/fails (e.g., UAC secure desktop or lock screen) -> **block**.
   - If foreground window handle, process name, or window identity is unavailable/empty -> **block** (`unknown_foreground_window`) when `PRIVACY_FAIL_CLOSED=true`.
   - Never assume an unreadable window is safe.
3. **Configurable Rules**:
   - Built-in defaults for password managers (`1password`, `bitwarden`, `keepass`, `dashlane`, `lastpass`), banking/payment/auth keywords (`password`, `passcode`, `otp`, `2fa`, `sign in`, `log in`, `bank`, `credential`, `uac`, `consent.exe`, `credentialuibroker.exe`, `lockapp.exe`), and private browsing/admin tools (`incognito`, `inprivate`, `regedit`).
   - User-extendable via `PRIVACY_BLOCKED_PROCESSES`, `PRIVACY_BLOCKED_APPS`, and `PRIVACY_BLOCKED_TITLE_PATTERNS`.
4. **Zero Sensitive Leakage**:
   - Never logs sensitive window titles or raw blocked process names when redacting (`[REDACTED_WINDOW]`), never saves screenshots of sensitive windows, and runs independently of `AI_ENABLED`.
   - Resumes inference automatically only after a subsequent frame is confirmed under a safe foreground window (`PRIVACY_PAUSE_DETECTED` -> `PRIVACY_RESUMED` events).

---

## 3. Priority 2 — Windows DPI & Multi-Monitor Geometry (`app/execution/coordinates.py`)

- **Real Windows 11 Discovery (`WindowsMonitorDiscovery`)**:
  - Uses `user32.EnumDisplayMonitors`, `user32.GetMonitorInfoW`, and `shcore.GetDpiForMonitor` (non-mutating read-only queries; never changes Windows display settings).
  - Records physical/reported rect (`left`, `top`, `width`, `height`), `dpi_x`, `dpi_y`, `dpi_scale = dpi_x / 96.0`, `is_primary`, `device_name`, and `logical_width`/`logical_height`.
- **Mixed-DPI & Topology Protection**:
  - `MonitorTopologySnapshot` computes `is_mixed_dpi` (when monitors report differing DPI scales) and `topology_signature` (device/bounds/DPI hash).
  - `CoordinateMapper` rejects coordinates if:
    - `screen_dimensions` is unknown or non-positive.
    - `dpi_x != dpi_y` (anisotropic DPI).
    - `is_mixed_dpi` is True and `allow_mixed_dpi=False` (or process DPI awareness is unverified/unaware).
    - Topology changed (`previous_topology.topology_signature != current_topology.topology_signature`) before commands were re-planned.
    - Aspect scaling deviates beyond `scale_tolerance`.

---

## 4. Priority 3 & 4 — Unified `--interactive` CLI & Outcome Verification (`main.py`)

```powershell
.venv\Scripts\python.exe main.py --interactive
.venv\Scripts\python.exe main.py --interactive --enable-audio --enable-ai
.venv\Scripts\python.exe main.py --interactive --enable-screen --enable-audio --enable-ai --enable-execution
```

### Interactive Control Flow
1. Prints redacted configuration summary (`safe_summary()`), active/disabled engines, and emergency-stop hotkey (`EXECUTION_EMERGENCY_HOTKEY`).
2. Requires explicit operator confirmation before opening the microphone (`--enable-audio`), sending data to Gemini (`--enable-ai`), and enabling desktop control (`--enable-execution`). Enabling AI never enables execution automatically.
3. Preserves `REQUIRE_ACTION_CONFIRMATION=true` and prompts the operator before executing every proposed `CommandBatch` (displaying target action, coordinates, key/length metadata, and reasoning summary without dumping raw secrets).
4. After execution, captures/checks a subsequent screen frame (`verify_outcome_changed`) via `ScreenObserver` / `SharedState` to report whether the desktop actually changed rather than assuming PyAutoGUI success means task success.
5. Handles `Ctrl+C` and `EmergencyStopController` cleanly, shutting down all `Orchestrator` tasks and verifying zero leaked handles.
