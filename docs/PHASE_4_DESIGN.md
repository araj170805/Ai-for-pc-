# Phase 4 Design — Safe Windows Desktop Execution Engine (`EXECUTE`)

## 1. Objective & Safety Philosophy

Phase 4 implements the **independent, zero-trust Windows 11 desktop execution engine (`EXECUTE`)** for **SkyPilot AI**. It receives validated `CommandBatch` / `ComputerCommand` objects (typically produced by Phase 3 `GeminiClient`) and dispatches permitted mouse, keyboard, and wait actions through `PyAutoGUI`—only when `EXECUTION_ENABLED=true`, confirmation rules are satisfied, and no emergency stop is active.

**Non-Negotiable Safety Principles**:
1. **Disabled by Default**: `EXECUTION_ENABLED=false` and `REQUIRE_ACTION_CONFIRMATION=true`.
2. **Independent Firewall**: Even if Gemini returns malicious, stale, or out-of-bounds commands, `ActionValidator` + `CoordinateMapper` + `validate_key_specification()` enforce independent checks before any OS call.
3. **Never Disable Failsafe**: `pyautogui.FAILSAFE = True` is enforced on every live dispatch; moving the pointer to a screen corner aborts PyAutoGUI immediately.
4. **No Arbitrary Code or Shell Execution**: Only closed `ActionType` variants (`click`, `double_click`, `type`, `press_key`, `scroll`, `wait`) are supported.

---

## 2. Execution Architecture

```mermaid
flowchart TD
    Batch["CommandBatch (from INFER / caller)"] --> Controller["ExecutionController (Sequential Async Queue + Lock)"]
    Controller --> StaleCheck{"intent_version == current?"}
    StaleCheck -->|"No"| StaleRes["ExecutionResult(status=stale)"]
    StaleCheck -->|"Yes"| Validator["ActionValidator (Allowlist, Age, Version, Permission, Confirmation)"]

    Validator -->|"Rejected"| RejRes["ExecutionResult(status=rejected)"]
    Validator -->|"Dry-Run Mode"| DryRes["ExecutionResult(status=dry_run)"]
    Validator -->|"Approved"| CoordMap["CoordinateMapper (DPI & Monitor Bounds Check)"]

    CoordMap -->|"Uncertain / Out-of-Bounds"| RejRes
    CoordMap -->|"Mapped Physical Coords"| Worker["Single-Thread Automation Worker (ThreadPoolExecutor max_workers=1)"]

    Worker -->|"CLICK / DOUBLE_CLICK / SCROLL"| Mouse["MouseExecutor (PyAutoGUI FAILSAFE=True)"]
    Worker -->|"TYPE / PRESS_KEY"| Keyboard["KeyboardExecutor (Allowlist + Safe Modifier Release)"]
    Controller -->|"WAIT"| Wait["Non-blocking asyncio.sleep (cancellable)"]

    Emergency["EmergencyStopController (Win32 Hotkey / Programmatic)"] -->|"Latch + Cancel + Release"| Controller
    Emergency -->|"Release buttons & modifiers"| Worker
```

---

## 3. Component Separation

| Module | Responsibility |
| :--- | :--- |
| `app/execution/results.py` | Defines `ExecutionStatus` (`executed`, `rejected`, `dry_run`, `failed`, `cancelled`, `stale`), `ExecutionResult`, and `BatchExecutionReport`. |
| `app/execution/coordinates.py` | Defines `MonitorGeometry`, `MappedCoordinates`, `CoordinateMappingError`, and `CoordinateMapper` for Windows monitor bounds and DPI-aware coordinate validation/mapping. |
| `app/execution/validator.py` | Independent pre-execution firewall enforcing emergency stop, `EXECUTION_ENABLED`, `ALLOWED_ACTIONS`, intent version, `MAX_COMMAND_AGE_MS`, key/text safety, bounds, and confirmation gates. |
| `app/execution/mouse.py` | `MouseExecutor`: PyAutoGUI (`FAILSAFE=True`) dispatch for `click`, `double_click`, and `scroll` on a dedicated worker with `finally` button cleanup. |
| `app/execution/keyboard.py` | `KeyboardExecutor`: Safe `type` and `press_key` dispatch with key allowlist validation, null-byte rejection, text length caps, and guaranteed modifier `keyUp` cleanup. |
| `app/execution/emergency.py` | `EmergencyStopController`: Thread-safe emergency latch, active task cancellation, input release, and non-GUI-loop Windows hotkey monitor (`user32.GetAsyncKeyState` via `ctypes`). |
| `app/execution/controller.py` | `ExecutionController`: Sequential async execution pipeline, confirmation callback hook, dry-run mode, `wait` handling, metrics recording, and redacted logging. |

---

## 4. Windows DPI & Multi-Monitor Coordinate Mapping

Inspected directly in `pyautogui._pyautogui_win` (`0.9.54`):
- On import, PyAutoGUI calls `ctypes.windll.user32.SetProcessDPIAware()`, which enables **System DPI awareness** (not Per-Monitor V2).
- Meanwhile, `mss` (`ScreenObserver`) captures **physical monitor pixels** per display.
- On multi-monitor Windows 11 setups with mixed scaling (e.g., primary laptop display at `150%` and external monitor at `100%`), logical OS coordinates and physical capture coordinates can diverge.

**SkyPilot Mitigation (`CoordinateMapper`)**:
1. Requires explicit `screen_dimensions` (or `MonitorGeometry`) for all pointer actions (`click`, `double_click`).
2. Checks `(x, y)` against source frame dimensions first (`0 <= x < source_w`, `0 <= y < source_h`).
3. When target physical/logical display geometry differs from source frame geometry, checks aspect-ratio consistency (`|scale_x - scale_y| <= 0.02`). If scaling is ambiguous, non-uniform, or missing, the action is **rejected** (`uncertain_coordinate_mapping`) rather than clicking blindly.
4. Supports monitor origin offset `(monitor.left + mapped_x, monitor.top + mapped_y)` for multi-monitor layouts.

---

## 5. Worker Concurrency, Sequential Dispatch & Emergency Stop

- **Dedicated Single Worker (`ThreadPoolExecutor(max_workers=1)`)**: PyAutoGUI is synchronous and global-stateful. Dispatching mouse and keyboard calls on a single dedicated worker protected by an `asyncio.Lock` prevents overlapping mouse/keyboard race conditions and keeps the `asyncio` event loop non-blocking.
- **Modifier Safety (`KeyboardExecutor`)**: For combinations like `ctrl+c`, modifiers are pressed sequentially while recorded in `_active_modifiers`, the final key is pressed, and every held modifier is released in reverse order inside `try ... finally`.
- **Emergency Stop (`EmergencyStopController`)**:
  - Does **not** depend on a GUI window event loop.
  - Supports programmatic trigger (`await emergency_controller.trigger(reason)`) and an optional lightweight Win32 background thread checking `user32.GetAsyncKeyState` for the configured combo (default `ctrl+alt+shift+escape`).
  - Immediately sets `SharedState.emergency_stop_event` (when linked), cancels the currently running command/batch task, calls `emergency_release()` on both `MouseExecutor` and `KeyboardExecutor`, and blocks all subsequent execution until explicitly reset by the operator.
