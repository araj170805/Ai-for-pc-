# SkyPilot AI — Evaluator Demonstration Guide

This guide provides a **zero-API-cost** demonstration sequence first, followed by scoped hardware-only checks and a strictly guarded interactive workflow.

---

## 1. Safe Zero-Cost Evaluator Demo (Recommended First)

Runs all four concurrent loops (`OBSERVE`, `LISTEN`/`IntentManager`, `INFER`, `EXECUTE`), `PrivacyGate`, per-action confirmation, mocked Notepad execution, and screen-change verification completely offline using deterministic mocks:

```powershell
# 1. Verify safe defaults (AI, microphone, desktop control all OFF)
.venv\Scripts\python.exe main.py --check-config

# 2. Validate sample batch in dry-run firewall (no mouse/keyboard movement)
.venv\Scripts\python.exe main.py --execute-dry-run

# 3. Run full 9-step offline Notepad walkthrough (zero Gemini credits, zero OS IO)
.venv\Scripts\python.exe main.py --demo-mock
```

**Expected Result**: Prompts for explicit confirmation, prints `[PROPOSED ACTION]`, executes cleanly against mocked Notepad, reports `[VERIFY] Post-execution screen change observed`, `outcome_verified=True`, `emergency_stopped=False`, and exits `0`.

---

## 2. Optional Hardware-Only Local Demos (Zero Gemini Credits, Zero OS Input)

- **Live Desktop Screen Observation (`2 s`)**:
  ```powershell
  .venv\Scripts\python.exe main.py --observe-demo --duration 2 --monitor 1
  ```
- **Local Microphone Discovery & Capture Diagnostic**:
  ```powershell
  .venv\Scripts\python.exe main.py --list-audio-devices
  .venv\Scripts\python.exe main.py --listen-diagnostic --activate-mic --duration 15
  ```

---

## 3. Scoped Live Interactive Demo (Requires Explicit Opt-In & Notepad Focus)

Only run when you want to test real screen + voice + **at most 1** Gemini call + confirmed Notepad typing:

1. Open an empty Windows **Notepad** window (`notepad.exe`) and keep it focused. Close password managers, banking sites, or secret terminals.
2. Start a tightly capped interactive session:
   ```powershell
   $env:AI_MAX_CALLS_PER_SESSION="1"; $env:AI_MAX_RETRIES="0"; .venv\Scripts\python.exe main.py --interactive --enable-screen --enable-audio --enable-ai --enable-execution --duration 45
   ```
3. Confirm each capability prompt explicitly (`y`, `y`, `y`, `ENABLE EXECUTION`).
4. When `MICROPHONE ACTIVE — SPEAK NOW` appears, speak clearly: *"Type Hello from SkyPilot."*
5. Review `[PROPOSED ACTION]` and approve `[y/N]:` only if the coordinates/action target your Notepad window.
6. Press **`ctrl+alt+shift+escape`** or **`Ctrl+C`** at any time for immediate emergency stop.

For full step-by-step live validation procedures A–E, see [LIVE_DEMO_GUIDE.md](LIVE_DEMO_GUIDE.md).
