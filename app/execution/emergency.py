"""Independent emergency stop latch, task canceller, and Windows hotkey monitor."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import sys
import threading
from collections.abc import Callable

from app.core.state import SharedState
from app.execution.keyboard import KeyboardExecutor
from app.execution.mouse import MouseExecutor
from app.intelligence.commands import validate_key_specification

_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "escape": 0x1B,
    "esc": 0x1B,
    "pause": 0x13,
    "backspace": 0x08,
    "f12": 0x7B,
}


def _parse_hotkey_vks(hotkey_spec: str) -> tuple[int, ...]:
    normalized = validate_key_specification(hotkey_spec)
    parts = normalized.split("+")
    vks: list[int] = []
    for part in parts:
        if part in _VK_MAP:
            vks.append(_VK_MAP[part])
        elif len(part) == 1 and part.isalnum():
            vks.append(ord(part.upper()))
        else:
            raise ValueError(f"Unsupported emergency hotkey token: {part!r}")
    return tuple(vks)


def _win32_is_combo_pressed(vks: tuple[int, ...]) -> bool:
    if sys.platform != "win32":
        return False
    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return False
    get_state = user32.user32.GetAsyncKeyState
    return all((get_state(vk) & 0x8000) != 0 for vk in vks)


class EmergencyStopController:
    """Thread-safe emergency stop mechanism independent of any GUI event loop."""

    def __init__(
        self,
        *,
        shared_state: SharedState | None = None,
        mouse_executor: MouseExecutor | None = None,
        keyboard_executor: KeyboardExecutor | None = None,
        hotkey_spec: str = "ctrl+alt+shift+escape",
        key_probe: Callable[[tuple[int, ...]], bool] | None = None,
    ) -> None:
        self._shared_state = shared_state
        self._mouse_executor = mouse_executor
        self._keyboard_executor = keyboard_executor
        self._hotkey_spec = hotkey_spec
        self._hotkey_vks = _parse_hotkey_vks(hotkey_spec)
        self._key_probe = key_probe or _win32_is_combo_pressed

        self._lock = threading.Lock()
        self._stopped = False
        self._reason: str | None = None
        self._active_tasks: set[asyncio.Task[object]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._trigger_callbacks: list[Callable[[str], None]] = []

    @property
    def is_stopped(self) -> bool:
        """Return True if emergency stop has been triggered and not yet reset."""
        with self._lock:
            if self._shared_state is not None and self._shared_state.emergency_stop_event.is_set():
                return True
            return self._stopped

    @property
    def reason(self) -> str | None:
        """Return the recorded emergency-stop reason, if active."""
        with self._lock:
            if self._reason is not None:
                return self._reason
        if self._shared_state is not None:
            return self._shared_state.emergency_stop_reason
        return None

    @property
    def hotkey_spec(self) -> str:
        """Return configured emergency-stop hotkey combination."""
        return self._hotkey_spec

    def register_task(self, task: asyncio.Task[object]) -> None:
        """Track an active execution task so emergency stop cancels it immediately."""
        with self._lock:
            self._loop = task.get_loop()
            self._active_tasks.add(task)
        task.add_done_callback(self._discard_task)

    def _discard_task(self, task: asyncio.Task[object]) -> None:
        with self._lock:
            self._active_tasks.discard(task)

    def register_trigger_callback(self, callback: Callable[[str], None]) -> None:
        """Register a lightweight thread-safe callback invoked when emergency stop triggers."""
        with self._lock:
            if callback not in self._trigger_callbacks:
                self._trigger_callbacks.append(callback)

    def trigger_sync(self, reason: str = "emergency_stop_triggered") -> None:
        """Immediately latch emergency stop, release inputs, and cancel tracked tasks."""
        cleaned = reason.strip() or "emergency_stop_triggered"
        with self._lock:
            self._stopped = True
            self._reason = cleaned
            tasks = list(self._active_tasks)
            loop = self._loop
            callbacks = list(self._trigger_callbacks)

        if self._mouse_executor is not None:
            self._mouse_executor.emergency_release()
        if self._keyboard_executor is not None:
            self._keyboard_executor.emergency_release()

        if self._shared_state is not None:
            self._shared_state.emergency_stop_event.set()
            self._shared_state.intent_changed_event.set()

        for cb in callbacks:
            with contextlib.suppress(Exception):
                cb(cleaned)

        if loop is not None and not loop.is_closed():
            for task in tasks:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(task.cancel)

    async def trigger(self, reason: str = "emergency_stop_triggered") -> None:
        """Async wrapper latching SharedState and releasing all inputs immediately."""
        cleaned = reason.strip() or "emergency_stop_triggered"
        if self._shared_state is not None:
            await self._shared_state.trigger_emergency_stop(cleaned)
        self.trigger_sync(cleaned)

    def reset(self) -> None:
        """Explicitly clear local emergency stop state (requires deliberate operator call)."""
        with self._lock:
            self._stopped = False
            self._reason = None
        if self._shared_state is not None:
            self._shared_state.emergency_stop_event.clear()

    def start_hotkey_monitor(self, *, poll_interval_s: float = 0.03) -> None:
        """Start a lightweight background Win32 hotkey monitor independent of GUI loops."""
        with self._lock:
            if self._monitor_thread is not None and self._monitor_thread.is_alive():
                return
            self._monitor_stop.clear()
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                args=(poll_interval_s,),
                name="skypilot-emergency-hotkey",
                daemon=True,
            )
            self._monitor_thread.start()

    def _monitor_loop(self, poll_interval_s: float) -> None:
        while not self._monitor_stop.wait(poll_interval_s):
            if self._key_probe(self._hotkey_vks):
                self.trigger_sync(f"hotkey:{self._hotkey_spec}")
                break

    def stop_hotkey_monitor(self) -> None:
        """Stop the background hotkey monitor thread safely."""
        self._monitor_stop.set()
        thread = self._monitor_thread
        self._monitor_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
