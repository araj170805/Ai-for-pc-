"""Allowlisted local application launcher with strict path and process verification."""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.core.config import ActionType, AppSettings
from app.execution.mouse import ExecutionBlockedError, ExecutionDispatchError
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand, validate_symbolic_app_id
from app.perception.privacy import (
    ForegroundWindowInfo,
    inspect_win32_foreground_window,
    normalize_process_name,
    target_process_matches,
)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TH32CS_SNAPPROCESS = 0x00000002
_MAX_PATH = 260


class AppLaunchLifecycleState(StrEnum):
    """Granular lifecycle stages for application launching and focus acquisition."""

    NOT_LAUNCHED = "not_launched"
    LAUNCH_REQUESTED = "launch_requested"
    PROCESS_CREATED = "process_created"
    PROCESS_DETECTED = "process_detected"
    WINDOW_FOREGROUND = "window_foreground"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AppRegistryEntry:
    """Immutable allowlisted desktop application entry."""

    app_id: str
    executable_name: str
    expected_processes: tuple[str, ...]
    candidate_paths_fn: Callable[[], tuple[Path, ...]]


@dataclass(frozen=True, slots=True)
class AppLaunchResult:
    """Verified outcome of launching an allowlisted desktop application."""

    app_id: str
    executable_path: str
    executable_name: str
    pid: int
    lifecycle_state: AppLaunchLifecycleState
    process_verified: bool
    foreground_verified: bool
    actual_process_name: str | None = None
    reason: str = "ok"


def _chrome_candidates() -> tuple[Path, ...]:
    candidates: list[Path] = []
    for env_var in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
        root = os.environ.get(env_var, "").strip()
        if root:
            candidates.append(Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe")
    return tuple(candidates)


def _notepad_candidates() -> tuple[Path, ...]:
    sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows").strip() or r"C:\Windows"
    return (
        Path(sys_root) / "System32" / "notepad.exe",
        Path(sys_root) / "notepad.exe",
    )


def _calculator_candidates() -> tuple[Path, ...]:
    sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows").strip() or r"C:\Windows"
    return (Path(sys_root) / "System32" / "calc.exe",)


APPROVED_APP_REGISTRY: dict[str, AppRegistryEntry] = {
    "chrome": AppRegistryEntry(
        app_id="chrome",
        executable_name="chrome.exe",
        expected_processes=("chrome.exe",),
        candidate_paths_fn=_chrome_candidates,
    ),
    "notepad": AppRegistryEntry(
        app_id="notepad",
        executable_name="notepad.exe",
        expected_processes=("notepad.exe",),
        candidate_paths_fn=_notepad_candidates,
    ),
    "calculator": AppRegistryEntry(
        app_id="calculator",
        executable_name="calc.exe",
        expected_processes=("calculatorapp.exe", "calc.exe"),
        candidate_paths_fn=_calculator_candidates,
    ),
}


def resolve_approved_executable(app_id: str) -> tuple[AppRegistryEntry, Path]:
    """Resolve and validate the executable path for an approved symbolic ``app_id``."""
    canonical = validate_symbolic_app_id(app_id)
    entry = APPROVED_APP_REGISTRY.get(canonical)
    if entry is None:
        raise ValueError(f"Unknown application identifier: {app_id!r}")

    for candidate in entry.candidate_paths_fn():
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_absolute() or not resolved.is_file():
            continue
        if resolved.name.lower() != entry.executable_name.lower():
            continue
        return entry, resolved

    raise FileNotFoundError(
        f"Approved executable '{entry.executable_name}' for app_id='{canonical}' was not found."
    )


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG),
        ("dwFlags", wt.DWORD),
        ("szExeFile", wt.WCHAR * _MAX_PATH),
    ]


def inspect_win32_process_image(pid: int) -> str | None:
    """Return executable basename for ``pid`` using Win32 APIs, or None if unavailable."""
    if sys.platform != "win32" or pid <= 0:
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    kernel32 = windll.kernel32
    hproc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not hproc:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name
    finally:
        kernel32.CloseHandle(hproc)
    return None


def find_running_process_match(expected_processes: tuple[str, ...]) -> tuple[int, str] | None:
    """Scan local Windows processes for any matching allowlisted executable name."""
    if sys.platform != "win32" or not expected_processes:
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    kernel32 = windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return None
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            return None
        while True:
            exe_name = str(entry.szExeFile).strip()
            pid = int(entry.th32ProcessID)
            if any(target_process_matches(exp, exe_name) for exp in expected_processes):
                return pid, exe_name
            if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                break
    finally:
        kernel32.CloseHandle(snap)
    return None


def _default_popen(exe_path: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [str(exe_path)],
        shell=False,
        close_fds=True,
    )


class AppLauncher:
    """Safely launches allowlisted desktop applications without shell execution."""

    SUPPORTED_ACTIONS = frozenset({ActionType.LAUNCH_APP})

    def __init__(
        self,
        *,
        settings: AppSettings,
        validator: ActionValidator,
        path_resolver: Callable[[str], tuple[AppRegistryEntry, Path]] | None = None,
        process_spawner: Callable[[Path], Any] | None = None,
        process_inspector: Callable[[int], str | None] | None = None,
        process_scanner: Callable[[tuple[str, ...]], tuple[int, str] | None] | None = None,
        focus_inspector: Callable[[], ForegroundWindowInfo] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        executor: ThreadPoolExecutor | None = None,
        verify_timeout_seconds: float = 2.5,
    ) -> None:
        self.settings = settings
        self.validator = validator
        self._path_resolver = path_resolver or resolve_approved_executable
        self._process_spawner = process_spawner or _default_popen
        self._process_inspector = process_inspector or inspect_win32_process_image
        self._process_scanner = process_scanner or find_running_process_match
        self._focus_inspector = focus_inspector or inspect_win32_foreground_window
        self._sleep_fn = sleep_fn or time.sleep
        self._executor = executor
        self._owns_executor = executor is None
        self._verify_timeout_seconds = max(0.05, verify_timeout_seconds)

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="skypilot-launch",
            )
            self._owns_executor = True
        return self._executor

    def _validate_resolved_executable(
        self,
        entry: AppRegistryEntry,
        resolved_path: Path,
    ) -> Path:
        if not isinstance(resolved_path, Path):
            raise ExecutionDispatchError("Resolved executable path must be a Path instance.")
        if not resolved_path.is_absolute():
            raise ExecutionDispatchError("Refusing non-absolute executable path.")
        if resolved_path.name.lower() != entry.executable_name.lower():
            raise ExecutionDispatchError(
                f"Executable identity mismatch: expected '{entry.executable_name}', "
                f"got '{resolved_path.name}'."
            )
        if not resolved_path.exists() or not resolved_path.is_file():
            raise ExecutionDispatchError(
                f"Approved executable does not exist as a file: '{resolved_path}'."
            )
        return resolved_path

    def _launch_sync(self, app_id: str) -> AppLaunchResult:
        canonical = validate_symbolic_app_id(app_id)
        entry = APPROVED_APP_REGISTRY.get(canonical)
        if entry is None:
            raise ExecutionBlockedError(f"Unknown application identifier: {canonical!r}")

        try:
            resolved_entry, exe_path = self._path_resolver(canonical)
            validated_exe = self._validate_resolved_executable(resolved_entry, exe_path)
        except Exception as exc:
            raise ExecutionDispatchError(
                f"App resolution failed for '{canonical}': {type(exc).__name__}: {exc}"
            ) from exc

        try:
            proc = self._process_spawner(validated_exe)
        except Exception as exc:
            raise ExecutionDispatchError(
                f"Subprocess creation failed for '{canonical}': {type(exc).__name__}: {exc}"
            ) from exc

        raw_pid = int(getattr(proc, "pid", 0) or 0)
        if raw_pid <= 0:
            raise ExecutionDispatchError(
                f"Launched subprocess for '{canonical}' returned invalid PID ({raw_pid})."
            )

        # Verify actual process identity (PID image or expected handoff process), never just Popen.
        deadline = time.perf_counter() + self._verify_timeout_seconds
        verified_pid = 0
        verified_proc_name = ""
        poll = getattr(proc, "poll", None)

        while True:
            inspected_name = self._process_inspector(raw_pid)
            if inspected_name and any(
                target_process_matches(exp, inspected_name)
                for exp in resolved_entry.expected_processes
            ):
                verified_pid = raw_pid
                verified_proc_name = normalize_process_name(inspected_name)
                break

            scanned = self._process_scanner(resolved_entry.expected_processes)
            if scanned is not None and scanned[0] > 0:
                verified_pid = int(scanned[0])
                verified_proc_name = normalize_process_name(scanned[1])
                break

            fg = self._focus_inspector()
            if fg.is_available and any(
                target_process_matches(exp, fg.process_name)
                for exp in resolved_entry.expected_processes
            ):
                verified_pid = fg.pid if fg.pid > 0 else raw_pid
                verified_proc_name = normalize_process_name(fg.process_name)
                break

            if callable(poll) and poll() is not None and time.perf_counter() >= deadline:
                break
            if time.perf_counter() >= deadline:
                break
            self._sleep_fn(0.05)

        if not verified_proc_name or verified_pid <= 0:
            raise ExecutionDispatchError(
                f"Process verification failed for '{canonical}' (pid={raw_pid}): "
                "expected executable identity not detected."
            )

        fg_after = self._focus_inspector()
        foreground_ok = (
            fg_after.is_available
            and not fg_after.is_secure_desktop
            and any(
                target_process_matches(exp, fg_after.process_name)
                for exp in resolved_entry.expected_processes
            )
        )
        lifecycle = (
            AppLaunchLifecycleState.WINDOW_FOREGROUND
            if foreground_ok
            else AppLaunchLifecycleState.PROCESS_DETECTED
        )
        return AppLaunchResult(
            app_id=canonical,
            executable_path=str(validated_exe),
            executable_name=resolved_entry.executable_name,
            pid=verified_pid,
            lifecycle_state=lifecycle,
            process_verified=True,
            foreground_verified=foreground_ok,
            actual_process_name=verified_proc_name,
            reason="foreground_acquired" if foreground_ok else "process_verified_not_foreground",
        )

    async def execute(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        emergency_stopped: bool = False,
        confirmed: bool = False,
        dry_run: bool = False,
        validation_now: float | None = None,
    ) -> AppLaunchResult:
        """Validate and launch an approved application cleanly on worker thread."""
        if command.action not in self.SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported launcher action: {command.action.value}")

        result = self.validator.validate(
            command=command,
            current_intent_version=current_intent_version,
            screen_dimensions=screen_dimensions,
            emergency_stopped=emergency_stopped,
            now=validation_now,
            confirmed=confirmed,
            dry_run=dry_run,
        )
        if not result.is_valid:
            raise ExecutionBlockedError(f"Launch command rejected: {result.rejection_reason}")

        assert command.app_id is not None
        canonical = validate_symbolic_app_id(command.app_id)
        entry = APPROVED_APP_REGISTRY[canonical]
        if dry_run:
            return AppLaunchResult(
                app_id=canonical,
                executable_path="",
                executable_name=entry.executable_name,
                pid=0,
                lifecycle_state=AppLaunchLifecycleState.LAUNCH_REQUESTED,
                process_verified=False,
                foreground_verified=False,
                reason="dry_run",
            )

        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        return await loop.run_in_executor(executor, lambda: self._launch_sync(canonical))

    def close(self) -> None:
        """Shut down owned worker thread cleanly."""
        if self._owns_executor and self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
