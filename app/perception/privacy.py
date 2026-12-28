"""Sensitive-window and UAC secure-desktop privacy gate for SkyPilot AI.

Operates independently of Gemini so screen frames captured from password managers,
banking/authentication portals, UAC prompts, or unreadable/secure desktops are
blocked locally before reaching inference and are never logged in plaintext.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import AppSettings

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_DESKTOP_READOBJECTS = 0x0001
_WM_GETTEXT = 0x000D
_WM_GETTEXTLENGTH = 0x000E
_SMTO_ABORTIFHUNG = 0x0002
_GA_ROOT = 2

_TARGET_PROCESS_ALIASES: dict[str, frozenset[str]] = {
    "calc.exe": frozenset({"calc.exe", "calculatorapp.exe"}),
    "calculatorapp.exe": frozenset({"calc.exe", "calculatorapp.exe"}),
    "wt.exe": frozenset({"wt.exe", "windowsterminal.exe"}),
    "windowsterminal.exe": frozenset({"wt.exe", "windowsterminal.exe"}),
}


def normalize_process_name(name: str | None) -> str:
    """Normalize a Windows executable/process identifier for comparison."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return ""
    if cleaned.endswith(".exe"):
        return cleaned
    return f"{cleaned}.exe"


def target_process_matches(expected: str | None, actual: str | None) -> bool:
    """Return True when the inspected foreground process matches ``expected``."""
    norm_expected = normalize_process_name(expected)
    if not norm_expected:
        return True
    norm_actual = normalize_process_name(actual)
    if not norm_actual:
        return False
    aliases = _TARGET_PROCESS_ALIASES.get(norm_expected, frozenset({norm_expected}))
    return norm_actual in aliases


DEFAULT_BLOCKED_PROCESSES: tuple[str, ...] = (
    "1password.exe",
    "bitwarden.exe",
    "keepass.exe",
    "keepassxc.exe",
    "dashlane.exe",
    "lastpass.exe",
    "consent.exe",
    "credentialuibroker.exe",
    "lockapp.exe",
    "logonui.exe",
    "keychain",
)

DEFAULT_BLOCKED_APPS: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keepass",
    "dashlane",
    "lastpass",
    "authenticator",
    "windows security",
    "user account control",
    "incognito",
    "inprivate",
    "registry editor",
)

DEFAULT_BLOCKED_TITLE_PATTERNS: tuple[str, ...] = (
    r"password",
    r"passcode",
    r"passphrase",
    r"two[- ]factor",
    r"\b2fa\b",
    r"\botp\b",
    r"one[- ]time\s+(?:code|password)",
    r"sign\s*in",
    r"log\s*in",
    r"authentication",
    r"credential",
    r"secret\s*key",
    r"api\s*key",
    r"credit\s*card",
    r"\bbank(?:ing)?\b",
    r"checkout|payment",
    r"incognito|inprivate|private\s+browsing",
    r"user\s+account\s+control",
)


@dataclass(frozen=True, slots=True)
class ForegroundWindowInfo:
    """Metadata describing the current Windows foreground window."""

    hwnd: int = 0
    title: str = ""
    process_name: str = ""
    process_path: str = ""
    pid: int = 0
    is_secure_desktop: bool = False
    is_available: bool = True
    error_reason: str | None = None


@dataclass(frozen=True, slots=True)
class PrivacyDecision:
    """Outcome of evaluating whether a screen frame may leave local perception."""

    allowed: bool
    reason: str
    category: str = "safe"
    redacted_label: str = "safe_window"
    is_uncertain: bool = False


def _inspect_win32_hwnd(
    hwnd: int,
    user32: Any,
    kernel32: Any,
) -> ForegroundWindowInfo:
    """Resolve title, PID, and process name for a validated non-zero Win32 HWND."""
    if hwnd == 0:
        return ForegroundWindowInfo(
            hwnd=0,
            is_available=False,
            error_reason="no_foreground_window",
        )

    title = ""
    try:
        length = int(user32.GetWindowTextLengthW(hwnd) or 0)
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
    except Exception:
        title = ""

    pid_val = wt.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
    pid = int(pid_val.value)

    process_path = ""
    process_name = ""
    if pid > 0:
        hproc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if hproc:
            try:
                pbuf = ctypes.create_unicode_buffer(1024)
                psize = wt.DWORD(1024)
                if kernel32.QueryFullProcessImageNameW(hproc, 0, pbuf, ctypes.byref(psize)):
                    process_path = pbuf.value
                    process_name = Path(process_path).name
            finally:
                kernel32.CloseHandle(hproc)

    if not title and not process_name:
        return ForegroundWindowInfo(
            hwnd=hwnd,
            pid=pid,
            is_available=False,
            error_reason="empty_window_identity",
        )

    return ForegroundWindowInfo(
        hwnd=hwnd,
        title=title,
        process_name=process_name,
        process_path=process_path,
        pid=pid,
        is_secure_desktop=False,
        is_available=True,
    )


def inspect_win32_foreground_window() -> ForegroundWindowInfo:
    """Inspect active Windows 11 foreground window, process name, and secure desktop."""
    if sys.platform != "win32":
        return ForegroundWindowInfo(
            is_available=False,
            error_reason="non_windows_platform",
        )

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return ForegroundWindowInfo(
            is_available=False,
            error_reason="win32_ctypes_unavailable",
        )

    user32 = windll.user32
    kernel32 = windll.kernel32

    # Detect UAC / Winlogon secure desktop via OpenInputDesktop.
    try:
        hdesk = user32.OpenInputDesktop(0, False, _DESKTOP_READOBJECTS)
        if not hdesk:
            return ForegroundWindowInfo(
                is_secure_desktop=True,
                is_available=False,
                error_reason="secure_desktop_active",
            )
        user32.CloseDesktop(hdesk)
    except Exception:
        return ForegroundWindowInfo(
            is_secure_desktop=True,
            is_available=False,
            error_reason="input_desktop_probe_failed",
        )

    hwnd = int(user32.GetForegroundWindow() or 0)
    return _inspect_win32_hwnd(hwnd, user32, kernel32)


def inspect_win32_window_at_point(x: int, y: int) -> ForegroundWindowInfo:
    """Inspect the top-level root Windows 11 window located at physical screen (x, y)."""
    if sys.platform != "win32":
        return ForegroundWindowInfo(
            is_available=False,
            error_reason="non_windows_platform",
        )

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return ForegroundWindowInfo(
            is_available=False,
            error_reason="win32_ctypes_unavailable",
        )

    user32 = windll.user32
    kernel32 = windll.kernel32

    try:
        hdesk = user32.OpenInputDesktop(0, False, _DESKTOP_READOBJECTS)
        if not hdesk:
            return ForegroundWindowInfo(
                is_secure_desktop=True,
                is_available=False,
                error_reason="secure_desktop_active",
            )
        user32.CloseDesktop(hdesk)
    except Exception:
        return ForegroundWindowInfo(
            is_secure_desktop=True,
            is_available=False,
            error_reason="input_desktop_probe_failed",
        )

    child_hwnd = int(user32.WindowFromPoint(wt.POINT(int(x), int(y))) or 0)
    if child_hwnd == 0:
        return ForegroundWindowInfo(
            hwnd=0,
            is_available=False,
            error_reason="no_window_at_point",
        )
    root_hwnd = int(user32.GetAncestor(child_hwnd, _GA_ROOT) or 0)
    return _inspect_win32_hwnd(root_hwnd or child_hwnd, user32, kernel32)


@dataclass(frozen=True, slots=True)
class WindowTextObservation:
    """In-memory text observation from an accessible Windows edit control."""

    available: bool
    text: str = ""
    hwnd: int = 0
    control_class: str = ""
    reason: str = "ok"
    process_name: str = ""


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("flags", wt.DWORD),
        ("hwndActive", wt.HWND),
        ("hwndFocus", wt.HWND),
        ("hwndCapture", wt.HWND),
        ("hwndMenuOwner", wt.HWND),
        ("hwndMoveSize", wt.HWND),
        ("hwndCaret", wt.HWND),
        ("rcCaret", wt.RECT),
    ]


def inspect_win32_foreground_text(
    *,
    expected_hwnd: int | None = None,
    timeout_ms: int = 150,
    max_chars: int = 4096,
) -> WindowTextObservation:
    """Read accessible edit-control text locally in memory without external uploads."""
    if sys.platform != "win32":
        return WindowTextObservation(available=False, reason="non_windows_platform")

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return WindowTextObservation(available=False, reason="win32_ctypes_unavailable")

    user32 = windll.user32
    fg_info = inspect_win32_foreground_window()
    if fg_info.is_secure_desktop or not fg_info.is_available or fg_info.hwnd <= 0:
        return WindowTextObservation(
            available=False,
            reason=fg_info.error_reason or "foreground_unavailable",
        )
    if expected_hwnd is not None and expected_hwnd > 0 and fg_info.hwnd != expected_hwnd:
        return WindowTextObservation(
            available=False,
            hwnd=fg_info.hwnd,
            reason="foreground_hwnd_mismatch",
            process_name=fg_info.process_name,
        )

    def _class_name(hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, buf, 128)
        return buf.value.strip()

    def _read_control_text(target_hwnd: int) -> str | None:
        res_len = wt.DWORD(0)
        ok_len = user32.SendMessageTimeoutW(
            target_hwnd,
            _WM_GETTEXTLENGTH,
            0,
            0,
            _SMTO_ABORTIFHUNG,
            timeout_ms,
            ctypes.byref(res_len),
        )
        if not ok_len:
            return None
        char_count = min(int(res_len.value), max_chars)
        if char_count <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(char_count + 1)
        copied = wt.DWORD(0)
        ok_txt = user32.SendMessageTimeoutW(
            target_hwnd,
            _WM_GETTEXT,
            char_count + 1,
            ctypes.byref(buf),
            _SMTO_ABORTIFHUNG,
            timeout_ms,
            ctypes.byref(copied),
        )
        if not ok_txt:
            return None
        return buf.value

    candidates: list[int] = []
    tid = int(user32.GetWindowThreadProcessId(fg_info.hwnd, None) or 0)
    if tid > 0:
        gti = _GUITHREADINFO()
        gti.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if user32.GetGUIThreadInfo(tid, ctypes.byref(gti)) and gti.hwndFocus:
            candidates.append(int(gti.hwndFocus))

    child_hwnds: list[int] = []
    enum_proc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _enum_child(chwnd: int, _lparam: int) -> bool:
        cls = _class_name(int(chwnd)).lower()
        if any(tok in cls for tok in ("edit", "richedit", "scintilla")):
            child_hwnds.append(int(chwnd))
        return True

    user32.EnumChildWindows(fg_info.hwnd, enum_proc(_enum_child), 0)
    for ch in child_hwnds:
        if ch not in candidates:
            candidates.append(ch)

    for target in candidates:
        cls = _class_name(target)
        if not any(tok in cls.lower() for tok in ("edit", "richedit", "scintilla")):
            continue
        txt = _read_control_text(target)
        if txt is not None:
            return WindowTextObservation(
                available=True,
                text=txt,
                hwnd=fg_info.hwnd,
                control_class=cls,
                reason="win32_control_text",
                process_name=fg_info.process_name,
            )

    return WindowTextObservation(
        available=False,
        hwnd=fg_info.hwnd,
        reason="accessible_text_control_unavailable",
        process_name=fg_info.process_name,
    )


class PrivacyGate:
    """Evaluates foreground windows and blocks sensitive/unknown frames before INFER."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        window_inspector: Callable[[], ForegroundWindowInfo] | None = None,
    ) -> None:
        self.settings = settings
        self._window_inspector = window_inspector or inspect_win32_foreground_window

        self._blocked_processes = tuple(
            dict.fromkeys(
                p.strip().lower()
                for p in (*DEFAULT_BLOCKED_PROCESSES, *settings.privacy_blocked_processes)
                if p.strip()
            )
        )
        self._blocked_apps = tuple(
            dict.fromkeys(
                a.strip().lower()
                for a in (*DEFAULT_BLOCKED_APPS, *settings.privacy_blocked_apps)
                if a.strip()
            )
        )
        raw_patterns = (
            *DEFAULT_BLOCKED_TITLE_PATTERNS,
            *settings.privacy_blocked_title_patterns,
        )
        self._title_regexes: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in raw_patterns if pattern.strip()
        )
        self._is_paused = False

    @property
    def is_paused(self) -> bool:
        """Return True when the most recent evaluation blocked inference for privacy."""
        return self._is_paused

    def evaluate(self, window: ForegroundWindowInfo | None = None) -> PrivacyDecision:
        """Inspect foreground window and return whether frame submission is safe."""
        if not self.settings.privacy_gate_enabled:
            self._is_paused = False
            return PrivacyDecision(
                allowed=True,
                reason="privacy_gate_disabled",
                category="disabled",
                redacted_label="unfiltered",
            )

        info = window if window is not None else self._window_inspector()

        if info.is_secure_desktop:
            self._is_paused = True
            return PrivacyDecision(
                allowed=False,
                reason=info.error_reason or "secure_desktop_active",
                category="secure_desktop",
                redacted_label="[REDACTED_SECURE_DESKTOP]",
                is_uncertain=True,
            )

        if not info.is_available or (not info.title.strip() and not info.process_name.strip()):
            if self.settings.privacy_fail_closed:
                self._is_paused = True
                return PrivacyDecision(
                    allowed=False,
                    reason=info.error_reason or "unknown_foreground_window",
                    category="unknown_window",
                    redacted_label="[REDACTED_UNKNOWN_WINDOW]",
                    is_uncertain=True,
                )
            self._is_paused = False
            return PrivacyDecision(
                allowed=True,
                reason="unknown_window_allowed_by_policy",
                category="unknown_allowed",
                redacted_label="unknown_window",
                is_uncertain=True,
            )

        proc_lower = info.process_name.strip().lower()
        title_lower = info.title.strip().lower()

        for blocked_proc in self._blocked_processes:
            if (
                proc_lower == blocked_proc
                or (blocked_proc.endswith(".exe") and proc_lower == blocked_proc)
                or (not blocked_proc.endswith(".exe") and blocked_proc in proc_lower)
            ):
                self._is_paused = True
                return PrivacyDecision(
                    allowed=False,
                    reason="blocked_process",
                    category="sensitive_process",
                    redacted_label="[REDACTED_WINDOW]",
                )

        for blocked_app in self._blocked_apps:
            if blocked_app in proc_lower or blocked_app in title_lower:
                self._is_paused = True
                return PrivacyDecision(
                    allowed=False,
                    reason="blocked_application",
                    category="sensitive_application",
                    redacted_label="[REDACTED_WINDOW]",
                )

        for regex in self._title_regexes:
            if regex.search(info.title):
                self._is_paused = True
                return PrivacyDecision(
                    allowed=False,
                    reason="blocked_window_title_pattern",
                    category="sensitive_title",
                    redacted_label="[REDACTED_WINDOW]",
                )

        self._is_paused = False
        return PrivacyDecision(
            allowed=True,
            reason="safe_foreground_window",
            category="safe",
            redacted_label=info.process_name or "safe_window",
        )
