"""Validated PyAutoGUI mouse execution controller for Windows 11."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.core.config import ActionType, AppSettings
from app.execution.coordinates import MonitorGeometry, MonitorTopologySnapshot
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand, ScrollDirection


class ExecutionBlockedError(RuntimeError):
    """Raised when a desktop action is blocked by execution safety guards."""


class ExecutionDispatchError(RuntimeError):
    """Raised when PyAutoGUI fails or FAILSAFE cannot be guaranteed."""


def _default_pyautogui_factory() -> Any:
    try:
        import pyautogui
    except ImportError as exc:
        raise ExecutionDispatchError(
            "The 'pyautogui' package is required for desktop automation. "
            'Install automation dependencies with: pip install -e ".[automation]"'
        ) from exc
    return pyautogui


def _resolve_signed_scroll(command: ComputerCommand) -> tuple[str, int]:
    assert command.scroll_amount is not None
    amount = abs(command.scroll_amount)
    direction = command.scroll_direction
    if direction == ScrollDirection.UP:
        return "vertical", amount
    if direction == ScrollDirection.DOWN:
        return "vertical", -amount
    if direction == ScrollDirection.RIGHT:
        return "horizontal", amount
    if direction == ScrollDirection.LEFT:
        return "horizontal", -amount
    return "vertical", command.scroll_amount


class MouseExecutor:
    """Validated mouse automation controller with FAILSAFE enforcement."""

    SUPPORTED_ACTIONS = frozenset({ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.SCROLL})

    def __init__(
        self,
        *,
        settings: AppSettings,
        validator: ActionValidator,
        backend_factory: Callable[[], Any] | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.settings = settings
        self.validator = validator
        self._backend_factory = backend_factory or _default_pyautogui_factory
        self._owns_executor = executor is None
        self._executor = executor
        self._backend: Any | None = None
        self._active_buttons: set[str] = set()

    @property
    def active_buttons(self) -> frozenset[str]:
        """Return currently tracked held mouse buttons."""
        return frozenset(self._active_buttons)

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="skypilot-mouse",
            )
            self._owns_executor = True
        return self._executor

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            self._backend = self._backend_factory()
        self._backend.FAILSAFE = True
        self._backend.PAUSE = self.settings.execution_pause_seconds
        if getattr(self._backend, "FAILSAFE", False) is not True:
            raise ExecutionDispatchError("Refusing execution: PyAutoGUI FAILSAFE is not True.")
        return self._backend

    def _dispatch_sync(
        self,
        command: ComputerCommand,
        *,
        target_x: int | None,
        target_y: int | None,
    ) -> None:
        backend = self._ensure_backend()
        try:
            if command.action == ActionType.CLICK:
                assert target_x is not None and target_y is not None
                self._active_buttons.add("left")
                backend.click(x=target_x, y=target_y, button="left")
            elif command.action == ActionType.DOUBLE_CLICK:
                assert target_x is not None and target_y is not None
                self._active_buttons.add("left")
                backend.doubleClick(x=target_x, y=target_y, button="left")
            elif command.action == ActionType.SCROLL:
                axis, clicks = _resolve_signed_scroll(command)
                if axis == "horizontal" and hasattr(backend, "hscroll"):
                    backend.hscroll(clicks, x=target_x, y=target_y)
                else:
                    backend.scroll(clicks, x=target_x, y=target_y)
        except Exception as exc:
            raise ExecutionDispatchError(
                f"Mouse action '{command.action.value}' failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            self._active_buttons.clear()

    async def execute(
        self,
        command: ComputerCommand,
        *,
        current_intent_version: int,
        screen_dimensions: tuple[int, int] | None,
        image_dimensions: tuple[int, int] | None = None,
        emergency_stopped: bool = False,
        confirmed: bool = False,
        dry_run: bool = False,
        monitor_geometry: MonitorGeometry | None = None,
        topology: MonitorTopologySnapshot | None = None,
        previous_topology: MonitorTopologySnapshot | None = None,
        allow_mixed_dpi: bool = False,
        validation_now: float | None = None,
    ) -> tuple[int | None, int | None]:
        """Validate and dispatch a mouse command on the automation worker."""
        if command.action not in self.SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported mouse action: {command.action.value}")

        result = self.validator.validate(
            command=command,
            current_intent_version=current_intent_version,
            screen_dimensions=screen_dimensions,
            image_dimensions=image_dimensions,
            emergency_stopped=emergency_stopped,
            now=validation_now,
            confirmed=confirmed,
            dry_run=dry_run,
            monitor_geometry=monitor_geometry,
            topology=topology,
            previous_topology=previous_topology,
            allow_mixed_dpi=allow_mixed_dpi,
        )
        if not result.is_valid:
            raise ExecutionBlockedError(f"Mouse command rejected: {result.rejection_reason}")

        target_x = result.mapped_coordinates.x if result.mapped_coordinates else command.x
        target_y = result.mapped_coordinates.y if result.mapped_coordinates else command.y
        if dry_run:
            return target_x, target_y

        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        try:
            await loop.run_in_executor(
                executor,
                lambda: self._dispatch_sync(command, target_x=target_x, target_y=target_y),
            )
        finally:
            self.emergency_release()
        return target_x, target_y

    def emergency_release(self) -> None:
        """Release any tracked mouse buttons cleanly during emergency stop or errors."""
        held = list(self._active_buttons)
        self._active_buttons.clear()
        if not held:
            return
        if self._backend is None:
            with contextlib.suppress(Exception):
                self._backend = self._backend_factory()
        if self._backend is not None and hasattr(self._backend, "mouseUp"):
            for btn in held:
                with contextlib.suppress(Exception):
                    self._backend.mouseUp(button=btn)

    def close(self) -> None:
        """Release held buttons and shut down owned worker thread."""
        self.emergency_release()
        if self._owns_executor and self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
