"""Validated PyAutoGUI keyboard execution controller for Windows 11."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.core.config import ActionType, AppSettings
from app.execution.mouse import (
    ExecutionBlockedError,
    ExecutionDispatchError,
    _default_pyautogui_factory,
)
from app.execution.validator import ActionValidator
from app.intelligence.commands import ComputerCommand, validate_key_specification


class KeyboardExecutor:
    """Validated keyboard automation controller with guaranteed modifier cleanup."""

    SUPPORTED_ACTIONS = frozenset({ActionType.TYPE, ActionType.PRESS_KEY})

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
        self._active_modifiers: set[str] = set()

    @property
    def active_modifiers(self) -> frozenset[str]:
        """Return currently tracked held modifier keys."""
        return frozenset(self._active_modifiers)

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="skypilot-keyboard",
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

    def _press_combo_sync(self, backend: Any, key_spec: str) -> None:
        parts = validate_key_specification(key_spec).split("+")
        if len(parts) == 1:
            backend.press(parts[0])
            return

        modifiers = parts[:-1]
        final_key = parts[-1]
        pressed_modifiers: list[str] = []
        try:
            for mod in modifiers:
                self._active_modifiers.add(mod)
                pressed_modifiers.append(mod)
                backend.keyDown(mod)
            backend.press(final_key)
        finally:
            for mod in reversed(pressed_modifiers):
                try:
                    backend.keyUp(mod)
                finally:
                    self._active_modifiers.discard(mod)

    def _dispatch_sync(self, command: ComputerCommand) -> None:
        backend = self._ensure_backend()
        try:
            if command.action == ActionType.TYPE:
                assert command.text is not None
                backend.write(command.text)
            elif command.action == ActionType.PRESS_KEY:
                assert command.key is not None
                self._press_combo_sync(backend, command.key)
        except ExecutionDispatchError:
            raise
        except Exception as exc:
            raise ExecutionDispatchError(
                f"Keyboard action '{command.action.value}' failed: {type(exc).__name__}: {exc}"
            ) from exc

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
    ) -> None:
        """Validate and dispatch a keyboard command on the automation worker."""
        if command.action not in self.SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported keyboard action: {command.action.value}")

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
            raise ExecutionBlockedError(f"Keyboard command rejected: {result.rejection_reason}")

        if dry_run:
            return

        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        try:
            await loop.run_in_executor(executor, lambda: self._dispatch_sync(command))
        finally:
            self.emergency_release()

    def emergency_release(self) -> None:
        """Release any tracked modifier keys cleanly during emergency stop or errors."""
        held = list(self._active_modifiers)
        self._active_modifiers.clear()
        if not held:
            return
        if self._backend is None:
            with contextlib.suppress(Exception):
                self._backend = self._backend_factory()
        if self._backend is not None and hasattr(self._backend, "keyUp"):
            for mod in held:
                with contextlib.suppress(Exception):
                    self._backend.keyUp(mod)

    def close(self) -> None:
        """Release held modifiers and shut down owned worker thread."""
        self.emergency_release()
        if self._owns_executor and self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
