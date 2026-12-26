"""Integration tests for the unified --interactive CLI runner and safety confirmations."""

from __future__ import annotations

import asyncio

import main as cli_main
import pytest
from app.core.config import ActionType, AppSettings, ConfigurationError
from app.execution.coordinates import (
    MonitorGeometry,
    WindowsMonitorDiscovery,
    build_topology_snapshot,
)
from app.intelligence.commands import ComputerCommand, Coordinates
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate


def _safe_topology_discovery() -> WindowsMonitorDiscovery:
    mon = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=640,
        height=360,
        dpi_scale=1.0,
        dpi_x=96,
        dpi_y=96,
        is_primary=True,
    )
    snap = build_topology_snapshot([mon], process_dpi_awareness=2)
    return WindowsMonitorDiscovery(probe_fn=lambda: snap)


def test_resolve_interactive_settings_keeps_defaults_disabled_unless_confirmed() -> None:
    """Even if base settings had flags enabled, interactive mode enforces explicit opt-in."""
    permissive = AppSettings(
        _env_file=None,
        audio_enabled=True,
        ai_enabled=True,
        gemini_api_key="AIzaMockValidKey1234567890",
        gemini_model="gemini-2.5-flash",
        execution_enabled=True,
        require_action_confirmation=False,
    )
    logs: list[str] = []

    # Case 1: No CLI opt-in flags -> everything disabled, confirmation preserved.
    effective, screen_on = cli_main.resolve_interactive_settings(
        permissive,
        input_fn=lambda _: "y",
        output_fn=logs.append,
    )
    assert screen_on is False
    assert effective.audio_enabled is False
    assert effective.ai_enabled is False
    assert effective.execution_enabled is False
    assert effective.require_action_confirmation is True

    # Case 2: Requesting AI and Execution, but user declines execution phrase.
    answers = iter(["y", "n"])
    effective_ai, _ = cli_main.resolve_interactive_settings(
        permissive,
        enable_ai=True,
        enable_execution=True,
        input_fn=lambda _: next(answers),
        output_fn=logs.append,
    )
    assert effective_ai.ai_enabled is True
    assert effective_ai.execution_enabled is False
    assert effective_ai.require_action_confirmation is True

    # Case 3: Missing API key raises ConfigurationError instead of starting broken AI.
    with pytest.raises(ConfigurationError):
        cli_main.resolve_interactive_settings(
            AppSettings(_env_file=None),
            enable_ai=True,
            input_fn=lambda _: "y",
            output_fn=logs.append,
        )


async def test_interactive_confirmation_handler_requires_yes_and_redacts_secrets() -> None:
    """Per-action confirmation prompt must redact secrets and reject non-yes replies."""
    secret = "AIzaSecretTokenDoNotPrint12345"
    settings = AppSettings(
        _env_file=None,
        gemini_api_key=secret,
        gemini_model="gemini-2.5-flash",
    )
    lines: list[str] = []
    answers = iter(["y", "n"])
    handler = cli_main.build_interactive_confirmation_handler(
        settings=settings,
        input_fn=lambda _: next(answers),
        output_fn=lines.append,
    )
    cmd = ComputerCommand(
        action=ActionType.CLICK,
        coordinates=Coordinates(x=100, y=100),
        reasoning_summary=f"Click using token {secret}",
        intent_version=1,
    )
    assert await handler(cmd) is True
    assert await handler(cmd) is False
    combined = "\n".join(lines)
    assert secret not in combined
    assert "***REDACTED***" in combined


async def test_interactive_runner_default_session_exits_cleanly_with_no_leaked_tasks() -> None:
    """Interactive runner with safe defaults prints redacted banner and shuts down cleanly."""
    secret = "AIzaSuperSecretKey999999"
    settings = AppSettings(_env_file=None, gemini_api_key=secret)
    output: list[str] = []

    before_tasks = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
    code = await cli_main.run_interactive_session(
        settings,
        duration_seconds=0.05,
        input_fn=lambda _: "n",
        output_fn=output.append,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Notepad",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )
    after_tasks = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}

    assert code == 0
    assert after_tasks == before_tasks
    joined = "\n".join(output)
    assert secret not in joined
    assert "OBSERVE=DISABLED" in joined
    assert "LISTEN=DISABLED" in joined
    assert "INFER=DISABLED" in joined
    assert "EXECUTE=DISABLED" in joined


async def test_cli_demo_mock_runs_offline_notepad_fallback_end_to_end() -> None:
    """Offline fallback --demo-mock runs the full Notepad demonstration cleanly."""
    lines: list[str] = []
    prompts = iter(["y", "y", "ENABLE EXECUTION", "y"])
    code = await cli_main.run_mock_demo(
        AppSettings(_env_file=None),
        input_fn=lambda _: next(prompts),
        output_fn=lines.append,
    )
    assert code == 0
    combined = "\n".join(lines)
    assert "AIzaMockDemoOnlyKey1234567890" not in combined
    assert "[PROPOSED ACTION]" in combined
    assert "[EXECUTE] executed=1" in combined
    assert "outcome_verified=True" in combined


async def test_interactive_audio_capture_expiry_flushes_and_allows_infer_tail() -> None:
    """Interactive mode warms audio, announces active mic, flushes at duration end, and executes."""
    import json
    from dataclasses import dataclass
    from typing import Any

    import numpy as np
    from app.perception.audio import AudioObserver, SpeechTranscriber
    from app.perception.vad import VoiceActivityDetector

    @dataclass
    class _WSeg:
        text: str
        avg_logprob: float = -0.1
        no_speech_prob: float = 0.01

    @dataclass
    class _WInfo:
        language: str = "en"

    class _MSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            arr = np.full((monitor["height"], monitor["width"], 4), 100, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    written: list[str] = []

    class _GUI:
        FAILSAFE = True
        PAUSE = 0.0

        def write(self, text: str) -> None:
            written.append(text)

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    class _Models:
        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            await asyncio.sleep(0.12)
            payload = {
                "status": "ready",
                "explanation": "Type greeting",
                "commands": [
                    {
                        "action": "type",
                        "text": "Hello from SkyPilot",
                        "reasoning_summary": "Type greeting into Notepad",
                    }
                ],
            }
            return type(
                "_R",
                (),
                {
                    "text": json.dumps(payload),
                    "parsed": None,
                    "usage_metadata": type(
                        "_U",
                        (),
                        {
                            "prompt_token_count": 50,
                            "candidates_token_count": 10,
                            "total_token_count": 60,
                        },
                    )(),
                },
            )()

    class _SDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": _Models()})()

        def close(self) -> None:
            return None

    class _SpeechStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start(self) -> None:
            speech = np.full((512, 1), 0.7, dtype=np.float32)
            silence = np.zeros((512, 1), dtype=np.float32)
            for _ in range(9):
                self._cb(speech, 512, None, None)
            self._cb(silence, 512, None, None)

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaInteractiveTailTest1234567890",
        gemini_model="gemini-tail-test",
        ai_min_request_interval_seconds=0.0,
        audio_block_duration_ms=32,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=250,
        vad_silence_duration_ms=600,
        execution_pause_seconds=0.0,
    )
    prompts = iter(["y", "y", "y", "ENABLE EXECUTION", "y"])
    outputs: list[str] = []
    audio_obs = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.8 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM",
                (),
                {
                    "transcribe": lambda self, audio, **kw: (
                        [_WSeg("Type Hello from SkyPilot")],
                        _WInfo(),
                    )
                },
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _SpeechStream(kw["callback"]),
        allow_activation=True,
    )

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_audio=True,
        enable_ai=True,
        enable_execution=True,
        duration_seconds=0.08,
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        audio_observer=audio_obs,
        mss_factory=_MSS,
        gemini_client_factory=_SDK,
        pyautogui_factory=lambda: _GUI(),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )

    assert code == 0
    assert written == ["Hello from SkyPilot"]
    joined = "\n".join(outputs)
    assert "MICROPHONE ACTIVE — SPEAK NOW" in joined
    assert "[EXECUTE] executed=1" in joined


async def test_interactive_audio_silence_exits_without_gemini_or_execution() -> None:
    """When no speech finalizes during capture, interactive exits with 0 Gemini/OS calls."""
    from typing import Any

    import numpy as np
    from app.perception.audio import AudioObserver, SpeechTranscriber
    from app.perception.vad import VoiceActivityDetector

    sdk_called = False
    gui_actions: list[str] = []

    class _MSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            arr = np.full((monitor["height"], monitor["width"], 4), 100, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    def _fail_sdk(api_key: str, timeout_seconds: float) -> Any:
        nonlocal sdk_called
        sdk_called = True
        raise AssertionError("Gemini SDK must not be called on silence")

    class _NoActionGUI:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, *args: Any, **kwargs: Any) -> None:
            gui_actions.append("click")

        def write(self, *args: Any, **kwargs: Any) -> None:
            gui_actions.append("write")

        def press(self, *args: Any, **kwargs: Any) -> None:
            gui_actions.append("press")

        def mouseUp(self, *args: Any, **kwargs: Any) -> None:
            return None

        def keyUp(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _SilentStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start(self) -> None:
            self._cb(np.zeros((512, 1), dtype=np.float32), 512, None, None)

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaInteractiveSilenceTest12345678",
        gemini_model="gemini-silence-test",
        audio_block_duration_ms=32,
    )
    prompts = iter(["y", "y", "y", "ENABLE EXECUTION"])
    outputs: list[str] = []
    audio_obs = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.01),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM", (), {"transcribe": lambda self, audio, **kw: ([], None)}
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _SilentStream(kw["callback"]),
        allow_activation=True,
    )

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_audio=True,
        enable_ai=True,
        enable_execution=True,
        duration_seconds=0.05,
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        audio_observer=audio_obs,
        mss_factory=_MSS,
        gemini_client_factory=_fail_sdk,
        pyautogui_factory=lambda: _NoActionGUI(),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )

    assert code == 0
    assert sdk_called is False
    assert gui_actions == []
    assert "intent_v=0" in "\n".join(outputs)


async def test_interactive_session_budget_exhausted_on_503_reports_reason_without_spam() -> None:
    """Interactive summary surfaces 503 + budget exhaustion once without repeated warnings."""
    from dataclasses import dataclass
    from typing import Any

    import numpy as np
    from app.perception.audio import AudioObserver, SpeechTranscriber
    from app.perception.vad import VoiceActivityDetector

    @dataclass
    class _WSeg:
        text: str
        avg_logprob: float = -0.1
        no_speech_prob: float = 0.01

    @dataclass
    class _WInfo:
        language: str = "en"

    class _MSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            arr = np.full((monitor["height"], monitor["width"], 4), 100, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    sdk_calls = 0

    class _OverloadError(RuntimeError):
        code = 503

    class _SDK503:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_calls
            del kwargs
            sdk_calls += 1
            raise _OverloadError("503 UNAVAILABLE")

        def close(self) -> None:
            return None

    class _ThreeIntentStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start(self) -> None:
            speech = np.full((512, 1), 0.7, dtype=np.float32)
            silence = np.zeros((512, 1), dtype=np.float32)
            for _ in range(3):
                for _ in range(8):
                    self._cb(speech, 512, None, None)
                for _ in range(4):
                    self._cb(silence, 512, None, None)

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    phrases = iter(["Intent one", "Intent two", "Intent three"])
    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaInteractive503Test1234567890",
        gemini_model="gemini-503-test",
        ai_max_calls_per_session=1,
        ai_max_retries=0,
        ai_min_request_interval_seconds=0.0,
        audio_block_duration_ms=32,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=250,
        vad_silence_duration_ms=100,
    )
    prompts = iter(["y", "y", "y"])
    outputs: list[str] = []
    audio_obs = AudioObserver(
        settings=settings,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.85 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM",
                (),
                {"transcribe": lambda self, audio, **kw: ([_WSeg(next(phrases))], _WInfo())},
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _ThreeIntentStream(kw["callback"]),
        allow_activation=True,
    )

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_audio=True,
        enable_ai=True,
        enable_execution=False,
        duration_seconds=0.5,
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        audio_observer=audio_obs,
        mss_factory=_MSS,
        gemini_client_factory=_SDK503,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )

    assert code == 0
    assert sdk_calls == 1
    joined = "\n".join(outputs)
    assert (
        outputs.count(
            next(
                line
                for line in outputs
                if line.startswith("[INFER] Session inference budget exhausted")
            )
        )
        == 1
    )
    assert "infer_budget=1/1" in joined
    assert "infer_status=session_budget_exhausted" in joined
    assert "503" in joined
    assert "Interactive summary:" in joined
