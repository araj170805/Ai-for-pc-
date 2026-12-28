"""Integration tests for the unified --interactive CLI runner and safety confirmations."""

from __future__ import annotations

import asyncio
from typing import Any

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


def _make_static_mss_factory() -> Any:
    import numpy as np

    class _StaticMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 640, "height": 360},
                {"left": 0, "top": 0, "width": 640, "height": 360},
            ]

        def grab(self, monitor: dict[str, int]) -> Any:
            arr = np.full((monitor["height"], monitor["width"], 4), 90, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    return _StaticMSS


def _safe_privacy_gate(settings: AppSettings) -> PrivacyGate:
    return PrivacyGate(
        settings=settings,
        window_inspector=lambda: ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="Untitled - Notepad",
        ),
    )


def _leaked_orchestrator_tasks(baseline: set[asyncio.Task[Any]]) -> list[str]:
    remaining = [
        t.get_name()
        for t in asyncio.all_tasks()
        if t not in baseline
        and not t.done()
        and t.get_name().startswith(("loop-", "infer-", "interactive-"))
    ]
    return remaining


async def test_interactive_instruction_with_duration_runs_inference_and_exits_early() -> None:
    """Instruction + duration runs Gemini once, completes dry-run, and exits before timeout."""
    import json
    import time

    sdk_calls = 0
    gui_called = False

    def _forbidden_gui() -> Any:
        nonlocal gui_called
        gui_called = True
        raise AssertionError("Dry-run must not invoke desktop GUI backend.")

    class _MockTypeSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_calls
            del kwargs
            sdk_calls += 1
            payload = {
                "status": "ready",
                "explanation": "Type requested text.",
                "commands": [
                    {
                        "action": "type",
                        "text": "SKY PILOT DRY RUN.",
                        "confidence": 0.99,
                        "reasoning_summary": "Type dry-run text",
                    }
                ],
            }
            return type("_Resp", (), {"text": json.dumps(payload)})()

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaDurationInstructionTest12345",
        gemini_model="gemini-3.5-flash-lite",
        ai_max_calls_per_session=50,
        ai_min_request_interval_seconds=0.0,
    )
    prompts = iter(["y", "y", "y"])
    outputs: list[str] = []
    baseline_tasks = set(asyncio.all_tasks())
    started = time.perf_counter()

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=30.0,
        instruction="Open Notepad and type exactly: SKY PILOT DRY RUN.",
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_MockTypeSDK,
        pyautogui_factory=_forbidden_gui,
        privacy_gate=_safe_privacy_gate(settings),
        monitor_discovery=_safe_topology_discovery(),
    )
    elapsed = time.perf_counter() - started

    assert code == 0
    assert sdk_calls == 1
    assert gui_called is False
    assert elapsed < 5.0
    joined = "\n".join(outputs)
    assert "[INFER] batch intent_v=1 status=ready commands=1" in joined
    assert "[EXECUTE] executed=0, dry_run=1" in joined
    assert "intent_v=1" in joined
    assert "infer_budget=1/50" in joined
    assert "last_infer=ready" in joined
    assert _leaked_orchestrator_tasks(baseline_tasks) == []


async def test_interactive_instruction_short_duration_cancels_slow_inference_cleanly() -> None:
    """Short duration cleanly cancels slow in-flight Gemini inference with zero leaked tasks."""
    import time

    sdk_entered = 0
    sdk_cancelled = False

    class _SlowSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_entered, sdk_cancelled
            del kwargs
            sdk_entered += 1
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                sdk_cancelled = True
                raise
            raise AssertionError("Should have been cancelled on duration expiry.")

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaSlowInferCancelTest1234567",
        gemini_model="gemini-3.5-flash-lite",
        ai_request_timeout_seconds=15.0,
        ai_min_request_interval_seconds=0.0,
    )
    prompts = iter(["y", "y"])
    outputs: list[str] = []
    baseline_tasks = set(asyncio.all_tasks())
    started = time.perf_counter()

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=0.15,
        instruction="Type something slow",
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_SlowSDK,
        privacy_gate=_safe_privacy_gate(settings),
        monitor_discovery=_safe_topology_discovery(),
    )
    elapsed = time.perf_counter() - started

    assert code == 0
    assert sdk_entered == 1
    assert sdk_cancelled is True
    assert elapsed < 1.5
    joined = "\n".join(outputs)
    assert "state=stopped" in joined
    assert "intent_v=1" in joined
    assert _leaked_orchestrator_tasks(baseline_tasks) == []


async def test_interactive_instruction_without_duration_respects_configured_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instruction without duration uses a timeout derived from ai_request_timeout_seconds."""
    import json

    observed_timeouts: list[float | None] = []
    real_wait = asyncio.wait

    async def _recording_wait(aws: Any, *args: Any, **kwargs: Any) -> Any:
        task_names = {t.get_name() for t in aws if hasattr(t, "get_name")}
        if "interactive-wait-done" in task_names:
            observed_timeouts.append(kwargs.get("timeout"))
        return await real_wait(aws, *args, **kwargs)

    monkeypatch.setattr(cli_main.asyncio, "wait", _recording_wait)

    class _NoOpSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            payload = {
                "status": "no_op",
                "explanation": "Already satisfied.",
                "commands": [],
            }
            return type("_Resp", (), {"text": json.dumps(payload)})()

        def close(self) -> None:
            return None

    # First check: configured 15.0s request timeout yields >10.0s completion wait bound.
    settings_default = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaTimeoutDerivedTest12345678",
        gemini_model="gemini-3.5-flash-lite",
        ai_request_timeout_seconds=15.0,
        ai_min_request_interval_seconds=0.0,
    )
    prompts1 = iter(["y", "y"])
    outputs1: list[str] = []
    code1 = await cli_main.run_interactive_session(
        settings_default,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=None,
        instruction="Verify Notepad state",
        input_fn=lambda _: next(prompts1),
        output_fn=outputs1.append,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_NoOpSDK,
        privacy_gate=_safe_privacy_gate(settings_default),
        monitor_discovery=_safe_topology_discovery(),
    )
    assert code1 == 0
    assert len(observed_timeouts) == 1
    assert observed_timeouts[0] is not None
    assert observed_timeouts[0] > 15.0
    assert "infer_budget=1/50" in "\n".join(outputs1)

    # Second check: short ai_request_timeout_seconds actually bounds a slow/failing inference.
    observed_timeouts.clear()

    class _AlwaysSlowSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            await asyncio.sleep(2.0)
            return None

        def close(self) -> None:
            return None

    settings_short = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaTimeoutShortTest1234567890",
        gemini_model="gemini-3.5-flash-lite",
        ai_request_timeout_seconds=0.15,
        ai_max_retries=0,
        ai_min_request_interval_seconds=0.0,
    )
    prompts2 = iter(["y", "y"])
    outputs2: list[str] = []
    code2 = await cli_main.run_interactive_session(
        settings_short,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=None,
        instruction="Slow request test",
        input_fn=lambda _: next(prompts2),
        output_fn=outputs2.append,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_AlwaysSlowSDK,
        privacy_gate=_safe_privacy_gate(settings_short),
        monitor_discovery=_safe_topology_discovery(),
    )
    assert code2 == 0
    assert len(observed_timeouts) == 1
    assert observed_timeouts[0] == pytest.approx(0.65)
    assert "failure_reason=" in "\n".join(outputs2)


async def test_interactive_instruction_with_duration_privacy_gate_blocks_inference() -> None:
    """PrivacyGate block with instruction + duration skips Gemini and stops on duration."""
    import time

    sdk_called = False

    class _ForbiddenSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal sdk_called
            del kwargs
            sdk_called = True
            raise AssertionError("Gemini must not be called when PrivacyGate blocks frames.")

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaPrivacyBlockTest1234567890",
        gemini_model="gemini-3.5-flash-lite",
        privacy_gate_enabled=True,
        privacy_fail_closed=True,
    )
    prompts = iter(["y", "y"])
    outputs: list[str] = []
    started = time.perf_counter()

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=0.25,
        instruction="Type secret",
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_ForbiddenSDK,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="keepassxc.exe",
                title="Vault - Password Manager",
            ),
        ),
        monitor_discovery=_safe_topology_discovery(),
    )
    elapsed = time.perf_counter() - started

    assert code == 0
    assert sdk_called is False
    assert elapsed < 1.5
    joined = "\n".join(outputs)
    assert "[PRIVACY] Paused frame inference" in joined
    assert "infer_budget=0/50" in joined
    assert "state=stopped" in joined


async def test_interactive_instruction_edge_cases_and_invalid_duration() -> None:
    """Covers no-instruction + duration, instruction + AI disabled, and invalid durations."""
    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaEdgeCasesTest1234567890123",
        gemini_model="gemini-3.5-flash-lite",
    )

    for bad_duration in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ConfigurationError):
            await cli_main.run_interactive_session(
                settings,
                duration_seconds=bad_duration,
                input_fn=lambda _: "n",
                output_fn=lambda _: None,
            )

    # Case 1: Instruction omitted + duration provided (no Gemini call, stops cleanly).
    outputs_no_instr: list[str] = []
    prompts_no_instr = iter(["y"])
    code_no_instr = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=False,
        duration_seconds=0.1,
        instruction=None,
        input_fn=lambda _: next(prompts_no_instr),
        output_fn=outputs_no_instr.append,
        mss_factory=_make_static_mss_factory(),
        privacy_gate=_safe_privacy_gate(settings),
        monitor_discovery=_safe_topology_discovery(),
    )
    assert code_no_instr == 0
    assert "intent_v=0" in "\n".join(outputs_no_instr)

    # Case 2: Instruction provided + AI disabled (both with and without duration).
    for dur in (None, 0.1):
        outputs_no_ai: list[str] = []
        prompts_no_ai = iter(["y"])
        code_no_ai = await cli_main.run_interactive_session(
            settings,
            enable_screen=True,
            enable_ai=False,
            duration_seconds=dur,
            instruction="Type disabled test",
            input_fn=lambda _, p=prompts_no_ai: next(p),
            output_fn=outputs_no_ai.append,
            mss_factory=_make_static_mss_factory(),
            privacy_gate=_safe_privacy_gate(settings),
            monitor_discovery=_safe_topology_discovery(),
        )
        assert code_no_ai == 0
        joined = "\n".join(outputs_no_ai)
        assert "intent_v=1" in joined
        assert "infer_budget=0/50" in joined
        assert "infer_status=idle" in joined


async def test_interactive_instruction_emergency_stop_and_cancellation_during_wait() -> None:
    """Emergency stop and task cancellation abort active wait cleanly without task leaks."""

    from app.execution.emergency import EmergencyStopController

    class _HangingSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            await asyncio.sleep(10.0)
            return None

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaEmergencyCancelWaitTest1234",
        gemini_model="gemini-3.5-flash-lite",
        ai_min_request_interval_seconds=0.0,
    )

    # 1) Emergency stop during wait wakes wait immediately.
    em_ctrl = EmergencyStopController()
    outputs_em: list[str] = []
    prompts_em = iter(["y", "y"])
    baseline_tasks = set(asyncio.all_tasks())

    async def _trigger_em() -> None:
        await asyncio.sleep(0.12)
        em_ctrl.trigger_sync("hotkey:ctrl+alt+shift+escape")

    trigger_task = asyncio.create_task(_trigger_em())
    code_em = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        dry_run=True,
        duration_seconds=10.0,
        instruction="Wait then stop",
        input_fn=lambda _: next(prompts_em),
        output_fn=outputs_em.append,
        emergency_controller=em_ctrl,
        mss_factory=_make_static_mss_factory(),
        gemini_client_factory=_HangingSDK,
        privacy_gate=_safe_privacy_gate(settings),
        monitor_discovery=_safe_topology_discovery(),
    )
    await trigger_task
    assert code_em == 0
    joined_em = "\n".join(outputs_em)
    assert "emergency_stopped=True" in joined_em
    assert "state=emergency_stopped" in joined_em
    assert _leaked_orchestrator_tasks(baseline_tasks) == []

    # 2) Outer cancellation (e.g., Ctrl+C / SIGINT) during wait cleans up all loops & tasks.
    outputs_cancel: list[str] = []
    prompts_cancel = iter(["y", "y"])
    session_task = asyncio.create_task(
        cli_main.run_interactive_session(
            settings,
            enable_screen=True,
            enable_ai=True,
            dry_run=True,
            duration_seconds=10.0,
            instruction="Cancel mid wait",
            input_fn=lambda _: next(prompts_cancel),
            output_fn=outputs_cancel.append,
            mss_factory=_make_static_mss_factory(),
            gemini_client_factory=_HangingSDK,
            privacy_gate=_safe_privacy_gate(settings),
            monitor_discovery=_safe_topology_discovery(),
        )
    )
    await asyncio.sleep(0.12)
    session_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await session_task
    assert _leaked_orchestrator_tasks(baseline_tasks) == []


def test_interactive_cli_zero_duration_returns_error_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects non-positive interactive durations cleanly before loop startup."""
    code = cli_main.main(["--interactive", "--duration", "0"])
    assert code == 2
    assert "duration_seconds" in capsys.readouterr().err


async def test_interactive_simultaneous_completion_and_duration_expiry() -> None:
    """Near-simultaneous completion event and duration expiry finish cleanly."""
    import json

    class _NearBoundarySDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            await asyncio.sleep(0.08)
            payload = {
                "status": "no_op",
                "explanation": "Completed right at boundary.",
                "commands": [],
            }
            return type("_Resp", (), {"text": json.dumps(payload)})()

        def close(self) -> None:
            return None

    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaBoundaryTimingTest12345678",
        gemini_model="gemini-3.5-flash-lite",
        ai_min_request_interval_seconds=0.0,
    )
    baseline_tasks = set(asyncio.all_tasks())
    for _ in range(3):
        prompts = iter(["y", "y"])
        outputs: list[str] = []
        code = await cli_main.run_interactive_session(
            settings,
            enable_screen=True,
            enable_ai=True,
            dry_run=True,
            duration_seconds=0.10,
            instruction="Boundary timing check",
            input_fn=lambda _, p=prompts: next(p),
            output_fn=outputs.append,
            mss_factory=_make_static_mss_factory(),
            gemini_client_factory=_NearBoundarySDK,
            privacy_gate=_safe_privacy_gate(settings),
            monitor_discovery=_safe_topology_discovery(),
        )
        assert code == 0
        assert "state=stopped" in "\n".join(outputs)
        assert "uncertain_worker=False" in "\n".join(outputs)
        assert _leaked_orchestrator_tasks(baseline_tasks) == []


async def test_interactive_inference_explanation_output_and_audit_by_status(
    tmp_path: Any,
) -> None:
    """Interactive output prints redacted explanation for non-ready/0-cmd, concise on ready."""
    import json
    from dataclasses import dataclass

    from app.monitoring.logger import REDACTED_PLACEHOLDER

    secret_key = "AIzaInteractiveObservabilityKey12345"

    @dataclass
    class _Usage:
        prompt_token_count: int
        candidates_token_count: int
        total_token_count: int

    cases = [
        (
            "blocked",
            f"Target app not visible; password=TopSecret99 key={secret_key}",
            [],
            True,
        ),
        (
            "needs_clarification",
            "Multiple windows visible; clarify target application.",
            [],
            True,
        ),
        (
            "no_op",
            "Requested text is already visible.",
            [],
            True,
        ),
        (
            "ready",
            "Internal ready reasoning should stay concise in console output.",
            [
                {
                    "action": "type",
                    "text": "HELLO",
                    "confidence": 0.98,
                    "reasoning_summary": "Type test",
                }
            ],
            False,
        ),
        (
            "no_op",
            " ",
            [],
            False,
        ),
    ]

    for idx, (status_str, explanation_text, commands_list, expect_expl_line) in enumerate(cases):
        audit_file = tmp_path / f"audit_case_{idx}.jsonl"

        class _CaseSDK:
            def __init__(
                self,
                api_key: str,
                timeout_seconds: float,
                st: str = status_str,
                expl: str = explanation_text,
                cmds: list[dict[str, Any]] = commands_list,
                ptok: int = 200 + idx,
                ttok: int = 215 + idx,
            ) -> None:
                del api_key, timeout_seconds
                self._st = st
                self._expl = expl
                self._cmds = cmds
                self._ptok = ptok
                self._ttok = ttok
                self.aio = type("_Aio", (), {"models": self})()

            async def generate_content(self, **kwargs: Any) -> Any:
                del kwargs
                # Construct raw text payload; for whitespace explanation check empty-safe path.
                payload = {
                    "status": self._st,
                    "explanation": self._expl,
                    "commands": self._cmds,
                }
                usage = _Usage(self._ptok, 15, self._ttok)
                return type("_Resp", (), {"text": json.dumps(payload), "usage_metadata": usage})()

            def close(self) -> None:
                return None

        settings = AppSettings(
            _env_file=None,
            gemini_api_key=secret_key,
            gemini_model="gemini-obs-cli-test",
            ai_min_request_interval_seconds=0.0,
            audit_logging_enabled=True,
            audit_log_path=str(audit_file),
        )
        prompts = iter(["y", "y", "y"])
        outputs: list[str] = []

        code = await cli_main.run_interactive_session(
            settings,
            enable_screen=True,
            enable_ai=True,
            dry_run=True,
            duration_seconds=5.0,
            instruction="Test observability",
            input_fn=lambda _, p=prompts: next(p),
            output_fn=outputs.append,
            mss_factory=_make_static_mss_factory(),
            gemini_client_factory=_CaseSDK,
            privacy_gate=_safe_privacy_gate(settings),
            monitor_discovery=_safe_topology_discovery(),
        )
        assert code == 0

        joined = "\n".join(outputs)
        assert f"status={status_str} commands={len(commands_list)}" in joined
        assert secret_key not in joined
        assert "TopSecret99" not in joined

        expl_lines = [line for line in outputs if line.startswith("[INFER] explanation=")]
        if expect_expl_line:
            assert len(expl_lines) == 1
            if status_str == "blocked":
                assert REDACTED_PLACEHOLDER in expl_lines[0]
        else:
            assert expl_lines == []

        audit_records = [
            json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
        ]
        infer_recs = [r for r in audit_records if r["event_type"] == "inference_completed"]
        assert len(infer_recs) == 1
        rec = infer_recs[0]
        assert rec["session_id"]
        assert rec["intent_version"] == 1
        assert rec["details"]["status"] == status_str
        assert rec["details"]["command_count"] == len(commands_list)
        assert rec["details"]["prompt_tokens"] == 200 + idx
        assert rec["details"]["output_tokens"] == 15
        assert rec["details"]["total_tokens"] == 215 + idx
        assert secret_key not in json.dumps(rec)
        assert "TopSecret99" not in json.dumps(rec)


async def test_interactive_upfront_batch_approval_and_content_verified_outcome(
    tmp_path: Any,
) -> None:
    """Interactive click+type prompts all approvals first, preserves focus, verifies text."""
    import json

    import numpy as np
    from app.perception.privacy import WindowTextObservation

    visual_state = {"clicked": False, "typed": False}
    action_order: list[str] = []

    class _DynamicBatchMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
            ]

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            val = 230 if visual_state["typed"] else (120 if visual_state["clicked"] else 40)
            arr = np.full((monitor["height"], monitor["width"], 4), val, dtype=np.uint8)
            arr[:, :, 3] = 255
            return arr

        def close(self) -> None:
            return None

    class _BatchGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            del button
            action_order.append(f"dispatch:click:{x},{y}")
            visual_state["clicked"] = True

        def write(self, text: str) -> None:
            action_order.append("dispatch:type")
            visual_state["typed"] = True

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    class _TwoStepSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            payload = {
                "status": "ready",
                "explanation": "Click Notepad and type text.",
                "commands": [
                    {
                        "action": "click",
                        "coordinates": {"x": 800, "y": 250},
                        "reasoning_summary": "Focus Notepad",
                    },
                    {
                        "action": "type",
                        "text": "SKY PILOT VERIFIED",
                        "reasoning_summary": "Type test phrase",
                    },
                ],
            }
            return type("_Resp", (), {"text": json.dumps(payload)})()

        def close(self) -> None:
            return None

    audit_file = tmp_path / "interactive_batch_verify.jsonl"
    settings = AppSettings(
        _env_file=None,
        gemini_api_key="AIzaBatchInteractiveTest12345678",
        gemini_model="gemini-3.5-flash-lite",
        ai_min_request_interval_seconds=0.0,
        screen_capture_fps=30,
        screen_change_threshold=1.0,
        require_action_confirmation=True,
        audit_logging_enabled=True,
        audit_log_path=str(audit_file),
    )
    answers = iter(["y", "y", "ENABLE EXECUTION", "y", "y"])
    outputs: list[str] = []

    def _recording_input(prompt: str) -> str:
        if "Approve executing this action" in prompt:
            action_order.append("confirm_prompt")
        return next(answers)

    mon_125 = MonitorGeometry(
        index=1,
        left=0,
        top=0,
        width=1920,
        height=1080,
        dpi_scale=1.25,
        logical_width=1536,
        logical_height=864,
        dpi_x=120,
        dpi_y=120,
        is_primary=True,
    )
    topo_125 = WindowsMonitorDiscovery(
        probe_fn=lambda: build_topology_snapshot([mon_125], process_dpi_awareness=1)
    )

    code = await cli_main.run_interactive_session(
        settings,
        enable_screen=True,
        enable_ai=True,
        enable_execution=True,
        duration_seconds=10.0,
        instruction="Click Notepad and type SKY PILOT VERIFIED",
        input_fn=_recording_input,
        output_fn=outputs.append,
        mss_factory=_DynamicBatchMSS,
        gemini_client_factory=_TwoStepSDK,
        pyautogui_factory=lambda: _BatchGui(),
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                hwnd=777,
                pid=888,
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
        monitor_discovery=topo_125,
        text_inspector=lambda: WindowTextObservation(
            available=True,
            text="SKY PILOT VERIFIED" if visual_state["typed"] else "",
            hwnd=777,
            control_class="Edit",
            reason="win32_control_text",
        ),
    )
    assert code == 0
    # Both confirmation prompts happened strictly BEFORE click and type dispatched!
    assert action_order[:2] == ["confirm_prompt", "confirm_prompt"]
    # Gemini returned (800, 250) in 1280x720 attached image space -> 1200x375 on 1920x1080 monitor.
    assert action_order[2] == "dispatch:click:1200,375"
    assert action_order[3] == "dispatch:type"

    joined = "\n".join(outputs)
    assert "[PROPOSED BATCH]" in joined
    assert "[EXECUTE] executed=2, dry_run=0, rejected=0" in joined
    assert "status=CONTENT_VERIFIED" in joined
    assert "verify_status=CONTENT_VERIFIED" in joined
    assert "outcome_verified=True" in joined
    assert "SKY PILOT VERIFIED" not in audit_file.read_text(encoding="utf-8")
