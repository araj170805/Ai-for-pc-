"""Phase H1 offline four-loop integration matrix covering faults, queues, privacy, and stop."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.core.config import ActionType, AppSettings
from app.core.events import ChangeLevel, InferenceRequest, ScreenFrame
from app.core.orchestrator import Orchestrator
from app.core.state import AgentLifecycleState
from app.execution.controller import ExecutionController
from app.execution.emergency import EmergencyStopController
from app.intelligence.commands import CommandBatch, ComputerCommand, Coordinates
from app.intelligence.gemini import GeminiClient
from app.monitoring.logger import SecretRedactingFilter
from app.monitoring.metrics import MetricsCollector
from app.perception.audio import (
    AudioDeviceError,
    AudioFrame,
    AudioFrameBuffer,
    AudioObserver,
    SpeechTranscriber,
)
from app.perception.privacy import ForegroundWindowInfo, PrivacyGate
from app.perception.screen import ScreenObserver
from app.perception.vad import VoiceActivityDetector


class _FixedSafeMSS:
    def __init__(self, *, fail_times: int = 0, dynamic: bool = False) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]
        self._fail_times = fail_times
        self._dynamic = dynamic
        self._calls = 0

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self._calls += 1
        if self._calls <= self._fail_times:
            raise RuntimeError("transient GDI error")
        shade = 120 + (self._calls * 20) % 80 if self._dynamic else 180
        arr = np.full((monitor["height"], monitor["width"], 4), shade, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr

    def close(self) -> None:
        return None


class _ScriptedAudioStream:
    def __init__(self, *, callback: Any, blocks: list[np.ndarray]) -> None:
        self._callback = callback
        self._blocks = blocks

    def start(self) -> None:
        for block in self._blocks:
            self._callback(block, block.shape[0], None, None)

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


@dataclass
class _WSeg:
    text: str
    avg_logprob: float = -0.1
    no_speech_prob: float = 0.01


@dataclass
class _WInfo:
    language: str = "en"


@dataclass
class _FakeUsage:
    prompt_token_count: int = 80
    candidates_token_count: int = 20
    total_token_count: int = 100


@pytest.mark.integration
async def test_h1_four_loop_with_confirmation_gate_timestamps_and_zero_leaks(
    caplog: Any,
) -> None:
    """Verify OBSERVE+LISTEN+INFER+EXECUTE, confirmation gating, timestamps, and cleanup."""
    secret = "AIzaSyH1SecretTokenMustNotLeak123456"
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key=secret,
        gemini_model="gemini-h1-mock",
        ai_min_request_interval_seconds=0.0,
        audio_enabled=True,
        audio_block_duration_ms=50,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=100,
        vad_silence_duration_ms=100,
        execution_enabled=True,
        require_action_confirmation=True,
        execution_pause_seconds=0.0,
        screen_capture_fps=20,
    )
    baseline_threads = threading.active_count()
    recorded_actions: list[tuple[Any, ...]] = []

    class _MockGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            recorded_actions.append(("click", x, y, button))

        def write(self, text: str) -> None:
            recorded_actions.append(("write", text))

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    observed_contexts: list[str] = []

    class _MockModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            observed_contexts.append(str(kwargs.get("contents", ["", ""])[1]))
            payload = {
                "status": "ready",
                "explanation": "Click Notepad and type greeting.",
                "commands": [
                    {
                        "action": "click",
                        "coordinates": {"x": 200, "y": 150},
                        "reasoning_summary": f"Focus Notepad ({secret})",
                    },
                    {
                        "action": "type",
                        "text": "Hello from SkyPilot AI",
                        "reasoning_summary": "Type greeting",
                    },
                ],
            }
            return type(
                "_Resp",
                (),
                {"text": json.dumps(payload), "parsed": None, "usage_metadata": _FakeUsage()},
            )()

    class _MockSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": _MockModels()})()

        def close(self) -> None:
            return None

    confirmed_commands: list[tuple[str, int, float]] = []

    async def _approve_all(cmd: ComputerCommand) -> bool:
        confirmed_commands.append((cmd.action.value, cmd.intent_version, cmd.created_at_monotonic))
        return True

    silence = np.zeros((800, 1), dtype=np.float32)
    speech = np.full((800, 1), 0.7, dtype=np.float32)
    blocks = [speech, speech, silence, silence]

    logger = logging.getLogger("test.h1.pipeline")
    logger.addFilter(SecretRedactingFilter(settings.secret_values()))
    caplog.set_level(logging.INFO)

    orchestrator = Orchestrator(
        settings=settings,
        logger=logger,
        confirmation_handler=_approve_all,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Untitled - Notepad",
            ),
        ),
    )
    orchestrator.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orchestrator.metrics,
        frame_buffer=orchestrator.frame_buffer,
        mss_factory=_FixedSafeMSS,
        privacy_gate=orchestrator.privacy_gate,
    )
    orchestrator.audio_observer = AudioObserver(
        settings=settings,
        intent_manager=orchestrator.intent_manager,
        event_bus=orchestrator.event_bus,
        metrics=orchestrator.metrics,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.95 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM",
                (),
                {
                    "transcribe": lambda self, audio, **kw: (
                        [_WSeg("Type Hello from SkyPilot AI")],
                        _WInfo(),
                    )
                },
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _ScriptedAudioStream(callback=kw["callback"], blocks=blocks),
        allow_activation=True,
    )
    orchestrator.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orchestrator.budget_limiter,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        logger=logger,
        client_factory=_MockSDK,
        privacy_gate=orchestrator.privacy_gate,
    )
    orchestrator.execution_controller = ExecutionController(
        settings=settings,
        intent_manager=orchestrator.intent_manager,
        metrics=orchestrator.metrics,
        logger=logger,
        confirmation_handler=_approve_all,
        backend_factory=lambda: _MockGui(),
    )
    orchestrator.mouse_executor = orchestrator.execution_controller.mouse_executor
    orchestrator.keyboard_executor = orchestrator.execution_controller.keyboard_executor

    run_task = asyncio.create_task(orchestrator.run(duration_seconds=1.0))
    for _ in range(50):
        if len(recorded_actions) >= 2:
            break
        await asyncio.sleep(0.02)
    orchestrator.request_shutdown("h1_test_complete")
    await run_task

    assert len(observed_contexts) == 1
    assert "Type Hello from SkyPilot AI" in observed_contexts[0]
    assert "640x360" in observed_contexts[0]
    assert [(a, v) for a, v, _ in confirmed_commands] == [("click", 1), ("type", 1)]
    assert confirmed_commands[0][2] <= confirmed_commands[1][2]
    assert recorded_actions == [("click", 200, 150, "left"), ("write", "Hello from SkyPilot AI")]
    assert secret not in caplog.text
    assert orchestrator.state.lifecycle_state == AgentLifecycleState.STOPPED

    current = asyncio.current_task()
    leaked_tasks = [
        t
        for t in asyncio.all_tasks()
        if t is not current
        and not t.done()
        and t.get_name().startswith(("loop-", "infer-", "wait-"))
    ]
    assert leaked_tasks == []
    assert threading.active_count() <= baseline_threads + 1


@pytest.mark.integration
async def test_h1_confirmation_rejection_blocks_unapproved_commands(
    sample_png_bytes: bytes,
) -> None:
    """Denied confirmation must reject commands cleanly without calling PyAutoGUI."""
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=True,
    )
    gui_calls: list[str] = []

    class _NeverGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, **kw: Any) -> None:
            gui_calls.append("click")

    metrics = MetricsCollector(enabled=True)
    ctrl = ExecutionController(
        settings=settings,
        metrics=metrics,
        confirmation_handler=lambda _cmd: False,
        backend_factory=lambda: _NeverGui(),
    )
    orch = Orchestrator(
        settings=settings,
        metrics=metrics,
        execution_controller=ctrl,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True, process_name="notepad.exe", title="Notepad"
            ),
        ),
    )
    await orch.start()
    try:
        await orch.state.set_screen_dimensions(1920, 1080)
        intent = await orch.submit_instruction("Click somewhere")
        orch.batch_queue.put(
            CommandBatch(
                intent_version=intent.version,
                commands=[
                    ComputerCommand(
                        action=ActionType.CLICK,
                        coordinates=Coordinates(x=100, y=100),
                        reasoning_summary="Should be denied by operator",
                        intent_version=intent.version,
                    )
                ],
            )
        )
        await asyncio.sleep(0.08)
        assert gui_calls == []
        assert orch.metrics.get_counter("actions_rejected") >= 1
    finally:
        await orch.stop()


@pytest.mark.integration
async def test_h1_bounded_queues_under_saturation(sample_png_bytes: bytes) -> None:
    """All buffers/queues enforce strict capacity limits under rapid saturation."""
    settings = AppSettings(_env_file=None, audio_queue_size=4)
    orch = Orchestrator(settings=settings, enable_screen_loop=False)

    # 1. LatestFrameBuffer cap=1
    for fid in range(1, 21):
        frame = ScreenFrame(
            frame_id=fid,
            captured_at_monotonic=time.perf_counter(),
            captured_at_ns=time.perf_counter_ns(),
            width=640,
            height=360,
            monitor_index=1,
            change_score=50.0,
            image_hash=f"h-{fid}",
            image_bytes=sample_png_bytes,
            change_level=ChangeLevel.SIGNIFICANT,
        )
        orch.frame_buffer.put(frame)
    assert orch.frame_buffer.dropped_frames == 19
    latest = await orch.frame_buffer.get_latest(timeout=0.1)
    assert latest is not None and latest.frame_id == 20

    # 2. AudioFrameBuffer cap=4
    abuf = AudioFrameBuffer(maxsize=4)
    for idx in range(1, 15):
        abuf.push_threadsafe(
            AudioFrame(
                frame_id=idx,
                samples=np.zeros((512,), dtype=np.float32),
                sample_rate=16000,
                channels=1,
                captured_at_ns=idx,
                captured_at_monotonic=float(idx),
            )
        )
    assert abuf.qsize() == 4
    assert abuf.dropped_blocks == 10

    # 3. LatestInferenceQueue cap=1 preserves user_instruction priority
    orch.inference_queue.put(InferenceRequest(intent_version=1, reason="user_instruction"))
    orch.inference_queue.put(InferenceRequest(intent_version=1, reason="screen_updated"))
    req = await orch.inference_queue.get()
    assert req is not None and req.reason == "user_instruction"
    assert orch.inference_queue.qsize() == 0

    # 4. BoundedBatchQueue cap=4
    for i in range(1, 9):
        orch.batch_queue.put(CommandBatch(intent_version=i, commands=[]))
    assert orch.batch_queue.qsize() == 4
    assert orch.batch_queue.dropped_batches == 4

    # 5. AsyncEventBus cap=64
    from app.core.events import AgentEvent, LoopName

    for i in range(80):
        orch.event_bus.publish(
            AgentEvent(loop=LoopName.OBSERVE, event_type="tick", payload={"i": i})
        )
    assert orch.event_bus.qsize() == 64
    assert orch.event_bus.dropped_events == 16


@pytest.mark.integration
async def test_h1_fault_isolation_mic_unavailable_gemini_timeout_and_app_switching(
    sample_png_bytes: bytes,
) -> None:
    """Verify mic missing, Gemini timeout, screen errors, and app switching stay isolated."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyH1FaultIsolation1234567890",
        gemini_model="gemini-h1-mock",
        ai_min_request_interval_seconds=0.0,
        ai_request_timeout_seconds=0.2,
        ai_max_retries=0,
        audio_enabled=True,
        screen_capture_fps=25,
    )

    class _NoMicSoundDevice:
        default = type("_D", (), {"device": (-1, -1)})()

        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            return []

    fg_box = {
        "info": ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="Notepad",
        )
    }

    gemini_mode = {"mode": "timeout"}

    class _TimeoutThenOkSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": self})()

        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            if gemini_mode["mode"] == "timeout":
                raise TimeoutError("simulated Gemini request timeout")
            return type(
                "_Resp",
                (),
                {
                    "text": json.dumps(
                        {
                            "status": "ready",
                            "explanation": "No-op ready",
                            "commands": [],
                        }
                    ),
                    "parsed": None,
                    "usage_metadata": _FakeUsage(),
                },
            )()

        def close(self) -> None:
            return None

    gate = PrivacyGate(settings=settings, window_inspector=lambda: fg_box["info"])
    flaky_mss = _FixedSafeMSS(fail_times=1, dynamic=True)

    orch = Orchestrator(
        settings=settings,
        privacy_gate=gate,
        enable_screen_loop=True,
    )
    orch.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orch.metrics,
        frame_buffer=orch.frame_buffer,
        mss_factory=lambda: flaky_mss,
        privacy_gate=gate,
    )
    # Missing microphone on initialization must fail LISTEN safely without crashing peer loops.
    orch.audio_observer = AudioObserver(
        settings=settings,
        intent_manager=orch.intent_manager,
        sounddevice_module=_NoMicSoundDevice,
        allow_activation=True,
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=_TimeoutThenOkSDK,
        privacy_gate=gate,
    )

    with pytest.raises(AudioDeviceError):
        await orch.audio_observer.initialize()

    await orch.start()
    try:
        # 1. Screen recovers from initial failure + Gemini times out safely -> loops stay alive
        await asyncio.sleep(0.15)
        await orch.submit_instruction("Inspect Notepad", source="cli")
        await asyncio.sleep(0.25)
        assert orch.is_running is True
        assert orch.metrics.get_counter("loop_failures") >= 2

        # 2. Switch to sensitive password manager -> PrivacyGate pauses & clears latest frame
        gemini_mode["mode"] = "ok"
        fg_box["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="1password.exe",
            title="Vault - Secrets",
        )
        await asyncio.sleep(0.15)
        assert orch.metrics.get_counter("privacy_frames_blocked") >= 1
        assert orch.state.latest_screen_frame is None

        # 3. Switch back to Notepad -> inference resumes cleanly
        fg_box["info"] = ForegroundWindowInfo(
            is_available=True,
            process_name="notepad.exe",
            title="Notepad",
        )
        await asyncio.sleep(0.25)
        assert orch.metrics.get_counter("ai_responses_succeeded") >= 1
    finally:
        await orch.stop()


@pytest.mark.integration
async def test_h1_emergency_stop_and_in_flight_cancellation_block_execution() -> None:
    """Emergency stop and in-flight cancellation must release inputs and block follow-ups."""
    settings = AppSettings(
        _env_file=None,
        execution_enabled=True,
        require_action_confirmation=False,
        execution_pause_seconds=0.0,
    )
    events: list[str] = []

    class _SlowGui:
        FAILSAFE = True
        PAUSE = 0.0

        def click(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
            events.append(f"click:{x},{y}")
            time.sleep(0.2)

        def mouseUp(self, button: str = "left") -> None:
            events.append(f"mouseUp:{button}")

        def keyUp(self, key: str) -> None:
            events.append(f"keyUp:{key}")

    emg = EmergencyStopController()
    ctrl = ExecutionController(
        settings=settings,
        emergency_controller=emg,
        backend_factory=lambda: _SlowGui(),
    )
    orch = Orchestrator(
        settings=settings,
        execution_controller=ctrl,
        emergency_controller=emg,
        enable_screen_loop=False,
    )
    await orch.start()
    await orch.state.set_screen_dimensions(1920, 1080)
    intent = await orch.submit_instruction("Click slowly", source="cli")
    orch.batch_queue.put(
        CommandBatch(
            intent_version=intent.version,
            commands=[
                ComputerCommand(
                    action=ActionType.CLICK,
                    coordinates=Coordinates(x=50, y=50),
                    reasoning_summary="Slow click",
                    intent_version=intent.version,
                )
            ],
        )
    )
    await asyncio.sleep(0.06)
    await orch.emergency_stop("h1_panic")
    assert orch.state.lifecycle_state == AgentLifecycleState.EMERGENCY_STOPPED
    assert "mouseUp:left" in events

    with pytest.raises(RuntimeError, match="emergency stop"):
        await orch.start()


@pytest.mark.integration
async def test_h1_stop_audio_capture_flushes_end_of_window_speech_into_infer_and_execute() -> None:
    """Reproduce H2 end-of-window speech: 9 speech blocks without 600ms silence still run E2E."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyH2RegressionFlushTest1234567890",
        gemini_model="gemini-h2-mock",
        ai_min_request_interval_seconds=0.0,
        ai_max_calls_per_session=1,
        audio_enabled=True,
        audio_block_duration_ms=32,
        vad_pre_roll_ms=0,
        vad_post_roll_ms=0,
        vad_min_speech_duration_ms=250,
        vad_silence_duration_ms=600,
        execution_enabled=True,
        require_action_confirmation=True,
        execution_pause_seconds=0.0,
    )
    executed_writes: list[str] = []

    class _MockGui:
        FAILSAFE = True
        PAUSE = 0.0

        def write(self, text: str) -> None:
            executed_writes.append(text)

        def mouseUp(self, button: str = "left") -> None:
            return None

        def keyUp(self, key: str) -> None:
            return None

    class _MockModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            del kwargs
            payload = {
                "status": "ready",
                "explanation": "Type greeting into Notepad.",
                "commands": [
                    {
                        "action": "type",
                        "text": "Hello from SkyPilot AI",
                        "reasoning_summary": "Type into Notepad",
                    }
                ],
            }
            return type(
                "_Resp",
                (),
                {"text": json.dumps(payload), "parsed": None, "usage_metadata": _FakeUsage()},
            )()

    class _MockSDK:
        def __init__(self, api_key: str, timeout_seconds: float) -> None:
            del api_key, timeout_seconds
            self.aio = type("_Aio", (), {"models": _MockModels()})()

        def close(self) -> None:
            return None

    speech = np.full((512, 1), 0.7, dtype=np.float32)
    short_silence = np.zeros((512, 1), dtype=np.float32)
    # 9 speech blocks (288ms >= 250ms) + only 3 silence blocks (96ms < 600ms)
    blocks = [speech] * 9 + [short_silence] * 3

    async def _approve(cmd: ComputerCommand) -> bool:
        return cmd.action == ActionType.TYPE

    orch = Orchestrator(
        settings=settings,
        confirmation_handler=_approve,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Notepad",
            ),
        ),
    )
    orch.screen_observer = ScreenObserver(
        settings=settings,
        metrics=orch.metrics,
        frame_buffer=orch.frame_buffer,
        mss_factory=_FixedSafeMSS,
        privacy_gate=orch.privacy_gate,
    )
    orch.audio_observer = AudioObserver(
        settings=settings,
        intent_manager=orch.intent_manager,
        event_bus=orch.event_bus,
        metrics=orch.metrics,
        vad=VoiceActivityDetector(
            settings=settings,
            prob_fn=lambda a, sr: 0.71 if float(np.max(np.abs(a))) > 0.3 else 0.05,
        ),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM",
                (),
                {
                    "transcribe": lambda self, audio, **kw: (
                        [_WSeg("Type Hello from SkyPilot AI")],
                        _WInfo(),
                    )
                },
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _ScriptedAudioStream(callback=kw["callback"], blocks=blocks),
        allow_activation=True,
    )
    orch.gemini_client = GeminiClient(
        settings=settings,
        budget_limiter=orch.budget_limiter,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        client_factory=_MockSDK,
        privacy_gate=orch.privacy_gate,
    )
    orch.execution_controller = ExecutionController(
        settings=settings,
        intent_manager=orch.intent_manager,
        metrics=orch.metrics,
        confirmation_handler=_approve,
        backend_factory=lambda: _MockGui(),
    )
    orch.mouse_executor = orch.execution_controller.mouse_executor
    orch.keyboard_executor = orch.execution_controller.keyboard_executor

    await orch.start()
    try:
        # Before graceful capture stop, silence duration (96ms < 600ms) kept segment open
        await asyncio.sleep(0.08)
        has_intent = await orch.stop_audio_capture(drain_timeout_seconds=2.0)
        assert has_intent is True
        assert orch.state.intent_version == 1

        for _ in range(40):
            if executed_writes:
                break
            await asyncio.sleep(0.03)

        assert executed_writes == ["Hello from SkyPilot AI"]
        assert orch.budget_limiter.session_calls == 1
    finally:
        await orch.stop()


@pytest.mark.integration
async def test_h1_stop_audio_capture_ignores_sub_threshold_noise_without_gemini_call() -> None:
    """Short noise (<250ms) flushed on capture stop must not call Gemini or execute."""
    settings = AppSettings(
        _env_file=None,
        ai_enabled=True,
        gemini_api_key="AIzaSyH2NoiseRejectTest1234567890",
        gemini_model="gemini-h2-mock",
        audio_enabled=True,
        audio_block_duration_ms=32,
        vad_min_speech_duration_ms=250,
        vad_silence_duration_ms=600,
    )
    speech = np.full((512, 1), 0.7, dtype=np.float32)
    # 3 blocks = 96ms (< 250ms min_speech_duration_ms)
    blocks = [speech] * 3

    orch = Orchestrator(
        settings=settings,
        enable_screen_loop=False,
        privacy_gate=PrivacyGate(
            settings=settings,
            window_inspector=lambda: ForegroundWindowInfo(
                is_available=True,
                process_name="notepad.exe",
                title="Notepad",
            ),
        ),
    )
    orch.audio_observer = AudioObserver(
        settings=settings,
        intent_manager=orch.intent_manager,
        event_bus=orch.event_bus,
        metrics=orch.metrics,
        vad=VoiceActivityDetector(settings=settings, prob_fn=lambda a, sr: 0.8),
        transcriber=SpeechTranscriber(
            settings=settings,
            model_factory=lambda *a: type(
                "_WM", (), {"transcribe": lambda self, audio, **kw: ([], _WInfo())}
            )(),
            cuda_detector=lambda: False,
        ),
        stream_factory=lambda **kw: _ScriptedAudioStream(callback=kw["callback"], blocks=blocks),
        allow_activation=True,
    )

    await orch.start()
    try:
        await asyncio.sleep(0.05)
        has_intent = await orch.stop_audio_capture(drain_timeout_seconds=2.0)
        assert has_intent is False
        assert orch.state.intent_version == 0
        assert orch.budget_limiter.session_calls == 0
        assert orch.audio_observer.segmenter.discarded_noise_segments == 1
    finally:
        await orch.stop()
