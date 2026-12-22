"""Local voice listening and speech-to-text boundary.

TODO(milestone-voice):
- Implement non-blocking microphone stream via ``sounddevice``.
- Implement voice-activity segmentation and local ``faster-whisper`` transcription
  with automatic CPU fallback when CUDA is unavailable.
"""

from __future__ import annotations

import time

from app.core.config import AppSettings, WhisperDevice
from app.core.events import TranscriptEvent
from app.monitoring.metrics import MetricsCollector


class VoiceListener:
    """Audio capture and local Whisper transcription boundary."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics

    def resolve_whisper_runtime(self, *, cuda_available: bool) -> tuple[str, str]:
        """Resolve effective ``(device, compute_type)`` with safe CPU fallback."""
        requested_device = self.settings.whisper_device
        requested_compute = self.settings.whisper_compute_type.value

        if requested_device == WhisperDevice.CPU or (
            requested_device == WhisperDevice.AUTO and not cuda_available
        ):
            compute = "int8" if requested_compute == "auto" else requested_compute
            return "cpu", compute

        compute = "float16" if requested_compute == "auto" else requested_compute
        return "cuda", compute

    async def listen_once(self) -> TranscriptEvent:
        """Capture and transcribe one spoken utterance.

        Deferred intentionally for the initial foundation milestone.
        """
        raise NotImplementedError(
            "Live sounddevice + faster-whisper listening is deferred to the voice milestone."
        )

    @staticmethod
    def build_transcript_event(
        *,
        text: str,
        intent_version: int,
        confidence: float | None = None,
    ) -> TranscriptEvent:
        """Create a normalized TranscriptEvent stamped with monotonic time."""
        return TranscriptEvent(
            text=text.strip(),
            intent_version=intent_version,
            captured_at_monotonic=time.perf_counter(),
            confidence=confidence,
            is_final=True,
        )
