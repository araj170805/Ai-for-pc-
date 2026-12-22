"""Desktop screen observation boundary and local change-detection helpers.

TODO(milestone-perception):
- Implement MSS monitor capture on ``settings.screen_monitor_index``.
- Implement OpenCV grayscale resize + absdiff change-score calculation so static
  screens never trigger Gemini inference.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from app.core.config import AppSettings
from app.core.events import ScreenFrame
from app.monitoring.metrics import MetricsCollector


def compute_frame_hash(pixel_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 digest for frame deduplication."""
    return hashlib.sha256(pixel_bytes).hexdigest()


def compute_mean_abs_diff_percent(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Compute percentage difference [0.0, 100.0] between two grayscale frames."""
    if prev_gray.shape != curr_gray.shape:
        return 100.0
    diff = np.abs(curr_gray.astype(np.int16) - prev_gray.astype(np.int16))
    return float((diff.mean() / 255.0) * 100.0)


class ScreenObserver:
    """Screen capture boundary; hardware capture is deferred to the perception milestone."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics
        self._frame_counter = 0

    def next_frame_id(self) -> int:
        """Return a monotonically increasing local frame identifier."""
        self._frame_counter += 1
        return self._frame_counter

    def should_publish_frame(self, change_score: float) -> bool:
        """Return True if local visual change meets or exceeds configured threshold."""
        return change_score >= self.settings.screen_change_threshold

    async def capture_once(self) -> ScreenFrame:
        """Capture a single monitor frame.

        Deferred intentionally for the initial foundation milestone.
        """
        raise NotImplementedError(
            "Live MSS screen capture is deferred to the perception milestone."
        )

    def build_frame_metadata(
        self,
        *,
        width: int,
        height: int,
        change_score: float,
        image_bytes: bytes,
    ) -> ScreenFrame:
        """Construct a validated ScreenFrame record with monotonic timestamp."""
        return ScreenFrame(
            frame_id=self.next_frame_id(),
            captured_at_monotonic=time.perf_counter(),
            width=width,
            height=height,
            monitor_index=self.settings.screen_monitor_index,
            change_score=change_score,
            image_hash=compute_frame_hash(image_bytes),
            image_bytes=image_bytes,
        )
