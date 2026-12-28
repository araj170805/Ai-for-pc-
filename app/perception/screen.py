"""Desktop screen capture and OpenCV local change-detection engine.

Windows Compatibility & DPI Notes:
- ``mss`` enumerates monitors such that index ``0`` is the virtual bounding box
  of all displays combined, index ``1`` is the primary monitor, and ``2..N`` are
  secondary displays.
- On Windows 11, ``mss`` reads physical monitor pixel dimensions via DPI-aware
  Win32 APIs. Downstream GUI automation (deferred to the execution phase) must
  account for per-monitor Windows display scaling (e.g., 125% or 150%) if an
  automation library operates in logical rather than physical coordinates.
- On Windows, ``mss`` stores GDI device contexts in thread-local storage. This
  module pins initialization, ``grab()``, and ``close()`` to a single dedicated
  capture worker thread so handles remain thread-affine and never leak.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from app.core.config import AppSettings
from app.core.events import ChangeLevel, LatestFrameBuffer, ScreenFrame
from app.monitoring.metrics import MetricsCollector

if TYPE_CHECKING:
    from app.perception.privacy import PrivacyGate

_DEFAULT_DIFF_WIDTH = 320


class ScreenCaptureError(RuntimeError):
    """Raised when screen capture initialization, grab, or cleanup fails."""


class InvalidMonitorError(ScreenCaptureError):
    """Raised when the configured monitor index is unavailable."""


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    """Geometry metadata for an available desktop display monitor."""

    index: int
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class ScreenObserverStats:
    """Observed runtime statistics for the local screen perception engine."""

    frames_captured: int
    frames_published: int
    frames_unchanged: int
    frames_minor_change: int
    frames_significant_change: int
    frames_replaced: int
    effective_fps: float
    change_detection_rate: float
    avg_capture_latency_ms: float
    avg_processing_latency_ms: float
    cpu_overhead_ratio: float


def compute_frame_hash(pixel_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 digest for frame deduplication."""
    return hashlib.sha256(pixel_bytes).hexdigest()


def convert_bgra_to_grayscale(frame_bgra: np.ndarray) -> np.ndarray:
    """Convert an MSS BGRA/BGR image array to a 2-D uint8 grayscale array."""
    if frame_bgra.ndim != 3 or frame_bgra.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected 3-D BGRA/BGR frame array with 3 or 4 channels, got shape {frame_bgra.shape}."
        )
    code = cv2.COLOR_BGRA2GRAY if frame_bgra.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(frame_bgra, code)


def downsample_grayscale(gray: np.ndarray, *, max_width: int = _DEFAULT_DIFF_WIDTH) -> np.ndarray:
    """Downsample a 2-D grayscale frame for fast, noise-tolerant diffing."""
    if gray.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale array, got shape {gray.shape}.")
    if max_width < 16:
        raise ValueError("max_width must be at least 16 pixels.")

    height, width = gray.shape
    if width <= max_width:
        return gray

    scale = max_width / float(width)
    target_size = (max_width, max(1, round(height * scale)))
    return cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)


def compute_mean_abs_diff_percent(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Compute mean absolute difference percentage [0.0, 100.0] between two grayscale frames."""
    if prev_gray.shape != curr_gray.shape:
        return 100.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    return float((float(np.mean(diff)) / 255.0) * 100.0)


def _default_mss_factory() -> Any:
    try:
        import mss
    except ImportError as exc:
        raise ScreenCaptureError(
            "The 'mss' package is required for screen capture. "
            'Install vision dependencies with: pip install -e ".[vision]"'
        ) from exc
    factory = getattr(mss, "MSS", None) or mss.mss
    return factory()


class ScreenObserver:
    """Asynchronous Windows desktop observer using MSS and OpenCV change detection."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        metrics: MetricsCollector | None = None,
        frame_buffer: LatestFrameBuffer | None = None,
        mss_factory: Callable[[], Any] | None = None,
        diff_max_width: int = _DEFAULT_DIFF_WIDTH,
        encode_published_frames: bool = True,
        encode_format: str = "jpeg",
        privacy_gate: PrivacyGate | None = None,
    ) -> None:
        if encode_format not in ("jpeg", "png", "none"):
            raise ValueError("encode_format must be 'jpeg', 'png', or 'none'.")

        self.settings = settings
        self.metrics = metrics
        self.frame_buffer = frame_buffer if frame_buffer is not None else LatestFrameBuffer()
        self._mss_factory = mss_factory or _default_mss_factory
        self._diff_max_width = diff_max_width
        self._encode_published_frames = encode_published_frames
        self._encode_format = encode_format
        self._privacy_gate = privacy_gate

        self._executor: ThreadPoolExecutor | None = None
        self._sct: Any | None = None
        self._active_monitor: MonitorInfo | None = None
        self._initialized = False

        self._frame_counter = 0
        self._prev_gray_small: np.ndarray | None = None
        self._prev_gray_hash: str | None = None
        self._prev_frame_size: tuple[int, int] | None = None
        self._latest_frame: ScreenFrame | None = None

        self._run_started_ns: int | None = None
        self._run_cpu_started_ns: int | None = None
        self._frames_captured = 0
        self._frames_published = 0
        self._frames_unchanged = 0
        self._frames_minor_change = 0
        self._frames_significant_change = 0
        self._capture_latency_total_ms = 0.0
        self._processing_latency_total_ms = 0.0

    @property
    def is_initialized(self) -> bool:
        """Return True when the MSS capture context is initialized and open."""
        return self._initialized

    @property
    def active_monitor(self) -> MonitorInfo | None:
        """Return geometry of the selected monitor after initialization."""
        return self._active_monitor

    @property
    def latest_frame(self) -> ScreenFrame | None:
        """Return the most recently captured ScreenFrame (published or filtered)."""
        return self._latest_frame

    async def __aenter__(self) -> ScreenObserver:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="skypilot-screen",
            )
        return self._executor

    def _init_on_worker(self) -> MonitorInfo:
        if self._initialized and self._active_monitor is not None:
            return self._active_monitor

        try:
            sct = self._mss_factory()
            monitors = list(sct.monitors)
        except ScreenCaptureError:
            raise
        except Exception as exc:
            raise ScreenCaptureError(
                f"Failed to initialize MSS screen capture: {type(exc).__name__}: {exc}"
            ) from exc

        monitor_idx = self.settings.screen_monitor_index
        if monitor_idx < 0 or monitor_idx >= len(monitors):
            try:
                sct.close()
            except Exception as close_exc:
                raise InvalidMonitorError(
                    f"Monitor index {monitor_idx} is out of range "
                    f"(available: 0..{len(monitors) - 1}); cleanup also failed: {close_exc}"
                ) from close_exc
            raise InvalidMonitorError(
                f"Configured SCREEN_MONITOR_INDEX={monitor_idx} is unavailable; "
                f"detected {len(monitors)} monitor entries (valid indices: 0..{len(monitors) - 1})."
            )

        raw_mon = monitors[monitor_idx]
        width = int(raw_mon["width"])
        height = int(raw_mon["height"])
        if width <= 0 or height <= 0:
            with contextlib.suppress(Exception):
                sct.close()
            raise InvalidMonitorError(
                f"Monitor index {monitor_idx} reported invalid dimensions {width}x{height}."
            )

        info = MonitorInfo(
            index=monitor_idx,
            left=int(raw_mon.get("left", 0)),
            top=int(raw_mon.get("top", 0)),
            width=width,
            height=height,
        )
        self._sct = sct
        self._active_monitor = info
        self._initialized = True
        return info

    def _close_on_worker(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            finally:
                self._sct = None
                self._active_monitor = None
                self._initialized = False
                self._prev_gray_small = None
                self._prev_gray_hash = None
                self._prev_frame_size = None
        else:
            self._active_monitor = None
            self._initialized = False
            self._prev_gray_small = None
            self._prev_gray_hash = None
            self._prev_frame_size = None

    async def initialize(self) -> MonitorInfo:
        """Initialize MSS capture and validate the configured monitor on the worker thread."""
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        return await loop.run_in_executor(executor, self._init_on_worker)

    async def close(self) -> None:
        """Release MSS capture resources and shut down the dedicated capture worker."""
        if self._executor is not None:
            loop = asyncio.get_running_loop()
            executor = self._executor
            try:
                await asyncio.shield(loop.run_in_executor(executor, self._close_on_worker))
            finally:
                executor.shutdown(wait=True, cancel_futures=False)
                self._executor = None
        else:
            self._close_on_worker()

    def next_frame_id(self) -> int:
        """Return a monotonically increasing local frame identifier."""
        self._frame_counter += 1
        return self._frame_counter

    def classify_change(self, change_score: float, *, is_duplicate: bool = False) -> ChangeLevel:
        """Classify local visual change into UNCHANGED, MINOR, or SIGNIFICANT."""
        if is_duplicate or change_score <= 0.0:
            return ChangeLevel.UNCHANGED
        if change_score < self.settings.screen_change_threshold:
            return ChangeLevel.MINOR
        return ChangeLevel.SIGNIFICANT

    def should_publish_frame(self, change_score: float, *, is_duplicate: bool = False) -> bool:
        """Return True if local visual change warrants publishing to LatestFrameBuffer."""
        return (
            self.classify_change(change_score, is_duplicate=is_duplicate) == ChangeLevel.SIGNIFICANT
        )

    def _encode_image_bytes(self, frame_bgra: np.ndarray) -> bytes:
        if not self._encode_published_frames or self._encode_format == "none":
            return b""
        frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
        if self._encode_format == "png":
            ok, encoded = cv2.imencode(".png", frame_bgr)
        else:
            ok, encoded = cv2.imencode(
                ".jpg",
                frame_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, self.settings.ai_image_jpeg_quality],
            )
        if not ok:
            raise ScreenCaptureError(f"OpenCV failed to encode frame as {self._encode_format}.")
        raw_bytes = encoded.tobytes()
        if not raw_bytes:
            raise ScreenCaptureError(
                f"OpenCV produced empty image buffer for {self._encode_format}."
            )
        return raw_bytes

    def _grab_and_process_on_worker(self, *, force_encode: bool = False) -> ScreenFrame:
        if not self._initialized or self._sct is None or self._active_monitor is None:
            self._init_on_worker()

        assert self._sct is not None
        assert self._active_monitor is not None
        monitor_dict = {
            "left": self._active_monitor.left,
            "top": self._active_monitor.top,
            "width": self._active_monitor.width,
            "height": self._active_monitor.height,
        }

        capture_start_ns = time.perf_counter_ns()
        privacy_checked = False
        privacy_allowed = True
        privacy_reason = "not_evaluated"
        if self._privacy_gate is not None:
            pre_decision = self._privacy_gate.evaluate()
            privacy_checked = True
            privacy_allowed = pre_decision.allowed
            privacy_reason = pre_decision.reason
            if not pre_decision.allowed:
                capture_end_ns = time.perf_counter_ns()
                return ScreenFrame(
                    frame_id=self.next_frame_id(),
                    captured_at_monotonic=capture_end_ns / 1_000_000_000.0,
                    captured_at_ns=capture_end_ns,
                    width=self._active_monitor.width,
                    height=self._active_monitor.height,
                    monitor_index=self._active_monitor.index,
                    change_score=0.0,
                    image_hash="",
                    image_bytes=b"",
                    capture_latency_ms=(capture_end_ns - capture_start_ns) / 1_000_000.0,
                    processing_latency_ms=0.0,
                    change_level=ChangeLevel.UNCHANGED,
                    is_duplicate=False,
                    privacy_checked=True,
                    privacy_allowed=False,
                    privacy_reason=pre_decision.reason,
                )

        try:
            raw_shot = self._sct.grab(monitor_dict)
        except Exception as exc:
            raise ScreenCaptureError(
                f"Screen grab failed on monitor {self._active_monitor.index}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        capture_end_ns = time.perf_counter_ns()
        capture_latency_ms = (capture_end_ns - capture_start_ns) / 1_000_000.0

        if self._privacy_gate is not None:
            post_decision = self._privacy_gate.evaluate()
            privacy_checked = True
            privacy_allowed = post_decision.allowed
            privacy_reason = post_decision.reason
            if not post_decision.allowed:
                return ScreenFrame(
                    frame_id=self.next_frame_id(),
                    captured_at_monotonic=capture_end_ns / 1_000_000_000.0,
                    captured_at_ns=capture_end_ns,
                    width=self._active_monitor.width,
                    height=self._active_monitor.height,
                    monitor_index=self._active_monitor.index,
                    change_score=0.0,
                    image_hash="",
                    image_bytes=b"",
                    capture_latency_ms=capture_latency_ms,
                    processing_latency_ms=0.0,
                    change_level=ChangeLevel.UNCHANGED,
                    is_duplicate=False,
                    privacy_checked=True,
                    privacy_allowed=False,
                    privacy_reason=post_decision.reason,
                )

        process_start_ns = time.perf_counter_ns()
        if raw_shot is None:
            raise ScreenCaptureError("Screen grab returned None.")
        try:
            frame_bgra = np.asarray(raw_shot, dtype=np.uint8)
        except Exception as exc:
            raise ScreenCaptureError(
                f"Screen grab returned non-convertible frame: {type(exc).__name__}: {exc}"
            ) from exc

        if frame_bgra.ndim != 3 or frame_bgra.size == 0 or frame_bgra.shape[2] not in (3, 4):
            raise ScreenCaptureError(
                f"Screen grab returned malformed frame shape {frame_bgra.shape}."
            )
        height, width = int(frame_bgra.shape[0]), int(frame_bgra.shape[1])
        if height <= 0 or width <= 0:
            raise ScreenCaptureError(f"Screen grab returned empty dimensions {width}x{height}.")

        if (width, height) != (self._active_monitor.width, self._active_monitor.height):
            self._active_monitor = MonitorInfo(
                index=self._active_monitor.index,
                left=self._active_monitor.left,
                top=self._active_monitor.top,
                width=width,
                height=height,
            )
            if self.metrics is not None:
                self.metrics.increment("screen_resolution_changes")

        gray = convert_bgra_to_grayscale(frame_bgra)
        gray_small = downsample_grayscale(gray, max_width=self._diff_max_width)
        gray_hash = compute_frame_hash(gray_small.tobytes())

        if self._prev_gray_small is None or self._prev_frame_size != (width, height):
            is_duplicate = False
            change_score = 100.0
            change_level = ChangeLevel.SIGNIFICANT
        elif gray_hash == self._prev_gray_hash and self._prev_gray_small.shape == gray_small.shape:
            is_duplicate = True
            change_score = 0.0
            change_level = ChangeLevel.UNCHANGED
        else:
            is_duplicate = False
            change_score = compute_mean_abs_diff_percent(self._prev_gray_small, gray_small)
            change_level = self.classify_change(change_score, is_duplicate=False)

        self._prev_gray_small = gray_small
        self._prev_gray_hash = gray_hash
        self._prev_frame_size = (width, height)

        should_encode = force_encode or change_level == ChangeLevel.SIGNIFICANT
        encoded_bytes = self._encode_image_bytes(frame_bgra) if should_encode else b""
        process_end_ns = time.perf_counter_ns()
        processing_latency_ms = (process_end_ns - process_start_ns) / 1_000_000.0

        return ScreenFrame(
            frame_id=self.next_frame_id(),
            captured_at_monotonic=capture_end_ns / 1_000_000_000.0,
            captured_at_ns=capture_end_ns,
            width=width,
            height=height,
            monitor_index=self._active_monitor.index,
            change_score=change_score,
            image_hash=gray_hash,
            image_bytes=encoded_bytes,
            capture_latency_ms=capture_latency_ms,
            processing_latency_ms=processing_latency_ms,
            change_level=change_level,
            is_duplicate=is_duplicate,
            privacy_checked=privacy_checked,
            privacy_allowed=privacy_allowed,
            privacy_reason=privacy_reason,
        )

    def _record_frame_metrics(self, frame: ScreenFrame, *, published: bool, replaced: bool) -> None:
        self._frames_captured += 1
        self._capture_latency_total_ms += frame.capture_latency_ms
        self._processing_latency_total_ms += frame.processing_latency_ms
        if frame.change_level == ChangeLevel.UNCHANGED:
            self._frames_unchanged += 1
        elif frame.change_level == ChangeLevel.MINOR:
            self._frames_minor_change += 1
        else:
            self._frames_significant_change += 1
        if published:
            self._frames_published += 1

        if self.metrics is None:
            return
        self.metrics.increment("frames_captured")
        self.metrics.record_latency_ms("screen_capture", frame.capture_latency_ms)
        self.metrics.record_latency_ms("screen_process", frame.processing_latency_ms)
        if frame.change_level == ChangeLevel.UNCHANGED:
            self.metrics.increment("frames_unchanged")
        elif frame.change_level == ChangeLevel.MINOR:
            self.metrics.increment("frames_minor_change")
        else:
            self.metrics.increment("frames_significant_change")
        if published:
            self.metrics.increment("frames_published")
        if replaced:
            self.metrics.increment("frames_replaced")

    async def capture_once(
        self,
        *,
        publish: bool = False,
        force_encode: bool = False,
    ) -> ScreenFrame:
        """Capture and analyze one desktop frame without blocking the asyncio loop."""
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor()
        frame = await loop.run_in_executor(
            executor,
            lambda: self._grab_and_process_on_worker(force_encode=force_encode),
        )
        self._latest_frame = frame

        published = False
        replaced = False
        if publish and self.should_publish_frame(
            frame.change_score,
            is_duplicate=frame.is_duplicate,
        ):
            replaced = self.frame_buffer.put(frame)
            published = True

        self._record_frame_metrics(frame, published=published, replaced=replaced)
        return frame

    def _reset_run_metrics(self) -> None:
        self._frames_captured = 0
        self._frames_published = 0
        self._frames_unchanged = 0
        self._frames_minor_change = 0
        self._frames_significant_change = 0
        self._capture_latency_total_ms = 0.0
        self._processing_latency_total_ms = 0.0

    async def run(
        self,
        *,
        duration_seconds: float | None = None,
        stop_event: asyncio.Event | None = None,
        on_frame: Callable[[ScreenFrame], Awaitable[None] | None] | None = None,
    ) -> ScreenObserverStats:
        """Continuously capture frames at configured FPS until stopped or cancelled."""
        internal_stop = stop_event if stop_event is not None else asyncio.Event()
        await self.initialize()

        self._reset_run_metrics()
        self._run_started_ns = time.perf_counter_ns()
        self._run_cpu_started_ns = time.process_time_ns()
        frame_interval_ns = int(1_000_000_000 / self.settings.screen_capture_fps)
        end_deadline_ns = (
            self._run_started_ns + int(duration_seconds * 1_000_000_000)
            if duration_seconds is not None
            else None
        )
        next_tick_ns = self._run_started_ns

        try:
            while not internal_stop.is_set():
                if end_deadline_ns is not None and time.perf_counter_ns() >= end_deadline_ns:
                    break

                frame = await self.capture_once(publish=True)
                if on_frame is not None:
                    callback_result = on_frame(frame)
                    if asyncio.iscoroutine(callback_result):
                        await callback_result

                next_tick_ns += frame_interval_ns
                now_ns = time.perf_counter_ns()
                if next_tick_ns < now_ns:
                    # Resync schedule after slow capture without burst-catching up.
                    next_tick_ns = now_ns

                wait_ns = next_tick_ns - now_ns
                if end_deadline_ns is not None:
                    wait_ns = min(wait_ns, max(0, end_deadline_ns - now_ns))

                if wait_ns > 0:
                    try:
                        await asyncio.wait_for(
                            internal_stop.wait(),
                            timeout=wait_ns / 1_000_000_000.0,
                        )
                    except TimeoutError:
                        continue
        finally:
            await self.close()

        return self.get_stats()

    def get_stats(self) -> ScreenObserverStats:
        """Return actual observed performance and change-detection metrics."""
        now_ns = time.perf_counter_ns()
        elapsed_s = (
            max(1e-9, (now_ns - self._run_started_ns) / 1_000_000_000.0)
            if self._run_started_ns is not None
            else 0.0
        )
        cpu_overhead_ratio = 0.0
        if self._run_started_ns is not None and self._run_cpu_started_ns is not None:
            wall_ns = max(1, now_ns - self._run_started_ns)
            cpu_ns = max(0, time.process_time_ns() - self._run_cpu_started_ns)
            cpu_overhead_ratio = cpu_ns / float(wall_ns)

        effective_fps = (self._frames_captured / elapsed_s) if elapsed_s > 0.0 else 0.0
        change_rate = (
            self._frames_significant_change / float(self._frames_captured)
            if self._frames_captured > 0
            else 0.0
        )
        avg_capture_ms = (
            self._capture_latency_total_ms / self._frames_captured
            if self._frames_captured > 0
            else 0.0
        )
        avg_process_ms = (
            self._processing_latency_total_ms / self._frames_captured
            if self._frames_captured > 0
            else 0.0
        )

        return ScreenObserverStats(
            frames_captured=self._frames_captured,
            frames_published=self._frames_published,
            frames_unchanged=self._frames_unchanged,
            frames_minor_change=self._frames_minor_change,
            frames_significant_change=self._frames_significant_change,
            frames_replaced=self.frame_buffer.dropped_frames,
            effective_fps=effective_fps,
            change_detection_rate=change_rate,
            avg_capture_latency_ms=avg_capture_ms,
            avg_processing_latency_ms=avg_process_ms,
            cpu_overhead_ratio=cpu_overhead_ratio,
        )

    def build_frame_metadata(
        self,
        *,
        width: int,
        height: int,
        change_score: float,
        image_bytes: bytes,
    ) -> ScreenFrame:
        """Construct a validated ScreenFrame record with monotonic timestamps."""
        now_ns = time.perf_counter_ns()
        return ScreenFrame(
            frame_id=self.next_frame_id(),
            captured_at_monotonic=now_ns / 1_000_000_000.0,
            captured_at_ns=now_ns,
            width=width,
            height=height,
            monitor_index=self.settings.screen_monitor_index,
            change_score=change_score,
            image_hash=compute_frame_hash(image_bytes),
            image_bytes=image_bytes,
            change_level=self.classify_change(change_score),
        )
