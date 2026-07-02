"""Frame Sampler — intelligent frame extraction without redundant decoding.

Supports multiple sampling strategies:
    - Uniform: Fixed interval sampling (e.g., 1 fps)
    - Scene boundary: Frames at detected scene cuts
    - Motion peak: Frames at motion intensity peaks
    - Highlight: Frames at detected high-importance timestamps
    - Adaptive: Combines multiple strategies

The sampler decodes the video ONCE and yields frames as a stream.
Consumers never need to open the video file again.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Generator, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SamplingStrategy(str, Enum):
    """Available frame sampling strategies."""
    UNIFORM = "uniform"
    SCENE_BOUNDARY = "scene_boundary"
    MOTION_PEAK = "motion_peak"
    HIGHLIGHT = "highlight"
    ADAPTIVE = "adaptive"


@dataclass
class SampledFrame:
    """A single extracted frame with metadata."""
    timestamp: float  # Time in seconds
    frame_index: int  # Original frame number
    image: np.ndarray  # BGR numpy array (OpenCV format)
    strategy: str = ""  # Which strategy selected this frame
    importance: float = 0.5  # Estimated importance [0.0, 1.0]

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


@dataclass
class SamplerConfig:
    """Configuration for the frame sampler."""
    target_fps: float = 0.5  # Frames per second for uniform sampling
    max_frames: int = 100  # Maximum total frames to extract
    min_frames: int = 10  # Minimum frames (even for short videos)
    downscale_width: int = 640  # Resize width for analysis (saves memory)
    scene_boundary_window: float = 0.5  # Seconds around scene cut to sample
    motion_peak_threshold: float = 0.6  # Normalized motion threshold
    strategies: List[SamplingStrategy] = field(
        default_factory=lambda: [SamplingStrategy.ADAPTIVE]
    )


class FrameSampler:
    """Extracts representative frames from video using intelligent strategies.

    The sampler opens the video once and yields frames. It never decodes
    the video multiple times. Results are deterministic for the same config.

    Usage:
        sampler = FrameSampler(config)
        frames = sampler.sample(video_path, scene_boundaries, motion_profile)
    """

    def __init__(self, config: Optional[SamplerConfig] = None) -> None:
        self._config = config or SamplerConfig()

    @property
    def config(self) -> SamplerConfig:
        return self._config

    def sample(
        self,
        video_path: str,
        duration: float = 0.0,
        fps: float = 0.0,
        scene_boundaries: Optional[List[Any]] = None,
        motion_profile: Optional[Any] = None,
    ) -> List[SampledFrame]:
        """Sample frames from video using configured strategies.

        Args:
            video_path: Path to the video file.
            duration: Video duration in seconds (probed if 0).
            fps: Video FPS (probed if 0).
            scene_boundaries: Optional list of SceneBoundary objects.
            motion_profile: Optional MotionProfile object.

        Returns:
            List of SampledFrame objects sorted by timestamp.
        """
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning("Cannot open video for frame sampling: %s", video_path)
            return []

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        vid_duration = duration or (total_frames / src_fps if src_fps > 0 else 0.0)

        if vid_duration <= 0:
            cap.release()
            return []

        # Determine which timestamps to sample
        timestamps = self._compute_sample_timestamps(
            vid_duration, src_fps, scene_boundaries, motion_profile
        )

        if not timestamps:
            cap.release()
            return []

        # Limit total frames
        if len(timestamps) > self._config.max_frames:
            # Keep evenly spaced subset
            step = len(timestamps) / self._config.max_frames
            timestamps = [timestamps[int(i * step)] for i in range(self._config.max_frames)]

        print(
            f"[vision/sampler] Extracting {len(timestamps)} frames "
            f"from {vid_duration:.0f}s video",
            flush=True,
        )

        # Extract frames at target timestamps
        frames: List[SampledFrame] = []
        downscale = self._config.downscale_width

        for ts, strategy, importance in timestamps:
            frame_idx = int(ts * src_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # Downscale for memory efficiency
            h, w = frame.shape[:2]
            if w > downscale:
                scale = downscale / w
                frame = cv2.resize(
                    frame, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            frames.append(SampledFrame(
                timestamp=ts,
                frame_index=frame_idx,
                image=frame,
                strategy=strategy,
                importance=importance,
            ))

        cap.release()

        print(
            f"[vision/sampler] Extracted {len(frames)} frames successfully",
            flush=True,
        )
        return frames

    def _compute_sample_timestamps(
        self,
        duration: float,
        fps: float,
        scene_boundaries: Optional[List[Any]],
        motion_profile: Optional[Any],
    ) -> List[Tuple[float, str, float]]:
        """Compute timestamps to sample based on configured strategies.

        Returns list of (timestamp, strategy_name, importance).
        """
        strategies = self._config.strategies
        if SamplingStrategy.ADAPTIVE in strategies:
            strategies = [
                SamplingStrategy.UNIFORM,
                SamplingStrategy.SCENE_BOUNDARY,
                SamplingStrategy.MOTION_PEAK,
            ]

        all_timestamps: List[Tuple[float, str, float]] = []

        for strategy in strategies:
            if strategy == SamplingStrategy.UNIFORM:
                all_timestamps.extend(self._uniform_timestamps(duration))
            elif strategy == SamplingStrategy.SCENE_BOUNDARY:
                all_timestamps.extend(
                    self._scene_boundary_timestamps(duration, scene_boundaries)
                )
            elif strategy == SamplingStrategy.MOTION_PEAK:
                all_timestamps.extend(
                    self._motion_peak_timestamps(duration, motion_profile)
                )

        # Deduplicate timestamps that are very close (within 0.5s)
        all_timestamps.sort(key=lambda x: x[0])
        deduped: List[Tuple[float, str, float]] = []
        for ts, strat, imp in all_timestamps:
            if deduped and abs(ts - deduped[-1][0]) < 0.5:
                # Keep the higher importance one
                if imp > deduped[-1][2]:
                    deduped[-1] = (ts, strat, imp)
                continue
            deduped.append((ts, strat, imp))

        # Ensure minimum frames
        if len(deduped) < self._config.min_frames and duration > 0:
            step = duration / self._config.min_frames
            for i in range(self._config.min_frames):
                t = i * step
                # Only add if not already covered
                if not any(abs(t - d[0]) < 0.5 for d in deduped):
                    deduped.append((t, "fill", 0.3))
            deduped.sort(key=lambda x: x[0])

        return deduped

    def _uniform_timestamps(
        self, duration: float
    ) -> List[Tuple[float, str, float]]:
        """Generate uniformly spaced timestamps."""
        interval = 1.0 / self._config.target_fps
        timestamps: List[Tuple[float, str, float]] = []
        t = 0.0
        while t < duration:
            timestamps.append((t, "uniform", 0.4))
            t += interval
        return timestamps

    def _scene_boundary_timestamps(
        self,
        duration: float,
        scene_boundaries: Optional[List[Any]],
    ) -> List[Tuple[float, str, float]]:
        """Generate timestamps at scene boundaries."""
        if not scene_boundaries:
            return []

        timestamps: List[Tuple[float, str, float]] = []
        window = self._config.scene_boundary_window

        for boundary in scene_boundaries:
            ts = float(boundary.timestamp) if hasattr(boundary, "timestamp") else float(boundary)
            if 0 <= ts < duration:
                # Frame just after the cut
                timestamps.append((min(ts + window, duration - 0.1), "scene", 0.6))

        return timestamps

    def _motion_peak_timestamps(
        self,
        duration: float,
        motion_profile: Optional[Any],
    ) -> List[Tuple[float, str, float]]:
        """Generate timestamps at motion intensity peaks."""
        if motion_profile is None or not hasattr(motion_profile, "frames"):
            return []

        frames = motion_profile.frames
        if not frames:
            return []

        threshold = self._config.motion_peak_threshold
        timestamps: List[Tuple[float, str, float]] = []

        # Find local peaks above threshold
        for i in range(1, len(frames) - 1):
            if (
                frames[i].intensity > threshold
                and frames[i].intensity >= frames[i - 1].intensity
                and frames[i].intensity >= frames[i + 1].intensity
            ):
                ts = frames[i].time
                if 0 <= ts < duration:
                    timestamps.append((ts, "motion_peak", 0.7))

        return timestamps

    def sample_at_timestamps(
        self,
        video_path: str,
        timestamps: List[float],
    ) -> List[SampledFrame]:
        """Sample specific timestamps (for highlight-based sampling).

        Args:
            video_path: Path to the video.
            timestamps: Exact timestamps to extract.

        Returns:
            List of SampledFrame objects.
        """
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        downscale = self._config.downscale_width
        frames: List[SampledFrame] = []

        for ts in sorted(timestamps):
            frame_idx = int(ts * src_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            h, w = frame.shape[:2]
            if w > downscale:
                scale = downscale / w
                frame = cv2.resize(
                    frame, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            frames.append(SampledFrame(
                timestamp=ts,
                frame_index=frame_idx,
                image=frame,
                strategy="highlight",
                importance=0.8,
            ))

        cap.release()
        return frames
