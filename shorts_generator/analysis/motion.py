"""Video motion analysis for highlight scoring.

Estimates per-second motion intensity by computing frame differences.
High motion = action, celebrations, camera pans, fights, goals.
Low motion = static shots, talking heads, slides.

Uses OpenCV frame differencing at reduced resolution for speed.
Does NOT store frames in memory — streams and computes on the fly.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Analysis parameters
ANALYSIS_FPS: float = 4.0        # Sample at 4 fps for motion estimation
DOWNSCALE_WIDTH: int = 320       # Resize to 320px wide for speed
MOTION_WINDOW: int = 3           # Smooth motion over 3 samples


@dataclass
class MotionFrame:
    """Motion measurement for a single time point."""
    time: float            # Time in seconds
    intensity: float       # Motion intensity [0.0, 1.0] normalized
    is_camera_pan: bool    # Whether this looks like a camera pan
    raw_diff: float        # Raw frame difference (unnormalized)


@dataclass
class MotionProfile:
    """Complete motion analysis of a video."""
    frames: List[MotionFrame] = field(default_factory=list)
    duration: float = 0.0
    mean_motion: float = 0.0
    peak_motion: float = 0.0
    high_motion_ratio: float = 0.0  # Fraction of time with above-average motion

    def get_motion_at(self, time: float) -> float:
        """Get interpolated motion intensity at a specific time."""
        if not self.frames:
            return 0.0
        for frame in self.frames:
            if frame.time >= time:
                return frame.intensity
        return self.frames[-1].intensity if self.frames else 0.0

    def get_motion_in_range(self, start: float, end: float) -> float:
        """Get average motion intensity in a time range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return sum(f.intensity for f in relevant) / len(relevant)

    def get_peak_motion_in_range(self, start: float, end: float) -> float:
        """Get peak motion in a time range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return max(f.intensity for f in relevant)

    def is_camera_pan_at(self, time: float, window: float = 1.0) -> bool:
        """Check if a camera pan is happening around a given time."""
        if not self.frames:
            return False
        relevant = [
            f for f in self.frames
            if time - window <= f.time <= time + window
        ]
        if not relevant:
            return False
        return sum(1 for f in relevant if f.is_camera_pan) > len(relevant) * 0.5


def analyze_motion(video_path: str) -> MotionProfile:
    """Analyze motion intensity throughout a video.

    Streams frames at reduced resolution via OpenCV, computes frame
    differences, and normalizes to a [0, 1] intensity scale.

    Args:
        video_path: Path to the video file.

    Returns:
        MotionProfile with per-sample motion measurements.
    """
    import cv2  # type: ignore

    print("[motion] Analyzing video motion...", flush=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Cannot open video for motion analysis: %s", video_path)
        return MotionProfile()

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / src_fps if src_fps > 0 else 0.0

    # Compute frame skip to achieve target analysis FPS
    frame_skip = max(1, int(src_fps / ANALYSIS_FPS))

    prev_gray: Optional[np.ndarray] = None
    raw_diffs: List[Tuple[float, float, bool]] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                time = frame_idx / src_fps

                # Downscale for speed
                h, w = frame.shape[:2]
                scale = DOWNSCALE_WIDTH / w if w > DOWNSCALE_WIDTH else 1.0
                if scale < 1.0:
                    small = cv2.resize(
                        frame, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    small = frame

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None and prev_gray.shape == gray.shape:
                    # Frame difference
                    diff = cv2.absdiff(prev_gray, gray)
                    mean_diff = float(np.mean(diff)) / 255.0

                    # Camera pan detection: uniform motion across frame
                    # If most of the frame changed similarly, it's a pan
                    diff_std = float(np.std(diff)) / 255.0
                    is_pan = mean_diff > 0.05 and diff_std < mean_diff * 0.6

                    raw_diffs.append((time, mean_diff, is_pan))

                prev_gray = gray

            frame_idx += 1
    finally:
        cap.release()

    if not raw_diffs:
        return MotionProfile(duration=duration)

    # Normalize motion values
    all_diffs = np.array([d[1] for d in raw_diffs])
    max_diff = float(np.percentile(all_diffs, 98)) if len(all_diffs) > 10 else 1.0
    max_diff = max(max_diff, 0.01)  # Avoid division by zero

    # Smooth with moving average
    smoothed = np.convolve(
        all_diffs / max_diff,
        np.ones(MOTION_WINDOW) / MOTION_WINDOW,
        mode="same",
    )
    smoothed = np.clip(smoothed, 0.0, 1.0)

    # Build frames
    frames: List[MotionFrame] = []
    for i, (time, raw, is_pan) in enumerate(raw_diffs):
        frames.append(MotionFrame(
            time=time,
            intensity=float(smoothed[i]),
            is_camera_pan=is_pan,
            raw_diff=raw,
        ))

    # Summary stats
    intensities = [f.intensity for f in frames]
    mean_motion = float(np.mean(intensities))
    peak_motion = float(np.max(intensities))
    high_motion_ratio = sum(1 for i in intensities if i > mean_motion) / len(intensities)

    profile = MotionProfile(
        frames=frames,
        duration=duration,
        mean_motion=mean_motion,
        peak_motion=peak_motion,
        high_motion_ratio=high_motion_ratio,
    )

    print(
        f"[motion] Analyzed {duration:.0f}s at {ANALYSIS_FPS}fps: "
        f"mean={mean_motion:.3f} peak={peak_motion:.3f} "
        f"high_motion={high_motion_ratio:.0%}",
        flush=True,
    )

    return profile
