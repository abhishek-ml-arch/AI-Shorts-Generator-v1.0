"""Scene detection via PySceneDetect or FFmpeg fallback.

Detects scene/shot boundaries in a video file. Each transcript segment
is annotated with its scene membership so the highlight refiner and
clipper never cut in the middle of a scene.

Priority:
  1. PySceneDetect (ContentDetector) — accurate, handles gradual transitions
  2. FFmpeg scene filter — fast fallback if scenedetect not installed
"""

import json
import logging
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SceneBoundary:
    """A detected scene/shot boundary."""
    timestamp: float         # Time in seconds where the cut occurs
    frame_number: int = 0    # Frame index (if available)
    score: float = 0.0       # Detection confidence/score
    scene_type: str = "cut"  # "cut" or "fade" or "dissolve"


@dataclass
class SceneInfo:
    """A contiguous scene between two boundaries."""
    index: int
    start: float
    end: float
    duration: float = 0.0

    def __post_init__(self):
        self.duration = self.end - self.start


def _detect_scenes_pyscenedetect(video_path: str) -> Optional[List[SceneBoundary]]:
    """Use PySceneDetect ContentDetector for accurate scene detection.

    Returns None if PySceneDetect is not available (triggers FFmpeg fallback).
    Returns an empty list if no scenes were detected (no fallback needed).
    """
    try:
        from scenedetect import open_video, SceneManager  # type: ignore
        from scenedetect.detectors import ContentDetector  # type: ignore
    except ImportError:
        return None

    logger.info("Scene detection: PySceneDetect ContentDetector")
    print("[scenes] Using PySceneDetect ContentDetector...", flush=True)

    try:
        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(
            threshold=27.0,       # Sensitivity (lower = more scenes detected)
            min_scene_len=15,     # Minimum frames per scene
        ))
        scene_manager.detect_scenes(video, show_progress=False)
        scene_list = scene_manager.get_scene_list()

        boundaries: List[SceneBoundary] = []
        for scene_start, scene_end in scene_list:
            # Each scene boundary is at the start of a new scene
            ts = scene_start.get_seconds()
            if ts > 0.0:  # Skip the very first frame
                boundaries.append(SceneBoundary(
                    timestamp=ts,
                    frame_number=scene_start.get_frames(),
                    score=1.0,
                    scene_type="cut",
                ))

        logger.info("PySceneDetect found %d scene boundaries", len(boundaries))
        return boundaries
    except Exception as e:
        logger.warning("PySceneDetect failed: %s", e)
        return None


def _detect_scenes_ffmpeg(video_path: str) -> List[SceneBoundary]:
    """Fallback: use FFmpeg's scene detection filter."""
    logger.info("Scene detection: FFmpeg scene filter (fallback)")
    print("[scenes] Using FFmpeg scene filter (fallback)...", flush=True)

    cmd = [
        "ffmpeg", "-hide_banner", "-i", video_path,
        "-vf", "select='gt(scene,0.3)',showinfo",
        "-f", "null", "-",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        logger.warning("FFmpeg scene detection failed: %s", e)
        return []

    # Parse showinfo output for timestamps
    boundaries: List[SceneBoundary] = []
    import re
    pattern = re.compile(r"pts_time:(\d+\.?\d*)")

    for line in result.stderr.split("\n"):
        if "pts_time:" in line:
            match = pattern.search(line)
            if match:
                ts = float(match.group(1))
                boundaries.append(SceneBoundary(
                    timestamp=ts,
                    score=0.8,
                    scene_type="cut",
                ))

    logger.info("FFmpeg found %d scene boundaries", len(boundaries))
    return boundaries


def detect_scenes(video_path: str) -> List[SceneBoundary]:
    """Detect scene boundaries in a video file.

    Tries PySceneDetect first, falls back to FFmpeg if not available.

    Args:
        video_path: Path to the video file.

    Returns:
        List of SceneBoundary objects sorted by timestamp.
    """
    # Try PySceneDetect first
    boundaries = _detect_scenes_pyscenedetect(video_path)
    if boundaries is not None:
        # PySceneDetect ran successfully (even if it found 0 cuts)
        if boundaries:
            print(f"[scenes] Detected {len(boundaries)} scene boundaries", flush=True)
        else:
            print("[scenes] No scene boundaries detected (single continuous scene)", flush=True)
        return sorted(boundaries, key=lambda b: b.timestamp)

    # Fallback to FFmpeg (PySceneDetect not installed)
    boundaries = _detect_scenes_ffmpeg(video_path)
    if boundaries:
        print(f"[scenes] Detected {len(boundaries)} scene boundaries", flush=True)
        return sorted(boundaries, key=lambda b: b.timestamp)

    print("[scenes] No scene boundaries detected (single continuous scene)", flush=True)
    return []


def build_scene_list(
    boundaries: List[SceneBoundary],
    video_duration: float,
) -> List[SceneInfo]:
    """Convert scene boundaries into a list of scene intervals.

    Args:
        boundaries: Sorted list of scene boundaries.
        video_duration: Total video duration in seconds.

    Returns:
        List of SceneInfo objects covering the full video.
    """
    scenes: List[SceneInfo] = []
    prev_time = 0.0

    for i, boundary in enumerate(boundaries):
        if boundary.timestamp > prev_time:
            scenes.append(SceneInfo(
                index=len(scenes),
                start=prev_time,
                end=boundary.timestamp,
            ))
        prev_time = boundary.timestamp

    # Final scene from last boundary to end
    if prev_time < video_duration:
        scenes.append(SceneInfo(
            index=len(scenes),
            start=prev_time,
            end=video_duration,
        ))

    return scenes


def get_scene_at(scenes: List[SceneInfo], time: float) -> Optional[SceneInfo]:
    """Find the scene that contains a given timestamp."""
    for scene in scenes:
        if scene.start <= time < scene.end:
            return scene
    # Edge case: time == video_duration
    if scenes and time >= scenes[-1].start:
        return scenes[-1]
    return None


def find_nearest_scene_boundary(
    boundaries: List[SceneBoundary],
    time: float,
    max_search: float = 5.0,
    direction: str = "nearest",
) -> Optional[float]:
    """Find the nearest scene boundary to a given time.

    Args:
        boundaries: Sorted scene boundaries.
        time: Target time.
        max_search: Maximum search distance in seconds.
        direction: "before", "after", or "nearest".

    Returns:
        Timestamp of the nearest boundary, or None if none within range.
    """
    best: Optional[float] = None
    best_dist = max_search + 1.0

    for b in boundaries:
        dist = abs(b.timestamp - time)
        if dist > max_search:
            if b.timestamp > time + max_search:
                break
            continue

        if direction == "before" and b.timestamp > time:
            continue
        if direction == "after" and b.timestamp < time:
            continue

        if dist < best_dist:
            best_dist = dist
            best = b.timestamp

    return best


def annotate_segments_with_scenes(
    segments: List[Dict],
    scenes: List[SceneInfo],
) -> List[Dict]:
    """Annotate each transcript segment with its scene index.

    Adds 'scene_index' key to each segment dict.
    """
    for seg in segments:
        mid_time = (seg["start"] + seg["end"]) / 2.0
        scene = get_scene_at(scenes, mid_time)
        seg["scene_index"] = scene.index if scene else 0
    return segments
