"""Local clipping: Multi-pass face-tracking reframe with FFmpeg rendering.

Architecture:
  Pass 1 — Read frames via OpenCV, detect face positions (MediaPipe primary, Haar fallback)
  Pass 2 — Smooth camera path (moving average + exponential smoothing + velocity limiting)
  Pass 3 — Generate per-frame crop coordinates
  Pass 4 — Render final output with FFmpeg (h264_nvenc if NVIDIA available, else libx264)

OpenCV is used ONLY for frame reading and face detection.
Final encoding is ALWAYS done by FFmpeg to preserve maximum quality.
Output target: 1080x1920 (9:16) or as source allows.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import LOCAL_OUTPUT_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Smoothing parameters for camera path
SMOOTHING_WINDOW: int = 15             # Moving average window (frames)
EMA_ALPHA: float = 0.06               # Exponential moving average alpha (lower = smoother)
MAX_VELOCITY_PX_PER_FRAME: float = 6.0  # Maximum camera movement per frame (pixels at source res)
DETECTION_INTERVAL: int = 3            # Detect face every N frames (performance vs accuracy)
FACE_CONFIDENCE_THRESHOLD: float = 0.5
HOLD_FRAMES_AFTER_LOSS: int = 30       # Hold last position this many frames after losing face

# Output quality
OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
VIDEO_BITRATE: str = "10M"
AUDIO_BITRATE: str = "192k"
CRF_VALUE: str = "17"
PRESET_CPU: str = "slow"
PRESET_GPU: str = "p7"  # NVENC quality preset (p1=fastest, p7=slowest/best)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FacePosition:
    """Normalized face center position (0.0 to 1.0 relative to frame)."""
    x: float  # center x, normalized
    y: float  # center y, normalized
    w: float  # face width, normalized
    h: float  # face height, normalized
    confidence: float = 1.0


@dataclass
class CameraPosition:
    """Absolute pixel position of crop window center."""
    x: float
    y: float


@dataclass
class CropRegion:
    """Per-frame crop region in source pixel coordinates."""
    x: int
    y: int
    w: int
    h: int


@dataclass
class VideoInfo:
    """Source video metadata extracted via ffprobe."""
    width: int
    height: int
    fps: float
    duration: float
    total_frames: int
    has_audio: bool
    codec: str = ""
    pix_fmt: str = ""


# ---------------------------------------------------------------------------
# GPU Detection
# ---------------------------------------------------------------------------

_NVENC_AVAILABLE: Optional[bool] = None


def has_nvenc() -> bool:
    """Cached check for NVIDIA h264_nvenc encoder availability via FFmpeg."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is None:
        _NVENC_AVAILABLE = _detect_nvenc()
        if _NVENC_AVAILABLE:
            logger.info("NVIDIA NVENC encoder detected — GPU acceleration enabled")
        else:
            logger.info("No NVENC detected — using libx264 CPU encoder")
    return _NVENC_AVAILABLE


def _detect_nvenc() -> bool:
    """Check if NVIDIA h264_nvenc encoder is available and functional."""
    try:
        # First check if ffmpeg lists the encoder
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10,
        )
        if "h264_nvenc" not in result.stdout:
            return False

        # Verify it actually works (driver might be missing/incompatible)
        # NVENC requires minimum 144x144 — use 256x256 for safe testing
        test_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.1:r=30",
            "-frames:v", "1",
            "-c:v", "h264_nvenc", "-f", "null", "-",
        ]
        test_result = subprocess.run(
            test_cmd, capture_output=True, text=True, timeout=10,
        )
        return test_result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


# ---------------------------------------------------------------------------
# Video probe
# ---------------------------------------------------------------------------

def _probe_video(path: str) -> VideoInfo:
    """Use ffprobe to extract video metadata without opening the file."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {result.stderr}")

    data = json.loads(result.stdout)
    video_stream: Optional[Dict] = None
    has_audio = False

    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and video_stream is None:
            video_stream = stream
        if stream.get("codec_type") == "audio":
            has_audio = True

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    width = int(video_stream["width"])
    height = int(video_stream["height"])

    # Parse FPS from r_frame_rate (e.g., "30000/1001")
    fps_str = video_stream.get("r_frame_rate", "30/1")
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 30.0
    else:
        fps = float(fps_str) or 30.0

    # Duration from stream or format
    duration = float(video_stream.get("duration", 0))
    if duration <= 0:
        duration = float(data.get("format", {}).get("duration", 0))

    total_frames = int(video_stream.get("nb_frames", 0))
    if total_frames <= 0:
        total_frames = int(fps * duration)

    codec = video_stream.get("codec_name", "")
    pix_fmt = video_stream.get("pix_fmt", "yuv420p")

    return VideoInfo(
        width=width, height=height, fps=fps,
        duration=duration, total_frames=total_frames,
        has_audio=has_audio, codec=codec, pix_fmt=pix_fmt,
    )


# ---------------------------------------------------------------------------
# Face Detection — MediaPipe primary, Haar Cascade fallback
# ---------------------------------------------------------------------------

# MediaPipe model management
_MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/latest/"
    "blaze_face_short_range.tflite"
)


def _get_mediapipe_model_path() -> str:
    """Ensure the MediaPipe face detection model is available locally.

    Downloads the blaze_face_short_range model on first use.
    Cached in LOCAL_OUTPUT_DIR/.models/
    """
    import urllib.request

    model_dir = os.path.join(LOCAL_OUTPUT_DIR, ".models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "blaze_face_short_range.tflite")

    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    logger.info("Downloading MediaPipe face detection model...")
    print("[clipper] Downloading MediaPipe face detection model (one-time)...", flush=True)
    try:
        urllib.request.urlretrieve(_MEDIAPIPE_MODEL_URL, model_path)
        logger.info("Model downloaded: %s", model_path)
    except Exception as e:
        # Clean up partial download
        if os.path.exists(model_path):
            os.remove(model_path)
        raise RuntimeError(
            f"Failed to download MediaPipe model: {e}\n"
            "Check your internet connection or manually download from:\n"
            f"  {_MEDIAPIPE_MODEL_URL}"
        ) from e

    return model_path


class FaceDetector:
    """Unified face detector: MediaPipe Tasks API primary, Haar Cascade fallback.

    Uses MediaPipe's blaze_face_short_range model via the Tasks API (>=0.10.14).
    Haar cascade is only used when MediaPipe cannot be loaded.
    """

    def __init__(self) -> None:
        self._mediapipe_detector: Optional[object] = None
        self._haar_cascade: Optional[object] = None
        self._use_mediapipe: bool = True
        self._frame_width: int = 0
        self._frame_height: int = 0
        self._init_detector()

    def _init_detector(self) -> None:
        """Try MediaPipe Tasks API first; fall back to Haar if unavailable."""
        try:
            import mediapipe as mp  # type: ignore

            model_path = _get_mediapipe_model_path()

            BaseOptions = mp.tasks.BaseOptions
            FaceDetectorClass = mp.tasks.vision.FaceDetector
            FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.IMAGE,
                min_detection_confidence=FACE_CONFIDENCE_THRESHOLD,
            )
            self._mediapipe_detector = FaceDetectorClass.create_from_options(options)
            logger.info("Face detection: MediaPipe Tasks API (blaze_face_short_range)")
        except (ImportError, Exception) as e:
            logger.warning("MediaPipe unavailable (%s), using Haar Cascade fallback", e)
            self._use_mediapipe = False
            self._init_haar()

    def _init_haar(self) -> None:
        """Initialize OpenCV Haar cascade as fallback detector."""
        try:
            import cv2  # type: ignore
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)
            if self._haar_cascade.empty():
                raise RuntimeError("Failed to load Haar cascade XML")
            logger.info("Face detection: Haar Cascade (fallback)")
        except ImportError as e:
            raise RuntimeError(
                "Either mediapipe or opencv-python is required for face detection.\n"
                "    pip install -r requirements-local.txt"
            ) from e

    def detect(self, frame: np.ndarray) -> Optional[FacePosition]:
        """Detect the most prominent face in a BGR frame.

        Returns normalized face position or None if no face found.
        """
        if self._use_mediapipe and self._mediapipe_detector is not None:
            return self._detect_mediapipe(frame)
        return self._detect_haar(frame)

    def _detect_mediapipe(self, frame: np.ndarray) -> Optional[FacePosition]:
        """Detect face using MediaPipe Tasks API."""
        import cv2  # type: ignore
        import mediapipe as mp  # type: ignore

        h, w = frame.shape[:2]
        self._frame_width = w
        self._frame_height = h

        # Convert BGR to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._mediapipe_detector.detect(mp_image)

        if not result.detections:
            return None

        # Pick the detection with highest confidence
        best = max(result.detections, key=lambda d: d.categories[0].score)
        bbox = best.bounding_box
        confidence = best.categories[0].score

        # Convert pixel bbox to normalized coordinates
        cx = (bbox.origin_x + bbox.width / 2.0) / w
        cy = (bbox.origin_y + bbox.height / 2.0) / h
        nw = bbox.width / w
        nh = bbox.height / h

        return FacePosition(
            x=max(0.0, min(1.0, cx)),
            y=max(0.0, min(1.0, cy)),
            w=max(0.0, min(1.0, nw)),
            h=max(0.0, min(1.0, nh)),
            confidence=confidence,
        )

    def _detect_haar(self, frame: np.ndarray) -> Optional[FacePosition]:
        """Detect face using Haar Cascade (fallback)."""
        import cv2  # type: ignore

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        faces = self._haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=6,
            minSize=(max(60, w // 12), max(60, h // 12)),
        )

        if len(faces) == 0:
            return None

        # Pick the largest face
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx = (fx + fw / 2.0) / w
        cy = (fy + fh / 2.0) / h

        return FacePosition(
            x=cx, y=cy,
            w=fw / w, h=fh / h,
            confidence=0.8,
        )

    def close(self) -> None:
        """Release detector resources."""
        if self._mediapipe_detector is not None:
            self._mediapipe_detector.close()
            self._mediapipe_detector = None


# ---------------------------------------------------------------------------
# Pass 1: Face Detection (streaming frames via OpenCV)
# ---------------------------------------------------------------------------

def _pass1_detect_faces(
    video_path: str,
    video_info: VideoInfo,
    start_time: float,
    end_time: float,
) -> List[Optional[FacePosition]]:
    """Stream frames from the clip region, detect faces at DETECTION_INTERVAL.

    Returns a list with one entry per frame in the clip region.
    Detected frames have a FacePosition; skipped frames have None.
    Frames are NOT stored — only one frame buffer is used at a time.
    """
    import cv2  # type: ignore

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    start_frame = int(start_time * video_info.fps)
    end_frame = int(end_time * video_info.fps)
    total_clip_frames = max(1, end_frame - start_frame)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    detector = FaceDetector()
    positions: List[Optional[FacePosition]] = []

    try:
        for i in range(total_clip_frames):
            ret, frame = cap.read()
            if not ret:
                # Pad remaining with None if video ended early
                positions.extend([None] * (total_clip_frames - i))
                break

            if i % DETECTION_INTERVAL == 0:
                face = detector.detect(frame)
                positions.append(face)
            else:
                positions.append(None)
    finally:
        cap.release()
        detector.close()

    detected_count = sum(1 for p in positions if p is not None)
    logger.info(
        "Pass 1 complete: %d/%d frames had face detections (interval=%d)",
        detected_count, len(positions), DETECTION_INTERVAL,
    )
    return positions


# ---------------------------------------------------------------------------
# Pass 2: Smooth Camera Path
# ---------------------------------------------------------------------------

def _interpolate_positions(
    raw_positions: List[Optional[FacePosition]],
    src_width: int,
    src_height: int,
) -> List[CameraPosition]:
    """Convert sparse face detections into a dense camera position array.

    Strategy:
    - If a face is detected, use its center (converted to pixel coords).
    - If no face: hold last known position for HOLD_FRAMES_AFTER_LOSS frames,
      then drift toward center.
    - If no face was EVER detected, center the frame.
    """
    default_x = src_width / 2.0
    default_y = src_height / 2.0
    dense: List[CameraPosition] = []
    last_known: Optional[CameraPosition] = None
    frames_since_detection = 0

    for pos in raw_positions:
        if pos is not None:
            last_known = CameraPosition(
                x=pos.x * src_width,
                y=pos.y * src_height,
            )
            frames_since_detection = 0
            dense.append(CameraPosition(x=last_known.x, y=last_known.y))
        else:
            frames_since_detection += 1
            if last_known is None:
                # Never detected a face — center
                dense.append(CameraPosition(x=default_x, y=default_y))
            elif frames_since_detection <= HOLD_FRAMES_AFTER_LOSS:
                # Hold last known position
                dense.append(CameraPosition(x=last_known.x, y=last_known.y))
            else:
                # Slowly drift toward center
                drift_alpha = 0.01
                lk = dense[-1]
                nx = lk.x + drift_alpha * (default_x - lk.x)
                ny = lk.y + drift_alpha * (default_y - lk.y)
                dense.append(CameraPosition(x=nx, y=ny))

    return dense


def _apply_moving_average(
    positions: List[CameraPosition],
    window: int,
) -> List[CameraPosition]:
    """Apply centered moving average to smooth camera path.

    Edge-padded to avoid shrinking the array.
    """
    n = len(positions)
    if n == 0 or window < 2:
        return positions

    xs = np.array([p.x for p in positions], dtype=np.float64)
    ys = np.array([p.y for p in positions], dtype=np.float64)

    half = window // 2
    xs_padded = np.pad(xs, half, mode="edge")
    ys_padded = np.pad(ys, half, mode="edge")

    kernel = np.ones(window, dtype=np.float64) / window
    xs_smooth = np.convolve(xs_padded, kernel, mode="valid")[:n]
    ys_smooth = np.convolve(ys_padded, kernel, mode="valid")[:n]

    return [
        CameraPosition(x=float(xs_smooth[i]), y=float(ys_smooth[i]))
        for i in range(n)
    ]


def _apply_ema(positions: List[CameraPosition], alpha: float) -> List[CameraPosition]:
    """Apply exponential moving average for additional temporal smoothing."""
    if not positions:
        return positions

    smoothed: List[CameraPosition] = [positions[0]]
    for i in range(1, len(positions)):
        prev = smoothed[-1]
        curr = positions[i]
        sx = prev.x + alpha * (curr.x - prev.x)
        sy = prev.y + alpha * (curr.y - prev.y)
        smoothed.append(CameraPosition(x=sx, y=sy))

    return smoothed


def _apply_velocity_limit(
    positions: List[CameraPosition],
    max_velocity: float,
) -> List[CameraPosition]:
    """Clamp frame-to-frame movement to prevent sudden jumps.

    Uses proportional damping: the further over the limit, the more
    aggressively clamped, but still moves in the correct direction.
    """
    if not positions:
        return positions

    clamped: List[CameraPosition] = [positions[0]]
    for i in range(1, len(positions)):
        prev = clamped[-1]
        curr = positions[i]
        dx = curr.x - prev.x
        dy = curr.y - prev.y
        dist = (dx * dx + dy * dy) ** 0.5

        if dist > max_velocity:
            scale = max_velocity / dist
            dx *= scale
            dy *= scale

        clamped.append(CameraPosition(x=prev.x + dx, y=prev.y + dy))

    return clamped


def _apply_bidirectional_ema(
    positions: List[CameraPosition],
    alpha: float,
) -> List[CameraPosition]:
    """Forward-backward EMA pass to eliminate lag from single-direction EMA.

    This gives zero-phase smoothing: no temporal shift in camera movement.
    """
    if len(positions) < 3:
        return positions

    # Forward pass
    forward: List[CameraPosition] = [positions[0]]
    for i in range(1, len(positions)):
        prev = forward[-1]
        curr = positions[i]
        sx = prev.x + alpha * (curr.x - prev.x)
        sy = prev.y + alpha * (curr.y - prev.y)
        forward.append(CameraPosition(x=sx, y=sy))

    # Backward pass
    backward: List[CameraPosition] = [CameraPosition(x=0.0, y=0.0)] * len(positions)
    backward[-1] = positions[-1]
    for i in range(len(positions) - 2, -1, -1):
        nxt = backward[i + 1]
        curr = positions[i]
        sx = nxt.x + alpha * (curr.x - nxt.x)
        sy = nxt.y + alpha * (curr.y - nxt.y)
        backward[i] = CameraPosition(x=sx, y=sy)

    # Average forward and backward
    return [
        CameraPosition(
            x=(forward[i].x + backward[i].x) / 2.0,
            y=(forward[i].y + backward[i].y) / 2.0,
        )
        for i in range(len(positions))
    ]


def _pass2_smooth_path(
    raw_positions: List[Optional[FacePosition]],
    src_width: int,
    src_height: int,
) -> List[CameraPosition]:
    """Full smoothing pipeline:
    1. Interpolate sparse detections → dense pixel positions
    2. Moving average (removes high-frequency noise)
    3. Bidirectional EMA (zero-phase temporal smoothing, no lag)
    4. Velocity limiting (prevents sudden jumps)
    5. Final EMA pass (ensures velocity clamp didn't introduce jitter)
    """
    dense = _interpolate_positions(raw_positions, src_width, src_height)

    smoothed = _apply_moving_average(dense, SMOOTHING_WINDOW)
    smoothed = _apply_bidirectional_ema(smoothed, EMA_ALPHA)
    smoothed = _apply_velocity_limit(smoothed, MAX_VELOCITY_PX_PER_FRAME)
    # Final gentle EMA to smooth any micro-jitter from velocity clamping
    smoothed = _apply_ema(smoothed, EMA_ALPHA * 0.5)

    logger.info("Pass 2 complete: smoothed %d camera positions", len(smoothed))
    return smoothed


# ---------------------------------------------------------------------------
# Pass 3: Generate Crop Coordinates
# ---------------------------------------------------------------------------

def _compute_crop_dimensions(
    src_width: int,
    src_height: int,
    aspect_ratio: str,
) -> Tuple[int, int]:
    """Compute the largest crop that fits the source at the target aspect ratio.

    Returns (crop_w, crop_h) with even dimensions for codec compatibility.
    """
    try:
        aw_str, ah_str = aspect_ratio.split(":")
        target_ratio = float(aw_str) / float(ah_str)
    except (ValueError, ZeroDivisionError):
        target_ratio = 9.0 / 16.0

    # Determine crop based on which dimension is limiting
    if target_ratio < (src_width / src_height):
        # Height-limited: use full height, compute width
        crop_h = src_height
        crop_w = int(crop_h * target_ratio)
    else:
        # Width-limited: use full width, compute height
        crop_w = src_width
        crop_h = int(crop_w / target_ratio)

    # Ensure even dimensions
    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, crop_h - (crop_h % 2))

    return crop_w, crop_h


def _pass3_generate_crops(
    camera_positions: List[CameraPosition],
    src_width: int,
    src_height: int,
    aspect_ratio: str,
) -> Tuple[List[CropRegion], int, int]:
    """Convert smoothed camera positions into per-frame crop regions.

    Returns (crops, crop_w, crop_h).
    """
    crop_w, crop_h = _compute_crop_dimensions(src_width, src_height, aspect_ratio)
    crops: List[CropRegion] = []

    for pos in camera_positions:
        x = int(pos.x - crop_w / 2)
        y = int(pos.y - crop_h / 2)

        # Clamp to source boundaries
        x = max(0, min(src_width - crop_w, x))
        y = max(0, min(src_height - crop_h, y))

        crops.append(CropRegion(x=x, y=y, w=crop_w, h=crop_h))

    logger.info("Pass 3 complete: %d crop regions (%dx%d from %dx%d source)",
                len(crops), crop_w, crop_h, src_width, src_height)
    return crops, crop_w, crop_h


# ---------------------------------------------------------------------------
# Pass 4: FFmpeg Render
# ---------------------------------------------------------------------------

def _determine_output_resolution(
    crop_w: int,
    crop_h: int,
    aspect_ratio: str,
) -> Tuple[int, int]:
    """Determine final output resolution. Target 1080x1920 for 9:16.

    Never upscale: if source crop is smaller than target, use source dimensions.
    Always ensure even dimensions.
    """
    try:
        aw_str, ah_str = aspect_ratio.split(":")
        target_ratio = float(aw_str) / float(ah_str)
    except (ValueError, ZeroDivisionError):
        target_ratio = 9.0 / 16.0

    # Default targets based on common aspect ratios
    if abs(target_ratio - 9.0 / 16.0) < 0.01:
        target_w, target_h = OUTPUT_WIDTH, OUTPUT_HEIGHT
    elif abs(target_ratio - 1.0) < 0.01:
        target_w, target_h = 1080, 1080
    elif abs(target_ratio - 16.0 / 9.0) < 0.01:
        target_w, target_h = 1920, 1080
    else:
        # Generic: scale to 1080 on the shorter axis
        if target_ratio < 1.0:
            target_w = 1080
            target_h = int(target_w / target_ratio)
        else:
            target_h = 1080
            target_w = int(target_h * target_ratio)

    # Never upscale
    if crop_w < target_w or crop_h < target_h:
        out_w = min(crop_w, target_w)
        out_h = min(crop_h, target_h)
    else:
        out_w = target_w
        out_h = target_h

    # Ensure even
    out_w -= out_w % 2
    out_h -= out_h % 2

    return out_w, out_h


def _build_cropdetect_filter(
    crops: List[CropRegion],
    crop_w: int,
    crop_h: int,
    fps: float,
    output_w: int,
    output_h: int,
) -> Tuple[str, Optional[str]]:
    """Build FFmpeg filter and optional cropdata file for dynamic pan.

    For clips with minimal camera movement (static crop), returns a simple
    crop filter with no auxiliary file.

    For dynamic crops, writes per-frame crop coordinates to a temporary
    text file and builds a filter using FFmpeg's sendcmd mechanism.

    Returns (filter_string, optional_temp_dir_path).
    """
    xs = [c.x for c in crops]
    ys = [c.y for c in crops]
    x_range = max(xs) - min(xs) if xs else 0
    y_range = max(ys) - min(ys) if ys else 0

    # Determine if the crop is effectively static
    is_static = x_range <= 4 and y_range <= 4

    if is_static:
        # Static crop — use average position
        avg_x = int(sum(xs) / len(xs))
        avg_y = int(sum(ys) / len(ys))
        vf = f"crop={crop_w}:{crop_h}:{avg_x}:{avg_y}"
    else:
        # Dynamic crop via sendcmd
        # Create temporary directory for the sendcmd script
        tmp_dir = tempfile.mkdtemp(prefix="shorts_crop_")
        sendcmd_path = os.path.join(tmp_dir, "crop_commands.txt")

        # Write sendcmd script with keyframe intervals for smooth interpolation
        keyframe_interval = max(1, min(5, int(fps / 6)))
        with open(sendcmd_path, "w") as f:
            for i in range(0, len(crops), keyframe_interval):
                t = i / fps
                crop = crops[i]
                f.write(f"{t:.6f} [enter] crop x {crop.x};\n")
                f.write(f"{t:.6f} [enter] crop y {crop.y};\n")

        escaped_path = sendcmd_path.replace("\\", "/").replace(":", "\\:")
        vf = (
            f"sendcmd=f='{escaped_path}',"
            f"crop={crop_w}:{crop_h}:{crops[0].x}:{crops[0].y}"
        )

        # Scale to output resolution with high-quality Lanczos
        if output_w != crop_w or output_h != crop_h:
            vf += f",scale={output_w}:{output_h}:flags=lanczos+accurate_rnd"
        vf += ",format=yuv420p"

        return vf, tmp_dir

    # Scale to output resolution with high-quality Lanczos
    if output_w != crop_w or output_h != crop_h:
        vf += f",scale={output_w}:{output_h}:flags=lanczos+accurate_rnd"
    vf += ",format=yuv420p"

    return vf, None


def _build_encoder_args(use_gpu: bool) -> List[str]:
    """Build FFmpeg encoder arguments for either NVENC or libx264."""
    if use_gpu:
        return [
            "-c:v", "h264_nvenc",
            "-preset", PRESET_GPU,
            "-rc", "vbr",
            "-cq", CRF_VALUE,
            "-b:v", VIDEO_BITRATE,
            "-maxrate", "12M",
            "-bufsize", "16M",
            "-profile:v", "high",
            "-level", "5.1",
            "-spatial_aq", "1",
            "-temporal_aq", "1",
            "-rc-lookahead", "32",
        ]
    else:
        return [
            "-c:v", "libx264",
            "-preset", PRESET_CPU,
            "-crf", CRF_VALUE,
            "-b:v", VIDEO_BITRATE,
            "-maxrate", "12M",
            "-bufsize", "16M",
            "-profile:v", "high",
            "-level", "5.1",
            "-x264-params",
            "ref=5:bframes=3:b-adapt=2:direct=auto:me=umh:subme=8:trellis=2",
        ]


def _pass4_render(
    video_path: str,
    crops: List[CropRegion],
    crop_w: int,
    crop_h: int,
    video_info: VideoInfo,
    start_time: float,
    end_time: float,
    output_path: str,
    aspect_ratio: str,
) -> str:
    """Render the final clip using FFmpeg with dynamic crop.

    All encoding is done by FFmpeg — OpenCV never touches the output.
    Returns the absolute path to the rendered file.
    """
    output_w, output_h = _determine_output_resolution(crop_w, crop_h, aspect_ratio)
    use_gpu = has_nvenc()

    tmp_dir: Optional[str] = None

    try:
        vf, tmp_dir = _build_cropdetect_filter(
            crops, crop_w, crop_h, video_info.fps, output_w, output_h,
        )

        # Build FFmpeg command
        cmd: List[str] = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            # Input seeking (fast, keyframe-based)
            "-ss", f"{start_time:.6f}",
            "-i", video_path,
            "-t", f"{end_time - start_time:.6f}",
            # Video filter
            "-vf", vf,
        ]

        # Encoder args
        cmd.extend(_build_encoder_args(use_gpu))

        # Audio
        if video_info.has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ac", "2"])
        else:
            cmd.extend(["-an"])

        # Output settings
        cmd.extend([
            "-movflags", "+faststart",
            "-map_metadata", "-1",  # Strip metadata
            output_path,
        ])

        logger.info("Pass 4: Rendering with %s → %s (%dx%d)",
                    "NVENC" if use_gpu else "libx264", output_path, output_w, output_h)
        logger.debug("FFmpeg command: %s", " ".join(cmd))

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg render failed (exit {result.returncode}):\n{result.stderr}"
            )

    finally:
        # Clean up temp sendcmd script
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not os.path.exists(output_path):
        raise RuntimeError(f"FFmpeg completed but output file missing: {output_path}")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info("Pass 4 complete: %s (%.1f MB)", output_path, file_size_mb)
    return output_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def crop_clip_local(
    video_path: str,
    start_time: float,
    end_time: float,
    aspect_ratio: str = "9:16",
    output_path: Optional[str] = None,
) -> str:
    """Crop a single clip from a video with face-tracked reframing.

    This is the main single-clip entry point. Runs the full 4-pass pipeline:
      1. Detect faces
      2. Smooth camera path
      3. Generate crop coordinates
      4. Render with FFmpeg

    Args:
        video_path: Path to source video file.
        start_time: Start time in seconds.
        end_time: End time in seconds.
        aspect_ratio: Target aspect ratio (e.g., "9:16", "1:1").
        output_path: Optional output path. Auto-generated if None.

    Returns:
        Absolute path to the rendered short clip.
    """
    # Validate inputs
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if end_time <= start_time:
        raise ValueError(
            f"end_time ({end_time}) must be greater than start_time ({start_time})"
        )

    # Probe source video
    video_info = _probe_video(video_path)
    logger.info(
        "Source: %dx%d @ %.2f fps, %.1fs, audio=%s, codec=%s",
        video_info.width, video_info.height, video_info.fps,
        video_info.duration, video_info.has_audio, video_info.codec,
    )

    # Clamp times to video duration
    start_time = max(0.0, min(start_time, video_info.duration))
    end_time = max(start_time + 0.1, min(end_time, video_info.duration))

    # Generate output path
    if output_path is None:
        out_dir = LOCAL_OUTPUT_DIR
        os.makedirs(out_dir, exist_ok=True)
        stem = Path(video_path).stem
        clip_name = f"{stem}_short_{start_time:.0f}_{end_time:.0f}.mp4"
        output_path = os.path.join(out_dir, clip_name)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # === Pass 1: Face Detection ===
    print(
        f"[clipper] Pass 1: Detecting faces ({start_time:.1f}s → {end_time:.1f}s)...",
        flush=True,
    )
    raw_positions = _pass1_detect_faces(video_path, video_info, start_time, end_time)

    # === Pass 2: Smooth Camera Path ===
    print("[clipper] Pass 2: Smoothing camera path...", flush=True)
    camera_positions = _pass2_smooth_path(
        raw_positions, video_info.width, video_info.height,
    )

    # === Pass 3: Generate Crop Coordinates ===
    print("[clipper] Pass 3: Computing crop regions...", flush=True)
    crops, crop_w, crop_h = _pass3_generate_crops(
        camera_positions, video_info.width, video_info.height, aspect_ratio,
    )

    # === Pass 4: FFmpeg Render ===
    print(
        f"[clipper] Pass 4: Rendering ({os.path.basename(output_path)})...",
        flush=True,
    )
    rendered_path = _pass4_render(
        video_path, crops, crop_w, crop_h,
        video_info, start_time, end_time,
        output_path, aspect_ratio,
    )

    print(f"[clipper] Done: {rendered_path}", flush=True)
    return rendered_path


def crop_highlights_local(
    video_path: str,
    highlights: List[Dict],
    aspect_ratio: str = "9:16",
) -> List[Dict]:
    """Crop multiple highlights from a video with face-tracked reframing.

    This is the batch entry point called by the pipeline. Processes each
    highlight sequentially through the 4-pass pipeline.

    Args:
        video_path: Path to source video file.
        highlights: List of highlight dicts with at least 'start_time' and 'end_time'.
        aspect_ratio: Target aspect ratio (e.g., "9:16").

    Returns:
        List of highlight dicts with 'clip_url' (local path) added.
        Failed clips get clip_url=None and an 'error' key.
    """
    out: List[Dict] = []

    for i, h in enumerate(highlights, 1):
        title = h.get("title", "(untitled)")
        start = float(h.get("start_time", 0))
        end = float(h.get("end_time", 0))

        print(f"\n[clipper] === Clip {i}/{len(highlights)}: {title} ===", flush=True)
        print(f"[clipper] Time: {start:.1f}s → {end:.1f}s ({end - start:.1f}s)", flush=True)

        try:
            clip_path = crop_clip_local(
                video_path,
                start_time=start,
                end_time=end,
                aspect_ratio=aspect_ratio,
            )
            out.append({**h, "clip_url": clip_path})
        except Exception as e:
            logger.error("Clip %d/%d failed: %s", i, len(highlights), e, exc_info=True)
            print(f"[clipper] Clip {i} FAILED: {e}", flush=True)
            out.append({**h, "clip_url": None, "error": str(e)})

    successful = sum(1 for x in out if x.get("clip_url"))
    print(
        f"\n[clipper] Batch complete: {successful}/{len(highlights)} clips rendered",
        flush=True,
    )
    return out
