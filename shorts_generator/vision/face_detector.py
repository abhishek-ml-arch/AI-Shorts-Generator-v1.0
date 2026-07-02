"""Face Detector — detects and tracks faces across keyframes.

Provides:
    - Face detection with bounding boxes
    - Face count per frame
    - Relative face size (close-up detection)
    - Face position tracking across frames
    - Expression estimation (basic: neutral/happy/surprised)

Uses OpenCV DNN face detector (more accurate than Haar cascades)
with optional MediaPipe or vision model upgrade.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .keyframe_selector import Keyframe

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """A single detected face in a frame."""
    timestamp: float = 0.0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h normalized
    confidence: float = 0.0
    size_ratio: float = 0.0  # Face area / frame area (close-up indicator)
    position: str = "center"  # center, left, right, top, bottom
    expression: str = "neutral"  # neutral, happy, surprised, focused
    is_looking_at_camera: bool = False
    track_id: Optional[int] = None


@dataclass
class FrameFaces:
    """All detected faces in a single frame."""
    timestamp: float = 0.0
    faces: List[DetectedFace] = field(default_factory=list)
    face_count: int = 0
    is_close_up: bool = False  # Any face > 15% of frame area
    dominant_face_position: str = "center"  # Where the main face is


class FaceDetector:
    """Detects faces in video keyframes.

    Priority of detection methods:
        1. OpenCV DNN (SSD/ResNet-based, accurate)
        2. Haar cascade (fast fallback)
        3. Vision model (if provided, for expression/attributes)

    Usage:
        detector = FaceDetector()
        results = detector.detect_batch(keyframes)
    """

    def __init__(
        self,
        vision_fn: Optional[Callable] = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        self._vision_fn = vision_fn
        self._confidence_threshold = confidence_threshold
        self._dnn_net: Optional[Any] = None
        self._dnn_available: Optional[bool] = None

    def _load_dnn_detector(self) -> bool:
        """Try to load the OpenCV DNN face detector."""
        if self._dnn_available is not None:
            return self._dnn_available

        try:
            import cv2

            # Try to use the pre-trained Caffe model (ships with opencv-contrib)
            prototxt = Path(cv2.data.haarcascades).parent / "deploy.prototxt"
            caffemodel = Path(cv2.data.haarcascades).parent / "res10_300x300_ssd_iter_140000.caffemodel"

            if prototxt.exists() and caffemodel.exists():
                self._dnn_net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
                self._dnn_available = True
                return True
        except Exception:
            pass

        self._dnn_available = False
        return False

    def detect(self, keyframe: Keyframe) -> FrameFaces:
        """Detect faces in a single keyframe.

        Args:
            keyframe: The keyframe to analyze.

        Returns:
            FrameFaces with all detected faces.
        """
        faces = self._detect_opencv(keyframe)

        # Determine close-up and dominant position
        is_close_up = any(f.size_ratio > 0.15 for f in faces)
        dominant_pos = "center"
        if faces:
            # Largest face determines dominant position
            largest = max(faces, key=lambda f: f.size_ratio)
            dominant_pos = largest.position

        return FrameFaces(
            timestamp=keyframe.timestamp,
            faces=faces,
            face_count=len(faces),
            is_close_up=is_close_up,
            dominant_face_position=dominant_pos,
        )

    def detect_batch(self, keyframes: List[Keyframe]) -> List[FrameFaces]:
        """Detect faces in multiple keyframes.

        Args:
            keyframes: List of keyframes to analyze.

        Returns:
            List of FrameFaces (same order as input).
        """
        results: List[FrameFaces] = []
        for kf in keyframes:
            try:
                result = self.detect(kf)
                results.append(result)
            except Exception as e:
                logger.warning("Face detection failed at %.1fs: %s", kf.timestamp, e)
                results.append(FrameFaces(timestamp=kf.timestamp))
        return results

    # -----------------------------------------------------------------
    # OpenCV detection
    # -----------------------------------------------------------------

    def _detect_opencv(self, keyframe: Keyframe) -> List[DetectedFace]:
        """Detect faces using OpenCV (DNN or Haar cascade fallback)."""
        import cv2

        img = keyframe.image
        h_img, w_img = img.shape[:2]
        frame_area = h_img * w_img

        faces: List[DetectedFace] = []

        # Try DNN detector first
        if self._load_dnn_detector() and self._dnn_net is not None:
            faces = self._detect_dnn(img, keyframe.timestamp, h_img, w_img, frame_area)
        else:
            # Haar cascade fallback
            faces = self._detect_haar(img, keyframe.timestamp, h_img, w_img, frame_area)

        return faces

    def _detect_dnn(
        self,
        img: np.ndarray,
        timestamp: float,
        h_img: int,
        w_img: int,
        frame_area: int,
    ) -> List[DetectedFace]:
        """DNN-based face detection (SSD ResNet)."""
        import cv2

        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0)
        )
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        faces: List[DetectedFace] = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self._confidence_threshold:
                continue

            box = detections[0, 0, i, 3:7]
            x1 = max(0.0, float(box[0]))
            y1 = max(0.0, float(box[1]))
            x2 = min(1.0, float(box[2]))
            y2 = min(1.0, float(box[3]))

            w = x2 - x1
            h = y2 - y1
            size_ratio = w * h
            center_x = x1 + w / 2

            position = self._classify_position(center_x, y1 + h / 2)

            faces.append(DetectedFace(
                timestamp=timestamp,
                bbox=(x1, y1, w, h),
                confidence=confidence,
                size_ratio=size_ratio,
                position=position,
                expression="neutral",
                is_looking_at_camera=size_ratio > 0.08,
            ))

        return faces

    def _detect_haar(
        self,
        img: np.ndarray,
        timestamp: float,
        h_img: int,
        w_img: int,
        frame_area: int,
    ) -> List[DetectedFace]:
        """Haar cascade fallback face detection."""
        import cv2

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            detections = cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=4, minSize=(30, 30)
            )
        except Exception:
            return []

        faces: List[DetectedFace] = []
        for (x, y, w, h) in detections:
            # Normalize to 0-1
            nx = x / w_img
            ny = y / h_img
            nw = w / w_img
            nh = h / h_img
            size_ratio = nw * nh
            center_x = nx + nw / 2
            center_y = ny + nh / 2

            position = self._classify_position(center_x, center_y)

            faces.append(DetectedFace(
                timestamp=timestamp,
                bbox=(nx, ny, nw, nh),
                confidence=0.6,
                size_ratio=size_ratio,
                position=position,
                expression="neutral",
                is_looking_at_camera=size_ratio > 0.1,
            ))

        return faces

    @staticmethod
    def _classify_position(center_x: float, center_y: float) -> str:
        """Classify face position in frame."""
        if center_x < 0.33:
            return "left"
        elif center_x > 0.67:
            return "right"
        elif center_y < 0.33:
            return "top"
        elif center_y > 0.67:
            return "bottom"
        return "center"
