"""Object Detector — detects objects, equipment, and visual elements in keyframes.

For every keyframe, detects:
    - People, vehicles, animals
    - Sports equipment (ball, goalpost, scoreboard)
    - Logos, text overlays
    - Actions (celebration, running, sitting)
    - Colors (jersey colors, team identification)

Supports two modes:
    1. Vision model: Full object detection via LLM vision API
    2. Heuristic: Lightweight OpenCV-based detection (faces, motion blobs)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .keyframe_selector import Keyframe

logger = logging.getLogger(__name__)


@dataclass
class DetectedVisualObject:
    """A single detected object in a frame."""
    timestamp: float = 0.0
    label: str = ""
    category: str = ""  # person, vehicle, animal, equipment, text, logo, etc.
    confidence: float = 0.0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h (normalized 0-1)
    attributes: Dict[str, str] = field(default_factory=dict)  # color, action, etc.
    track_id: Optional[int] = None


@dataclass
class FrameObjects:
    """All detected objects in a single frame."""
    timestamp: float = 0.0
    objects: List[DetectedVisualObject] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)  # celebrating, running, etc.
    dominant_colors: List[str] = field(default_factory=list)
    text_visible: List[str] = field(default_factory=list)
    person_count: int = 0


# Object categories for structured detection
OBJECT_CATEGORIES = {
    "person": ["person", "player", "referee", "goalkeeper", "crowd"],
    "vehicle": ["car", "motorcycle", "bicycle", "bus", "truck", "boat"],
    "animal": ["dog", "cat", "horse", "bird", "fish"],
    "sports_equipment": [
        "ball", "football", "basketball", "tennis_racket",
        "goalpost", "net", "bat", "helmet",
    ],
    "furniture": ["chair", "table", "desk", "sofa", "bed"],
    "electronics": ["screen", "monitor", "phone", "camera", "microphone"],
    "text_overlay": ["scoreboard", "logo", "subtitle", "watermark", "title_card"],
    "nature": ["tree", "flower", "mountain", "ocean", "sky"],
}

ACTIONS = [
    "celebrating", "running", "sitting", "standing", "walking",
    "jumping", "falling", "fighting", "dancing", "talking",
    "pointing", "waving", "hugging", "kicking", "throwing",
    "shooting", "driving", "swimming", "cooking", "eating",
]


class ObjectDetector:
    """Detects objects and actions in video keyframes.

    Usage:
        detector = ObjectDetector(vision_fn=my_vision_model)
        results = detector.detect_batch(keyframes)
    """

    def __init__(self, vision_fn: Optional[Callable] = None) -> None:
        """Initialize the object detector.

        Args:
            vision_fn: Optional vision model callable.
                Signature: (image: np.ndarray, prompt: str) -> str
        """
        self._vision_fn = vision_fn

    def detect(self, keyframe: Keyframe) -> FrameObjects:
        """Detect objects in a single keyframe.

        Args:
            keyframe: The keyframe to analyze.

        Returns:
            FrameObjects with all detected objects.
        """
        if self._vision_fn is not None:
            return self._detect_with_vision(keyframe)
        return self._detect_heuristic(keyframe)

    def detect_batch(self, keyframes: List[Keyframe]) -> List[FrameObjects]:
        """Detect objects in multiple keyframes.

        Args:
            keyframes: List of keyframes to analyze.

        Returns:
            List of FrameObjects (same order as input).
        """
        results: List[FrameObjects] = []
        for kf in keyframes:
            try:
                result = self.detect(kf)
                results.append(result)
            except Exception as e:
                logger.warning("Object detection failed at %.1fs: %s", kf.timestamp, e)
                results.append(FrameObjects(timestamp=kf.timestamp))
        return results

    # -----------------------------------------------------------------
    # Vision model detection
    # -----------------------------------------------------------------

    def _detect_with_vision(self, keyframe: Keyframe) -> FrameObjects:
        """Use vision model for rich object detection."""
        import json
        import re

        prompt = (
            "Analyze this video frame. List all visible objects, people, and actions.\n"
            "Respond ONLY with JSON:\n"
            "{\n"
            '  "objects": [\n'
            '    {"label": "person", "category": "person", "confidence": 0.95, '
            '"attributes": {"action": "celebrating", "color": "red jersey"}}\n'
            "  ],\n"
            '  "actions": ["celebrating", "running"],\n'
            '  "dominant_colors": ["red", "green", "white"],\n'
            '  "text_visible": ["GOAL", "2-1"],\n'
            '  "person_count": 5\n'
            "}\n"
            "Categories: person, vehicle, animal, sports_equipment, furniture, "
            "electronics, text_overlay, nature.\n"
            "Be specific with labels (e.g., 'football' not just 'ball')."
        )

        try:
            raw = self._vision_fn(keyframe.image, prompt)
            text = raw.strip()
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                data = json.loads(text[start:end + 1])
            else:
                data = json.loads(text)

            objects: List[DetectedVisualObject] = []
            for obj in data.get("objects", []):
                objects.append(DetectedVisualObject(
                    timestamp=keyframe.timestamp,
                    label=obj.get("label", "unknown"),
                    category=obj.get("category", ""),
                    confidence=float(obj.get("confidence", 0.5)),
                    attributes=obj.get("attributes", {}),
                ))

            return FrameObjects(
                timestamp=keyframe.timestamp,
                objects=objects,
                actions=data.get("actions", []),
                dominant_colors=data.get("dominant_colors", []),
                text_visible=data.get("text_visible", []),
                person_count=int(data.get("person_count", 0)),
            )

        except Exception as e:
            logger.warning("Vision object detection failed: %s", e)
            return self._detect_heuristic(keyframe)

    # -----------------------------------------------------------------
    # Heuristic fallback
    # -----------------------------------------------------------------

    def _detect_heuristic(self, keyframe: Keyframe) -> FrameObjects:
        """Detect objects using OpenCV heuristics (no model needed).

        Detects:
            - People (skin tone + face cascade)
            - Dominant colors
            - High-contrast text regions
        """
        import cv2

        img = keyframe.image
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        objects: List[DetectedVisualObject] = []
        h_img, w_img = img.shape[:2]

        # Face/person detection
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=4, minSize=(25, 25)
            )
            for (x, y, w, h) in faces:
                objects.append(DetectedVisualObject(
                    timestamp=keyframe.timestamp,
                    label="person",
                    category="person",
                    confidence=0.6,
                    bbox=(x / w_img, y / h_img, w / w_img, h / h_img),
                ))
        except Exception:
            pass

        person_count = len(objects)

        # Dominant colors
        dominant_colors = self._extract_dominant_colors(img)

        # Text detection (MSER-based)
        text_visible: List[str] = []
        try:
            mser = cv2.MSER_create()
            regions, _ = mser.detectRegions(gray)
            if len(regions) > 20:
                text_visible.append("[text_detected]")
                objects.append(DetectedVisualObject(
                    timestamp=keyframe.timestamp,
                    label="text_overlay",
                    category="text_overlay",
                    confidence=0.4,
                ))
        except Exception:
            pass

        # Ball detection (circular object in green field)
        green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
        green_ratio = float(np.count_nonzero(green_mask)) / green_mask.size
        if green_ratio > 0.25:
            # Likely sports field — look for circular objects
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, 1, 50,
                param1=100, param2=30, minRadius=5, maxRadius=40,
            )
            if circles is not None:
                objects.append(DetectedVisualObject(
                    timestamp=keyframe.timestamp,
                    label="ball",
                    category="sports_equipment",
                    confidence=0.35,
                ))

        # Infer actions from context
        actions: List[str] = []
        if keyframe.has_motion:
            actions.append("moving")
        if person_count > 3:
            actions.append("group_activity")

        return FrameObjects(
            timestamp=keyframe.timestamp,
            objects=objects,
            actions=actions,
            dominant_colors=dominant_colors,
            text_visible=text_visible,
            person_count=person_count,
        )

    @staticmethod
    def _extract_dominant_colors(img: np.ndarray, k: int = 3) -> List[str]:
        """Extract dominant colors using k-means clustering."""
        import cv2

        # Reshape and convert to float
        pixels = img.reshape(-1, 3).astype(np.float32)

        # Subsample for speed
        if len(pixels) > 5000:
            indices = np.random.choice(len(pixels), 5000, replace=False)
            pixels = pixels[indices]

        # K-means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )

        # Convert BGR centers to color names
        color_names: List[str] = []
        for center in centers:
            b, g, r = int(center[0]), int(center[1]), int(center[2])
            name = _bgr_to_color_name(b, g, r)
            if name not in color_names:
                color_names.append(name)

        return color_names


def _bgr_to_color_name(b: int, g: int, r: int) -> str:
    """Convert BGR values to a human-readable color name."""
    # Simple color classification
    if r > 180 and g < 80 and b < 80:
        return "red"
    elif r < 80 and g > 180 and b < 80:
        return "green"
    elif r < 80 and g < 80 and b > 180:
        return "blue"
    elif r > 180 and g > 180 and b < 80:
        return "yellow"
    elif r > 180 and g > 100 and b < 80:
        return "orange"
    elif r > 150 and g < 80 and b > 150:
        return "purple"
    elif r > 200 and g > 200 and b > 200:
        return "white"
    elif r < 50 and g < 50 and b < 50:
        return "black"
    elif abs(r - g) < 30 and abs(g - b) < 30 and r > 80 and r < 180:
        return "gray"
    elif r > 100 and g > 150 and b < 80:
        return "lime"
    elif r < 80 and g > 150 and b > 150:
        return "cyan"
    elif r > 150 and g > 100 and b > 80:
        return "beige"
    else:
        return "mixed"
