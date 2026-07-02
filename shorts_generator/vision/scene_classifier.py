"""Scene Classifier — determines the environment and setting of each keyframe.

For every keyframe, classifies:
    - Environment: indoor, outdoor, stadium, office, street, forest, beach, etc.
    - Crowd presence and density
    - Lighting conditions
    - Weather (outdoor scenes)
    - Camera angle/type
    - Mood/atmosphere

This uses a pluggable vision model interface. When no vision model is
available, falls back to lightweight heuristics (color/texture analysis).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .keyframe_selector import Keyframe

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment taxonomy
# ---------------------------------------------------------------------------

ENVIRONMENTS = [
    "indoor", "outdoor", "stadium", "office", "street", "forest",
    "beach", "studio", "stage", "gym", "kitchen", "classroom",
    "living_room", "car_interior", "underwater", "aerial", "unknown",
]

CAMERA_ANGLES = [
    "close_up", "medium_shot", "wide_shot", "aerial", "low_angle",
    "high_angle", "dutch_angle", "pov", "over_shoulder", "unknown",
]

LIGHTING_CONDITIONS = [
    "bright", "dim", "natural", "artificial", "mixed",
    "backlit", "spotlight", "neon", "golden_hour", "night",
]

MOODS = [
    "energetic", "calm", "tense", "celebratory", "dramatic",
    "humorous", "sad", "neutral", "chaotic", "peaceful",
]


@dataclass
class SceneClassification:
    """Visual classification of a single keyframe's scene."""
    timestamp: float = 0.0
    environment: str = "unknown"
    environment_confidence: float = 0.0
    crowd_present: bool = False
    crowd_density: str = "none"  # none / sparse / moderate / dense
    camera_angle: str = "unknown"
    lighting: str = "natural"
    mood: str = "neutral"
    weather: str = ""  # clear / cloudy / rainy / night / indoor
    motion_level: str = "low"  # low / medium / high
    is_replay: bool = False
    visual_tags: List[str] = field(default_factory=list)


class SceneClassifier:
    """Classifies the environment and setting of video keyframes.

    Supports two modes:
        1. Vision model mode: Uses LLM vision API for rich understanding
        2. Heuristic mode: Uses color/texture analysis as fallback

    Usage:
        classifier = SceneClassifier(vision_fn=my_vision_model)
        classifications = classifier.classify_batch(keyframes)
    """

    def __init__(
        self,
        vision_fn: Optional[Any] = None,
    ) -> None:
        """Initialize the scene classifier.

        Args:
            vision_fn: Optional vision model callable.
                Signature: (image: np.ndarray, prompt: str) -> str
        """
        self._vision_fn = vision_fn

    def classify(self, keyframe: Keyframe) -> SceneClassification:
        """Classify a single keyframe's scene.

        Args:
            keyframe: The keyframe to classify.

        Returns:
            SceneClassification with environment, crowd, lighting, etc.
        """
        if self._vision_fn is not None:
            return self._classify_with_vision(keyframe)
        return self._classify_heuristic(keyframe)

    def classify_batch(self, keyframes: List[Keyframe]) -> List[SceneClassification]:
        """Classify multiple keyframes.

        Args:
            keyframes: List of keyframes to classify.

        Returns:
            List of SceneClassification objects (same order as input).
        """
        results: List[SceneClassification] = []
        for kf in keyframes:
            try:
                result = self.classify(kf)
                results.append(result)
            except Exception as e:
                logger.warning("Scene classification failed at %.1fs: %s", kf.timestamp, e)
                results.append(SceneClassification(timestamp=kf.timestamp))
        return results

    # -----------------------------------------------------------------
    # Vision model classification
    # -----------------------------------------------------------------

    def _classify_with_vision(self, keyframe: Keyframe) -> SceneClassification:
        """Use vision model to classify the scene."""
        import json
        import re

        prompt = (
            "Analyze this video frame and respond ONLY with JSON:\n"
            "{\n"
            '  "environment": "one of: indoor, outdoor, stadium, office, street, '
            'forest, beach, studio, stage, gym, kitchen, classroom, living_room, '
            'car_interior, underwater, aerial, unknown",\n'
            '  "crowd_present": true/false,\n'
            '  "crowd_density": "none/sparse/moderate/dense",\n'
            '  "camera_angle": "one of: close_up, medium_shot, wide_shot, aerial, '
            'low_angle, high_angle, dutch_angle, pov, over_shoulder, unknown",\n'
            '  "lighting": "bright/dim/natural/artificial/mixed/backlit/spotlight/neon/golden_hour/night",\n'
            '  "mood": "energetic/calm/tense/celebratory/dramatic/humorous/sad/neutral/chaotic/peaceful",\n'
            '  "weather": "clear/cloudy/rainy/night/indoor",\n'
            '  "motion_level": "low/medium/high",\n'
            '  "is_replay": true/false,\n'
            '  "visual_tags": ["list", "of", "descriptive", "tags"]\n'
            "}"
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

            env = data.get("environment", "unknown")
            if env not in ENVIRONMENTS:
                env = "unknown"

            return SceneClassification(
                timestamp=keyframe.timestamp,
                environment=env,
                environment_confidence=0.85,
                crowd_present=bool(data.get("crowd_present", False)),
                crowd_density=data.get("crowd_density", "none"),
                camera_angle=data.get("camera_angle", "unknown"),
                lighting=data.get("lighting", "natural"),
                mood=data.get("mood", "neutral"),
                weather=data.get("weather", ""),
                motion_level=data.get("motion_level", "low"),
                is_replay=bool(data.get("is_replay", False)),
                visual_tags=data.get("visual_tags", []),
            )
        except Exception as e:
            logger.warning("Vision scene classification failed: %s", e)
            return self._classify_heuristic(keyframe)

    # -----------------------------------------------------------------
    # Heuristic fallback classification
    # -----------------------------------------------------------------

    def _classify_heuristic(self, keyframe: Keyframe) -> SceneClassification:
        """Classify scene using color/texture heuristics (no model needed).

        Analyzes:
            - Color distribution (green = outdoor/stadium, gray = office)
            - Brightness (dim = indoor, bright = outdoor)
            - Edge density (complex = crowd, simple = studio)
            - Skin tone presence (people)
        """
        import cv2

        img = keyframe.image
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Color analysis
        h, s, v = cv2.split(hsv)
        mean_brightness = float(np.mean(v))
        mean_saturation = float(np.mean(s))

        # Green ratio (grass/field detection)
        green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
        green_ratio = float(np.count_nonzero(green_mask)) / green_mask.size

        # Blue ratio (sky/water)
        blue_mask = cv2.inRange(hsv, (90, 40, 40), (130, 255, 255))
        blue_ratio = float(np.count_nonzero(blue_mask)) / blue_mask.size

        # Edge density (complexity)
        edges = cv2.Canny(gray, 80, 200)
        edge_density = float(np.count_nonzero(edges)) / edges.size

        # Skin tone detection
        skin_mask = cv2.inRange(hsv, (0, 30, 60), (25, 180, 255))
        skin_ratio = float(np.count_nonzero(skin_mask)) / skin_mask.size

        # Environment classification
        environment = "unknown"
        env_confidence = 0.3

        if green_ratio > 0.25:
            environment = "stadium" if edge_density > 0.08 else "outdoor"
            env_confidence = 0.5 + green_ratio
        elif blue_ratio > 0.3:
            environment = "beach" if mean_brightness > 150 else "outdoor"
            env_confidence = 0.4
        elif mean_brightness < 80:
            environment = "stage" if edge_density < 0.05 else "indoor"
            env_confidence = 0.35
        elif mean_brightness > 180 and mean_saturation < 40:
            environment = "office" if edge_density > 0.1 else "studio"
            env_confidence = 0.35
        elif edge_density > 0.15:
            environment = "street"
            env_confidence = 0.3

        # Crowd detection
        crowd_present = edge_density > 0.12 and skin_ratio > 0.05
        crowd_density = "none"
        if crowd_present:
            if skin_ratio > 0.15:
                crowd_density = "dense"
            elif skin_ratio > 0.08:
                crowd_density = "moderate"
            else:
                crowd_density = "sparse"

        # Camera angle heuristic
        camera_angle = "unknown"
        h_img, w_img = img.shape[:2]
        # If the subject is centered and fills frame → close_up
        center_region = gray[h_img // 4:3 * h_img // 4, w_img // 4:3 * w_img // 4]
        center_std = float(np.std(center_region))
        if skin_ratio > 0.2 and center_std < 40:
            camera_angle = "close_up"
        elif green_ratio > 0.4:
            camera_angle = "wide_shot"
        elif edge_density < 0.05:
            camera_angle = "wide_shot"

        # Lighting
        if mean_brightness > 170:
            lighting = "bright"
        elif mean_brightness < 60:
            lighting = "dim"
        else:
            lighting = "natural"

        # Motion level from keyframe metadata
        motion_level = "high" if keyframe.has_motion else "low"

        # Tags
        tags: List[str] = []
        if green_ratio > 0.2:
            tags.append("grass")
        if blue_ratio > 0.2:
            tags.append("sky")
        if skin_ratio > 0.1:
            tags.append("people")
        if crowd_present:
            tags.append("crowd")
        if edge_density > 0.15:
            tags.append("complex_scene")
        if mean_brightness > 180:
            tags.append("bright")
        if mean_brightness < 60:
            tags.append("dark")

        return SceneClassification(
            timestamp=keyframe.timestamp,
            environment=environment,
            environment_confidence=min(1.0, env_confidence),
            crowd_present=crowd_present,
            crowd_density=crowd_density,
            camera_angle=camera_angle,
            lighting=lighting,
            mood="energetic" if keyframe.has_motion else "neutral",
            weather="indoor" if environment in ("indoor", "office", "studio", "stage") else "clear",
            motion_level=motion_level,
            is_replay=False,
            visual_tags=tags,
        )
