"""Watermark Detector — detects persistent watermarks and logos.

Identifies:
    - Channel watermarks (persistent corner text/logo)
    - Broadcast logos (FIFA, UEFA, ESPN, Sky Sports, etc.)
    - Recording watermarks (dates, camera IDs)

Features:
    - Persistence tracking (watermarks appear in >70% of frames)
    - Position detection (which corner)
    - Opacity estimation
    - Known logo matching
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .text_detector import TextDetection, TextRegion

logger = logging.getLogger(__name__)


# Known broadcast logos/networks
KNOWN_LOGOS: Dict[str, str] = {
    "fifa": "sports_org",
    "uefa": "sports_org",
    "premier league": "competition",
    "la liga": "competition",
    "serie a": "competition",
    "bundesliga": "competition",
    "ligue 1": "competition",
    "champions league": "competition",
    "espn": "network",
    "fox": "network",
    "sky": "network",
    "sky sports": "network",
    "nbc": "network",
    "bbc": "network",
    "bt sport": "network",
    "dazn": "network",
    "bein": "network",
    "bein sports": "network",
    "cbs": "network",
    "paramount": "network",
    "tnt": "network",
    "abc": "network",
}


@dataclass
class WatermarkInfo:
    """A detected persistent watermark or logo."""
    text: str = ""
    position: str = ""  # top_left, top_right, bottom_left, bottom_right, center
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    persistence: float = 0.0  # Fraction of frames where this appears [0-1]
    opacity_estimate: float = 1.0  # Estimated opacity [0-1]
    category: str = ""  # channel, network, recording, logo
    first_seen: float = 0.0
    last_seen: float = 0.0
    confidence: float = 0.0


@dataclass
class LogoDetection:
    """A detected broadcast logo."""
    name: str = ""
    category: str = ""  # sports_org, competition, network
    timestamp: float = 0.0
    position: str = ""
    confidence: float = 0.0


class WatermarkDetector:
    """Detects persistent watermarks and broadcast logos.

    Tracks text that appears consistently across frames to identify
    watermarks vs. transient overlays.

    Usage:
        detector = WatermarkDetector()
        result = detector.analyze(text_detections)
    """

    def __init__(
        self,
        persistence_threshold: float = 0.5,
        min_frames: int = 3,
    ) -> None:
        """Initialize watermark detector.

        Args:
            persistence_threshold: Min fraction of frames for watermark.
            min_frames: Minimum frames to track before declaring watermark.
        """
        self._persistence_threshold = persistence_threshold
        self._min_frames = min_frames

    def analyze(
        self, detections: List[TextDetection]
    ) -> Dict[str, List[Any]]:
        """Analyze text detections across frames to find watermarks and logos.

        Args:
            detections: TextDetection results from multiple frames.

        Returns:
            Dict with keys: watermarks, logos
        """
        if not detections or len(detections) < self._min_frames:
            return {"watermarks": [], "logos": []}

        # Track text occurrences by position
        text_tracker: Dict[str, Dict[str, Any]] = {}

        for detection in detections:
            for region in detection.regions:
                if not region.text.strip():
                    continue

                key = self._make_tracking_key(region)
                if key not in text_tracker:
                    text_tracker[key] = {
                        "text": region.text,
                        "position": region.position,
                        "bbox": region.bbox,
                        "count": 0,
                        "first_seen": detection.timestamp,
                        "last_seen": detection.timestamp,
                        "confidences": [],
                    }

                text_tracker[key]["count"] += 1
                text_tracker[key]["last_seen"] = detection.timestamp
                text_tracker[key]["confidences"].append(region.confidence)

        total_frames = len(detections)
        watermarks: List[WatermarkInfo] = []
        logos: List[LogoDetection] = []

        for key, info in text_tracker.items():
            persistence = info["count"] / total_frames

            # Check for known logos
            logo = self._check_known_logo(info["text"])
            if logo:
                logos.append(LogoDetection(
                    name=logo[0],
                    category=logo[1],
                    timestamp=info["first_seen"],
                    position=info["position"],
                    confidence=persistence,
                ))

            # Check persistence threshold for watermarks
            if persistence >= self._persistence_threshold:
                avg_conf = (
                    sum(info["confidences"]) / len(info["confidences"])
                    if info["confidences"] else 0.0
                )

                position = self._classify_corner_position(info["bbox"])
                category = self._classify_watermark_category(info["text"], position)

                # Estimate opacity (lower confidence = more transparent)
                opacity = min(1.0, avg_conf * 1.5)

                watermarks.append(WatermarkInfo(
                    text=info["text"],
                    position=position,
                    bbox=info["bbox"],
                    persistence=persistence,
                    opacity_estimate=opacity,
                    category=category,
                    first_seen=info["first_seen"],
                    last_seen=info["last_seen"],
                    confidence=avg_conf,
                ))

        # Sort by persistence
        watermarks.sort(key=lambda w: w.persistence, reverse=True)
        logos.sort(key=lambda l: l.confidence, reverse=True)

        return {"watermarks": watermarks, "logos": logos}

    @staticmethod
    def _make_tracking_key(region: TextRegion) -> str:
        """Create a tracking key from text + approximate position."""
        # Quantize position to grid cells for grouping
        x, y, _, _ = region.bbox
        grid_x = int(x * 5)  # 5 columns
        grid_y = int(y * 5)  # 5 rows
        # Normalize text for comparison
        text_norm = region.text.strip().lower()[:30]
        return f"{grid_x}:{grid_y}:{text_norm}"

    @staticmethod
    def _classify_corner_position(
        bbox: Tuple[float, float, float, float]
    ) -> str:
        """Classify position into corner quadrant."""
        x, y, w, h = bbox
        center_x = x + w / 2
        center_y = y + h / 2

        if center_y < 0.3:
            return "top_left" if center_x < 0.5 else "top_right"
        elif center_y > 0.7:
            return "bottom_left" if center_x < 0.5 else "bottom_right"
        else:
            return "center"

    @staticmethod
    def _classify_watermark_category(text: str, position: str) -> str:
        """Classify watermark type."""
        text_lower = text.lower()

        # Check if it's a known network
        for logo_name in KNOWN_LOGOS:
            if logo_name in text_lower:
                return "network"

        # Date/time patterns suggest recording watermark
        import re
        if re.search(r"\d{2}[/\-]\d{2}[/\-]\d{2,4}", text):
            return "recording"

        # URL patterns
        if "www" in text_lower or ".com" in text_lower or "http" in text_lower:
            return "channel"

        # @ mentions
        if "@" in text:
            return "channel"

        return "logo"

    @staticmethod
    def _check_known_logo(text: str) -> Optional[Tuple[str, str]]:
        """Check if text matches a known broadcast logo.

        Returns (name, category) or None.
        """
        text_lower = text.strip().lower()
        for logo_name, category in KNOWN_LOGOS.items():
            if logo_name in text_lower or text_lower in logo_name:
                return (logo_name.title(), category)
        return None
