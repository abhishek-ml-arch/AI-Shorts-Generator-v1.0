"""Subtitle Detector — extracts and tracks subtitles/captions from frames.

Detects:
    - Burned-in subtitles (hardcoded in video)
    - Lower-third captions
    - Speaker name overlays
    - News banners / tickers

Features:
    - Multi-line subtitle merging
    - Timestamp tracking (appearance/disappearance)
    - Language detection
    - Deduplication across frames
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .text_detector import TextDetection, TextRegion

logger = logging.getLogger(__name__)


@dataclass
class SubtitleLine:
    """A single subtitle/caption line with timing."""
    text: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    position: str = "bottom"  # bottom, top, lower_third
    confidence: float = 0.0
    language: str = ""
    is_speaker_name: bool = False
    speaker: str = ""


@dataclass
class LowerThird:
    """A lower-third caption (name/title overlay)."""
    text: str = ""
    timestamp: float = 0.0
    end_timestamp: float = 0.0
    person_name: str = ""
    title: str = ""
    confidence: float = 0.0


@dataclass
class NewsBanner:
    """A news banner or ticker text."""
    text: str = ""
    timestamp: float = 0.0
    end_timestamp: float = 0.0
    category: str = ""  # breaking, headline, ticker
    confidence: float = 0.0


class SubtitleDetector:
    """Detects and tracks subtitles across video frames.

    Merges multi-line subtitles, tracks timing, and detects
    speaker names from lower-third captions.

    Usage:
        detector = SubtitleDetector()
        subtitles = detector.extract_all(text_detections)
    """

    def __init__(
        self,
        min_subtitle_width: float = 0.3,
        max_subtitle_y: float = 0.65,
        merge_threshold: float = 2.0,
    ) -> None:
        """Initialize subtitle detector.

        Args:
            min_subtitle_width: Minimum width ratio for subtitle text.
            max_subtitle_y: Minimum Y position (from top) for subtitles.
            merge_threshold: Max seconds gap to merge same subtitle.
        """
        self._min_width = min_subtitle_width
        self._max_y = max_subtitle_y
        self._merge_threshold = merge_threshold
        self._active_subtitle: Optional[SubtitleLine] = None

    def extract_all(
        self, detections: List[TextDetection]
    ) -> Dict[str, List[Any]]:
        """Extract all subtitle-like text across all frames.

        Args:
            detections: List of TextDetection results from multiple frames.

        Returns:
            Dict with keys: subtitles, lower_thirds, news_banners
        """
        subtitles: List[SubtitleLine] = []
        lower_thirds: List[LowerThird] = []
        news_banners: List[NewsBanner] = []

        for detection in detections:
            # Extract subtitles (bottom text)
            sub = self._extract_subtitle(detection)
            if sub:
                subtitles = self._merge_subtitle(sub, subtitles)

            # Extract lower thirds
            lt = self._extract_lower_third(detection)
            if lt:
                lower_thirds = self._merge_lower_third(lt, lower_thirds)

            # Extract news banners
            nb = self._extract_news_banner(detection)
            if nb:
                news_banners = self._merge_news_banner(nb, news_banners)

        # Finalize active subtitle
        if self._active_subtitle:
            subtitles.append(self._active_subtitle)
            self._active_subtitle = None

        return {
            "subtitles": subtitles,
            "lower_thirds": lower_thirds,
            "news_banners": news_banners,
        }

    def _extract_subtitle(self, detection: TextDetection) -> Optional[SubtitleLine]:
        """Extract subtitle text from bottom region of frame."""
        # Find text in subtitle region (bottom 35% of frame)
        subtitle_regions = [
            r for r in detection.regions
            if (r.position in ("bottom", "lower") or r.region_type == "subtitle")
            and r.bbox[1] >= self._max_y
            and r.bbox[2] >= self._min_width
        ]

        if not subtitle_regions:
            return None

        # Merge multi-line subtitles
        lines = sorted(subtitle_regions, key=lambda r: r.bbox[1])
        text = " ".join(r.text for r in lines if r.text)
        if not text.strip() or len(text) < 3:
            return None

        avg_confidence = (
            sum(r.confidence for r in lines) / len(lines) if lines else 0.0
        )

        # Detect speaker name pattern: "NAME:" or "[NAME]"
        is_speaker = False
        speaker = ""
        if ":" in text and text.index(":") < 20:
            parts = text.split(":", 1)
            if parts[0].isupper() or parts[0][0].isupper():
                is_speaker = True
                speaker = parts[0].strip()
                text = parts[1].strip()

        return SubtitleLine(
            text=text,
            start_time=detection.timestamp,
            end_time=detection.timestamp,
            position="bottom",
            confidence=avg_confidence,
            is_speaker_name=is_speaker,
            speaker=speaker,
        )

    def _extract_lower_third(self, detection: TextDetection) -> Optional[LowerThird]:
        """Extract lower-third caption (name/title overlay)."""
        lt_regions = [
            r for r in detection.regions
            if r.region_type == "lower_third"
            or (r.position == "lower" and 0.15 < r.bbox[2] < 0.6)
        ]

        if not lt_regions:
            return None

        # Combine text lines
        lines = sorted(lt_regions, key=lambda r: r.bbox[1])
        texts = [r.text for r in lines if r.text]
        if not texts:
            return None

        # First line is typically the name, second is title
        person_name = texts[0] if texts else ""
        title = texts[1] if len(texts) > 1 else ""

        return LowerThird(
            text=" | ".join(texts),
            timestamp=detection.timestamp,
            end_timestamp=detection.timestamp,
            person_name=person_name,
            title=title,
            confidence=sum(r.confidence for r in lines) / len(lines),
        )

    def _extract_news_banner(self, detection: TextDetection) -> Optional[NewsBanner]:
        """Extract news banner/ticker text."""
        # News banners are typically at the very bottom, full width
        banner_regions = [
            r for r in detection.regions
            if r.bbox[1] > 0.88 and r.bbox[2] > 0.5
        ]

        if not banner_regions:
            return None

        text = " ".join(r.text for r in banner_regions if r.text)
        if not text.strip() or len(text) < 10:
            return None

        # Detect category
        category = "headline"
        text_lower = text.lower()
        if "breaking" in text_lower:
            category = "breaking"
        elif len(text) > 80:
            category = "ticker"

        return NewsBanner(
            text=text,
            timestamp=detection.timestamp,
            end_timestamp=detection.timestamp,
            category=category,
            confidence=sum(r.confidence for r in banner_regions) / len(banner_regions),
        )

    def _merge_subtitle(
        self, new_sub: SubtitleLine, existing: List[SubtitleLine]
    ) -> List[SubtitleLine]:
        """Merge subtitle with existing list (extend if same text)."""
        if self._active_subtitle is None:
            self._active_subtitle = new_sub
            return existing

        # Same text continues
        if self._is_similar_text(self._active_subtitle.text, new_sub.text):
            self._active_subtitle.end_time = new_sub.start_time
            return existing

        # Different text — finalize previous
        if new_sub.start_time - self._active_subtitle.end_time <= self._merge_threshold:
            self._active_subtitle.end_time = new_sub.start_time

        existing.append(self._active_subtitle)
        self._active_subtitle = new_sub
        return existing

    @staticmethod
    def _merge_lower_third(
        new_lt: LowerThird, existing: List[LowerThird]
    ) -> List[LowerThird]:
        """Merge or append lower third."""
        if existing and existing[-1].text == new_lt.text:
            existing[-1].end_timestamp = new_lt.timestamp
            return existing
        existing.append(new_lt)
        return existing

    @staticmethod
    def _merge_news_banner(
        new_nb: NewsBanner, existing: List[NewsBanner]
    ) -> List[NewsBanner]:
        """Merge or append news banner."""
        if existing and existing[-1].text == new_nb.text:
            existing[-1].end_timestamp = new_nb.timestamp
            return existing
        existing.append(new_nb)
        return existing

    @staticmethod
    def _is_similar_text(text1: str, text2: str, threshold: float = 0.8) -> bool:
        """Check if two texts are similar (handles OCR jitter)."""
        if not text1 or not text2:
            return False
        if text1 == text2:
            return True

        # Simple character overlap ratio
        set1 = set(text1.lower())
        set2 = set(text2.lower())
        if not set1 or not set2:
            return False
        overlap = len(set1 & set2) / max(len(set1), len(set2))
        return overlap > threshold
