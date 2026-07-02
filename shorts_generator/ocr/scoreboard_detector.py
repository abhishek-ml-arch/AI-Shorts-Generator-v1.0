"""Scoreboard Detector — extracts structured match data from broadcast overlays.

Parses scoreboards to extract:
    - Match clock / timer (78', 90+4', ET, etc.)
    - Score (2-1, 3:0, etc.)
    - Team abbreviations (POR, FRA, etc.)
    - Competition name
    - Period (1st half, 2nd half, ET, PK)
    - Overtime indicators

Works by analyzing text regions detected in the top portion of the frame
and applying pattern matching for common broadcast scoreboard formats.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .text_detector import TextDetection, TextRegion

logger = logging.getLogger(__name__)


@dataclass
class ScoreboardInfo:
    """Structured scoreboard data extracted from a frame."""
    timestamp: float = 0.0
    clock: str = ""  # "78'", "90+4'", "45:23", etc.
    clock_seconds: float = 0.0  # Normalized to seconds
    score: str = ""  # "2-1", "3:0"
    home_team: str = ""  # Team abbreviation or name
    away_team: str = ""
    home_score: int = -1
    away_score: int = -1
    competition: str = ""
    period: str = ""  # "1H", "2H", "ET", "PK", "HT", "FT"
    is_overtime: bool = False
    is_penalty: bool = False
    confidence: float = 0.0
    raw_text: str = ""


# Common match clock patterns
CLOCK_PATTERNS = [
    # Football: 78', 90+4', 45'
    re.compile(r"(\d{1,3})\s*['+]\s*(\+\s*\d+)?"),
    # Timer: 45:23, 12:05
    re.compile(r"(\d{1,3}):(\d{2})"),
    # Added time: 90+4
    re.compile(r"(\d{1,3})\s*\+\s*(\d{1,2})"),
]

# Score patterns
SCORE_PATTERNS = [
    # 2-1, 2 - 1
    re.compile(r"(\d{1,2})\s*[-–—]\s*(\d{1,2})"),
    # 2:1
    re.compile(r"(\d{1,2})\s*:\s*(\d{1,2})"),
]

# Period indicators
PERIOD_KEYWORDS = {
    "1st": "1H", "2nd": "2H", "1h": "1H", "2h": "2H",
    "ht": "HT", "ft": "FT", "et": "ET", "aet": "ET",
    "pen": "PK", "pk": "PK", "pens": "PK",
    "half": "HT", "full": "FT", "extra": "ET",
    "overtime": "ET", "ot": "ET",
}

# Team abbreviation pattern (2-4 uppercase letters)
TEAM_ABBREV_PATTERN = re.compile(r"\b([A-Z]{2,4})\b")


class ScoreboardDetector:
    """Extracts structured scoreboard information from OCR text detections.

    Designed for broadcast sports footage. Looks for:
        - Clock/timer in top region
        - Score between team abbreviations
        - Period/status indicators

    Usage:
        detector = ScoreboardDetector()
        info = detector.extract(text_detection)
    """

    def __init__(self) -> None:
        self._prev_scoreboard: Optional[ScoreboardInfo] = None

    def extract(self, detection: TextDetection) -> Optional[ScoreboardInfo]:
        """Extract scoreboard info from a frame's text detection.

        Args:
            detection: TextDetection result from text_detector.

        Returns:
            ScoreboardInfo if a scoreboard is found, None otherwise.
        """
        # Focus on top-region text (scoreboards are typically top 20%)
        scoreboard_regions = [
            r for r in detection.regions
            if r.position == "top" or r.region_type == "scoreboard"
        ]

        if not scoreboard_regions:
            return None

        # Combine all scoreboard text
        raw_text = " ".join(r.text for r in scoreboard_regions)
        if not raw_text.strip():
            return None

        info = ScoreboardInfo(
            timestamp=detection.timestamp,
            raw_text=raw_text,
        )

        # Extract clock
        info.clock, info.clock_seconds = self._extract_clock(raw_text)

        # Extract score
        score_match = self._extract_score(raw_text)
        if score_match:
            info.score = score_match[0]
            info.home_score = score_match[1]
            info.away_score = score_match[2]

        # Extract teams
        teams = self._extract_teams(raw_text, scoreboard_regions)
        if teams:
            info.home_team = teams[0]
            if len(teams) > 1:
                info.away_team = teams[1]

        # Extract period
        info.period = self._extract_period(raw_text)
        info.is_overtime = info.period in ("ET",)
        info.is_penalty = info.period in ("PK",)

        # Compute confidence
        info.confidence = self._compute_confidence(info)

        # Only return if we have meaningful data
        if info.confidence < 0.2:
            return None

        self._prev_scoreboard = info
        return info

    def extract_batch(
        self, detections: List[TextDetection]
    ) -> List[Optional[ScoreboardInfo]]:
        """Extract scoreboard info from multiple frames.

        Tracks changes across frames (score changes, clock advances).
        """
        results: List[Optional[ScoreboardInfo]] = []
        for det in detections:
            try:
                result = self.extract(det)
                results.append(result)
            except Exception as e:
                logger.debug("Scoreboard extraction failed: %s", e)
                results.append(None)
        return results

    def detect_score_change(
        self,
        prev: Optional[ScoreboardInfo],
        current: Optional[ScoreboardInfo],
    ) -> bool:
        """Detect if the score changed between two frames."""
        if prev is None or current is None:
            return False
        if prev.home_score < 0 or current.home_score < 0:
            return False
        return (
            prev.home_score != current.home_score
            or prev.away_score != current.away_score
        )

    # -----------------------------------------------------------------
    # Extraction helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _extract_clock(text: str) -> Tuple[str, float]:
        """Extract match clock from text."""
        for pattern in CLOCK_PATTERNS:
            match = pattern.search(text)
            if match:
                clock_str = match.group(0).strip()
                # Parse to seconds
                groups = match.groups()
                try:
                    if ":" in clock_str:
                        minutes = int(groups[0])
                        seconds = int(groups[1]) if groups[1] else 0
                        total_seconds = minutes * 60 + seconds
                    else:
                        minutes = int(groups[0])
                        added = int(groups[1].replace("+", "").strip()) if groups[1] else 0
                        total_seconds = (minutes + added) * 60
                    return clock_str, float(total_seconds)
                except (ValueError, TypeError):
                    return clock_str, 0.0

        return "", 0.0

    @staticmethod
    def _extract_score(text: str) -> Optional[Tuple[str, int, int]]:
        """Extract score from text."""
        for pattern in SCORE_PATTERNS:
            match = pattern.search(text)
            if match:
                home = int(match.group(1))
                away = int(match.group(2))
                # Sanity check: scores shouldn't be too high
                if home <= 20 and away <= 20:
                    return match.group(0), home, away
        return None

    @staticmethod
    def _extract_teams(
        text: str, regions: List[TextRegion]
    ) -> List[str]:
        """Extract team abbreviations."""
        teams: List[str] = []
        matches = TEAM_ABBREV_PATTERN.findall(text)

        # Filter common non-team abbreviations
        skip = {"THE", "AND", "FOR", "VAR", "PEN", "AET", "FT", "HT", "ET", "PK"}
        for m in matches:
            if m not in skip and len(m) >= 2:
                teams.append(m)
            if len(teams) >= 2:
                break

        return teams

    @staticmethod
    def _extract_period(text: str) -> str:
        """Extract period/status indicator."""
        text_lower = text.lower()
        for keyword, period in PERIOD_KEYWORDS.items():
            if keyword in text_lower:
                return period
        return ""

    @staticmethod
    def _compute_confidence(info: ScoreboardInfo) -> float:
        """Compute confidence that this is actually a scoreboard."""
        score = 0.0

        if info.clock:
            score += 0.3
        if info.score:
            score += 0.3
        if info.home_team:
            score += 0.2
        if info.away_team:
            score += 0.1
        if info.period:
            score += 0.1

        return min(1.0, score)
