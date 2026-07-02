"""Tennis Intelligence — tennis-specific event detection.

Detects: aces, break points, match points, winners, rallies,
set points, tiebreaks, challenge reviews.

Pluggable: follows the same interface as football.py.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .sports_context import SportsContext, SportsEvent

logger = logging.getLogger(__name__)

EVENT_IMPORTANCE: Dict[str, float] = {
    "ace": 0.60,
    "break_point": 0.75,
    "match_point": 0.90,
    "set_point": 0.70,
    "winner": 0.55,
    "rally": 0.50,
    "tiebreak": 0.65,
    "challenge": 0.45,
    "double_fault": 0.40,
}

TENNIS_KEYWORDS: Dict[str, List[str]] = {
    "ace": ["ace", "service winner", "unreturnable"],
    "break_point": ["break point", "breaks", "broken"],
    "match_point": ["match point", "championship point"],
    "set_point": ["set point"],
    "winner": ["winner", "incredible shot", "passing shot", "down the line"],
    "rally": ["rally", "incredible rally", "back and forth"],
    "challenge": ["challenge", "hawkeye", "let's see"],
    "double_fault": ["double fault"],
}


def analyze_tennis(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    audio_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    duration: float = 0.0,
    **kwargs: Any,
) -> SportsContext:
    """Analyze tennis match from existing analysis outputs."""
    ctx = SportsContext(sport="tennis", sport_confidence=0.85)

    if teams:
        if len(teams) >= 1:
            ctx.home_team = teams[0]
        if len(teams) >= 2:
            ctx.away_team = teams[1]

    for seg in transcript_segments:
        text_lower = seg.get("text", "").lower()
        ts = float(seg.get("start", 0))

        for event_type, keywords in TENNIS_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                ctx.match_timeline.add_event(SportsEvent(
                    timestamp=ts,
                    event_type=event_type,
                    confidence=0.6,
                    importance=EVENT_IMPORTANCE.get(event_type, 0.3),
                    description=seg.get("text", "")[:80],
                    source="transcript",
                ))
                break

    if ctx.match_timeline.events:
        ctx.match_importance = max(e.importance for e in ctx.match_timeline.events)

    return ctx
