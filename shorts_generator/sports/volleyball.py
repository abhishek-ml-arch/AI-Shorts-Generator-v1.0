"""Volleyball Intelligence — volleyball-specific event detection.

Detects: spikes, blocks, aces, digs, rallies, set points,
match points, challenge reviews.

Pluggable: follows the same interface as football.py.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .sports_context import SportsContext, SportsEvent

logger = logging.getLogger(__name__)

EVENT_IMPORTANCE: Dict[str, float] = {
    "spike": 0.60,
    "block": 0.65,
    "ace": 0.70,
    "dig": 0.55,
    "rally": 0.60,
    "set_point": 0.75,
    "match_point": 0.90,
    "challenge": 0.45,
}

VOLLEYBALL_KEYWORDS: Dict[str, List[str]] = {
    "spike": ["spike", "kill", "attack", "smash", "hammer"],
    "block": ["block", "stuff block", "roof"],
    "ace": ["ace", "service ace", "unreturnable serve"],
    "dig": ["dig", "incredible dig", "saves it"],
    "rally": ["rally", "incredible rally", "back and forth"],
    "set_point": ["set point"],
    "match_point": ["match point", "championship point"],
    "challenge": ["challenge", "review"],
}


def analyze_volleyball(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    audio_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    duration: float = 0.0,
    **kwargs: Any,
) -> SportsContext:
    """Analyze volleyball match from existing analysis outputs."""
    ctx = SportsContext(sport="volleyball", sport_confidence=0.85)

    if teams:
        if len(teams) >= 1:
            ctx.home_team = teams[0]
        if len(teams) >= 2:
            ctx.away_team = teams[1]

    for seg in transcript_segments:
        text_lower = seg.get("text", "").lower()
        ts = float(seg.get("start", 0))

        for event_type, keywords in VOLLEYBALL_KEYWORDS.items():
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
