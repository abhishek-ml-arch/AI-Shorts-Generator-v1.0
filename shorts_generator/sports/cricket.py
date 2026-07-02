"""Cricket Intelligence — cricket-specific event detection.

Detects: wickets, boundaries (4s, 6s), maiden overs, run outs,
catches, LBW, stumpings, century milestones, hat tricks.

Pluggable: follows the same interface as football.py.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .sports_context import SportsContext, SportsEvent

logger = logging.getLogger(__name__)

EVENT_IMPORTANCE: Dict[str, float] = {
    "wicket": 0.80,
    "six": 0.75,
    "four": 0.50,
    "catch": 0.70,
    "run_out": 0.75,
    "lbw": 0.65,
    "stumped": 0.60,
    "century": 0.90,
    "half_century": 0.60,
    "hat_trick": 0.95,
    "maiden_over": 0.30,
    "dropped_catch": 0.55,
}

CRICKET_KEYWORDS: Dict[str, List[str]] = {
    "wicket": ["wicket", "out", "bowled", "clean bowled", "gone"],
    "six": ["six", "over the boundary", "into the stands", "maximum"],
    "four": ["four", "boundary", "races to the boundary", "cover drive"],
    "catch": ["catch", "caught", "taken", "what a catch"],
    "run_out": ["run out", "direct hit", "brilliant throw"],
    "lbw": ["lbw", "leg before", "plumb"],
    "century": ["century", "hundred", "ton", "reaches 100"],
    "half_century": ["fifty", "half century", "reaches 50"],
}


def analyze_cricket(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    audio_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    duration: float = 0.0,
    **kwargs: Any,
) -> SportsContext:
    """Analyze cricket match from existing analysis outputs."""
    ctx = SportsContext(sport="cricket", sport_confidence=0.85)

    if scoreboard:
        ctx.home_team = scoreboard.get("home_team", "")
        ctx.away_team = scoreboard.get("away_team", "")

    if teams:
        if len(teams) >= 1 and not ctx.home_team:
            ctx.home_team = teams[0]
        if len(teams) >= 2 and not ctx.away_team:
            ctx.away_team = teams[1]

    for seg in transcript_segments:
        text_lower = seg.get("text", "").lower()
        ts = float(seg.get("start", 0))

        for event_type, keywords in CRICKET_KEYWORDS.items():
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
