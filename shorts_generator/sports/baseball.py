"""Baseball Intelligence — baseball-specific event detection.

Detects: home runs, strikeouts, double plays, stolen bases,
grand slams, walk-off hits, diving catches.

Pluggable: follows the same interface as football.py.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .sports_context import SportsContext, SportsEvent

logger = logging.getLogger(__name__)

EVENT_IMPORTANCE: Dict[str, float] = {
    "home_run": 0.90,
    "grand_slam": 0.95,
    "strikeout": 0.45,
    "double_play": 0.60,
    "stolen_base": 0.55,
    "walk_off": 0.95,
    "diving_catch": 0.75,
    "triple_play": 0.95,
    "no_hitter": 0.90,
    "error": 0.40,
}

BASEBALL_KEYWORDS: Dict[str, List[str]] = {
    "home_run": ["home run", "homer", "gone", "out of the park", "over the wall"],
    "grand_slam": ["grand slam", "bases loaded homer"],
    "strikeout": ["strikeout", "struck out", "strike three", "k"],
    "double_play": ["double play", "turned two", "6-4-3"],
    "stolen_base": ["stolen base", "steals second", "steals third"],
    "walk_off": ["walk off", "walk-off", "game over", "wins it"],
    "diving_catch": ["diving catch", "incredible catch", "robs"],
}


def analyze_baseball(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    audio_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    duration: float = 0.0,
    **kwargs: Any,
) -> SportsContext:
    """Analyze baseball game from existing analysis outputs."""
    ctx = SportsContext(sport="baseball", sport_confidence=0.85)

    if teams:
        if len(teams) >= 1:
            ctx.home_team = teams[0]
        if len(teams) >= 2:
            ctx.away_team = teams[1]

    for seg in transcript_segments:
        text_lower = seg.get("text", "").lower()
        ts = float(seg.get("start", 0))

        for event_type, keywords in BASEBALL_KEYWORDS.items():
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
