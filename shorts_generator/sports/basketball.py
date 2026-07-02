"""Basketball Intelligence — basketball-specific event detection.

Detects: dunks, three-pointers, blocks, steals, buzzer beaters,
free throws, fouls, timeouts, quarters, overtime.

Pluggable: follows the same interface as football.py.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .sports_context import MatchTimeline, SportsContext, SportsEvent

logger = logging.getLogger(__name__)

EVENT_IMPORTANCE: Dict[str, float] = {
    "dunk": 0.85,
    "three_pointer": 0.70,
    "buzzer_beater": 0.95,
    "block": 0.60,
    "steal": 0.45,
    "alley_oop": 0.80,
    "free_throw": 0.20,
    "foul": 0.25,
    "timeout": 0.15,
    "quarter_end": 0.30,
    "overtime": 0.60,
}

BASKETBALL_KEYWORDS: Dict[str, List[str]] = {
    "dunk": ["dunk", "slam", "jam", "throws it down"],
    "three_pointer": ["three", "three pointer", "from downtown", "behind the arc", "deep"],
    "buzzer_beater": ["buzzer", "buzzer beater", "at the buzzer", "last second"],
    "block": ["block", "blocked", "swat", "rejection"],
    "steal": ["steal", "steals", "turnover", "intercepted"],
    "alley_oop": ["alley", "alley oop", "lob"],
}


def analyze_basketball(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    audio_profile: Optional[Any] = None,
    motion_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    duration: float = 0.0,
    **kwargs: Any,
) -> SportsContext:
    """Analyze basketball game from existing analysis outputs."""
    ctx = SportsContext(sport="basketball", sport_confidence=0.85)

    if scoreboard:
        ctx.home_team = scoreboard.get("home_team", "")
        ctx.away_team = scoreboard.get("away_team", "")
        ctx.clock = scoreboard.get("clock", "")

    if teams:
        if len(teams) >= 1 and not ctx.home_team:
            ctx.home_team = teams[0]
        if len(teams) >= 2 and not ctx.away_team:
            ctx.away_team = teams[1]

    # Detect events from transcript
    for seg in transcript_segments:
        text_lower = seg.get("text", "").lower()
        ts = float(seg.get("start", 0))

        for event_type, keywords in BASKETBALL_KEYWORDS.items():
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

    # Crowd eruptions
    for ev in timeline_events:
        if hasattr(ev, "event_type") and ev.event_type == "crowd_cheer":
            if hasattr(ev, "importance") and ev.importance > 0.5:
                ctx.match_timeline.add_event(SportsEvent(
                    timestamp=ev.timestamp,
                    event_type="crowd_eruption",
                    confidence=0.5,
                    importance=0.6,
                    source="audio",
                ))

    if ctx.match_timeline.events:
        ctx.match_importance = max(e.importance for e in ctx.match_timeline.events)

    return ctx
