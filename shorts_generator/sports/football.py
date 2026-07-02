"""Football Intelligence — the first sport specialization.

Detects football-specific events by reasoning over existing analysis:
    - Goals, shots, saves
    - Penalties, free kicks, corners
    - Cards (yellow, red)
    - VAR reviews
    - Celebrations, crowd eruptions
    - Replays, kickoffs, final whistle
    - Substitutions, offsides

Does NOT re-decode video. Reasons purely from:
    - EventTimeline (crowd cheers, high action, scene changes)
    - OCR (scoreboard, clock, score changes)
    - Transcript (commentary keywords)
    - Audio (crowd volume, speech peaks)
    - Motion (action intensity)
    - Vision (celebrations, close-ups)
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from .sports_context import (
    CommentaryContext,
    GameState,
    MatchTimeline,
    SportsContext,
    SportsEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Football event keywords in commentary
# ---------------------------------------------------------------------------

GOAL_KEYWORDS = [
    "goal", "scores", "scored", "gol", "golazo", "nets it",
    "back of the net", "into the net", "what a goal", "equalizer",
    "winner", "in it goes",
]

SHOT_KEYWORDS = [
    "shot", "shoots", "strike", "effort", "attempt",
    "hits the bar", "crossbar", "wide", "over the bar",
    "saved", "save", "great save", "blocked",
]

PENALTY_KEYWORDS = [
    "penalty", "spot kick", "from the spot", "pen",
    "twelve yards", "handball",
]

CARD_KEYWORDS = [
    "yellow card", "red card", "booked", "sent off",
    "dismissal", "second yellow",
]

FOUL_KEYWORDS = [
    "foul", "free kick", "tackle", "brought down",
    "clip", "challenge",
]

CORNER_KEYWORDS = ["corner", "corner kick", "flag kick"]

VAR_KEYWORDS = ["var", "video review", "check", "reviewing", "overturned"]

CELEBRATION_KEYWORDS = [
    "celebrates", "celebration", "jubilant", "ecstatic",
    "runs to", "slides", "knee slide", "shirt off",
]

OFFSIDE_KEYWORDS = ["offside", "flag is up", "offside flag"]

SUBSTITUTION_KEYWORDS = [
    "substitution", "comes on", "replaced by", "comes off",
    "change", "sub",
]

FINAL_WHISTLE_KEYWORDS = [
    "full time", "final whistle", "it's over", "that's it",
    "the end", "finished",
]


# ---------------------------------------------------------------------------
# Base importance scores for event types
# ---------------------------------------------------------------------------

EVENT_IMPORTANCE: Dict[str, float] = {
    "goal": 0.95,
    "penalty_goal": 0.95,
    "penalty_miss": 0.80,
    "penalty_awarded": 0.70,
    "shot_on_target": 0.45,
    "shot_saved": 0.50,
    "missed_chance": 0.40,
    "red_card": 0.80,
    "yellow_card": 0.35,
    "var_review": 0.55,
    "free_kick": 0.25,
    "corner": 0.20,
    "offside": 0.15,
    "celebration": 0.60,
    "crowd_eruption": 0.65,
    "replay": 0.30,
    "substitution": 0.15,
    "kickoff": 0.10,
    "final_whistle": 0.50,
    "throw_in": 0.05,
}


def analyze_football(
    timeline_events: List[Any],
    transcript_segments: List[Dict[str, Any]],
    scoreboard: Optional[Dict[str, Any]] = None,
    ocr_texts: Optional[List[Dict[str, Any]]] = None,
    audio_profile: Optional[Any] = None,
    motion_profile: Optional[Any] = None,
    teams: Optional[List[str]] = None,
    entities: Optional[List[Any]] = None,
    duration: float = 0.0,
) -> SportsContext:
    """Analyze football match from existing analysis outputs.

    Reasons over all available signals to detect game events,
    build a match timeline, and score moment importance.

    Args:
        timeline_events: Events from the understanding EventTimeline.
        transcript_segments: Transcript segments with timestamps.
        scoreboard: OCR scoreboard data.
        ocr_texts: All OCR text detections.
        audio_profile: Audio energy profile.
        motion_profile: Motion profile.
        teams: Detected team names.
        entities: Named entities.
        duration: Video duration.

    Returns:
        SportsContext with full football intelligence.
    """
    ctx = SportsContext(sport="football", sport_confidence=0.9)

    # --- Populate match metadata from scoreboard ---
    if scoreboard:
        ctx.home_team = scoreboard.get("home_team", "")
        ctx.away_team = scoreboard.get("away_team", "")
        ctx.clock = scoreboard.get("clock", "")
        ctx.competition = scoreboard.get("competition", "")
        ctx.half = scoreboard.get("period", "")
        # Parse score
        score_str = scoreboard.get("score", "")
        if score_str:
            parts = re.split(r"[-–:]", score_str)
            if len(parts) == 2:
                try:
                    ctx.home_score = int(parts[0].strip())
                    ctx.away_score = int(parts[1].strip())
                except ValueError:
                    pass

    # Override with explicit teams if available
    if teams:
        if len(teams) >= 1 and not ctx.home_team:
            ctx.home_team = teams[0]
        if len(teams) >= 2 and not ctx.away_team:
            ctx.away_team = teams[1]

    # --- Extract players from entities ---
    if entities:
        for ent in entities:
            ent_type = getattr(ent, "entity_type", "") if hasattr(ent, "entity_type") else ""
            name = getattr(ent, "name", "") if hasattr(ent, "name") else ""
            if ent_type == "person" and name and name not in ctx.players:
                ctx.players.append(name)

    # --- Detect events from transcript ---
    transcript_events = _detect_from_transcript(transcript_segments, ctx)

    # --- Detect events from timeline (audio/motion/vision/ocr) ---
    signal_events = _detect_from_signals(timeline_events, audio_profile, motion_profile)

    # --- Merge and deduplicate ---
    all_events = _merge_events(transcript_events, signal_events)

    # --- Score each event's excitement ---
    for event in all_events:
        event.importance = _score_excitement(event, audio_profile, motion_profile, timeline_events)
        ctx.match_timeline.add_event(event)

    # --- Build importance map ---
    for event in ctx.match_timeline.events:
        ctx.importance_map[event.timestamp] = event.importance

    # --- Build commentary contexts for top moments ---
    top_moments = ctx.match_timeline.get_top_moments(10)
    for moment in top_moments:
        ctx.commentary_contexts.append(CommentaryContext(
            event_type=moment.event_type,
            scorer=moment.player,
            minute=moment.minute,
            score_before=moment.score_before,
            score_after=moment.score_after,
            celebration_detected=moment.has_celebration,
            replay_detected=moment.has_replay,
            crowd_loud=moment.crowd_intensity > 0.6,
            camera_zoom=False,
            teams=ctx.teams,
        ))

    # --- Overall match importance ---
    if ctx.match_timeline.events:
        ctx.match_importance = max(e.importance for e in ctx.match_timeline.events)

    logger.info(
        "Football analysis: %d events, top=%s",
        len(ctx.match_timeline),
        ctx.match_timeline.get_top_moments(1)[0].event_type if len(ctx.match_timeline) > 0 else "none",
    )

    return ctx


# ---------------------------------------------------------------------------
# Transcript-based event detection
# ---------------------------------------------------------------------------

def _detect_from_transcript(
    segments: List[Dict[str, Any]],
    ctx: SportsContext,
) -> List[SportsEvent]:
    """Detect football events from commentary transcript."""
    events: List[SportsEvent] = []

    for seg in segments:
        text = seg.get("text", "").strip()
        text_lower = text.lower()
        ts = float(seg.get("start", 0))
        end_ts = float(seg.get("end", ts))

        # Goal detection
        if any(kw in text_lower for kw in GOAL_KEYWORDS):
            player = _extract_player_from_text(text, ctx.players)
            team = _infer_team(player, text, ctx)
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="goal",
                confidence=0.7,
                team=team,
                player=player,
                description=text[:80],
                source="transcript",
            ))

        # Shot/save detection
        elif any(kw in text_lower for kw in SHOT_KEYWORDS):
            is_save = "save" in text_lower or "saved" in text_lower
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="shot_saved" if is_save else "shot_on_target",
                confidence=0.5,
                description=text[:80],
                source="transcript",
            ))

        # Penalty
        elif any(kw in text_lower for kw in PENALTY_KEYWORDS):
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="penalty_awarded",
                confidence=0.6,
                description=text[:80],
                source="transcript",
            ))

        # Cards
        elif any(kw in text_lower for kw in CARD_KEYWORDS):
            is_red = "red" in text_lower or "sent off" in text_lower
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="red_card" if is_red else "yellow_card",
                confidence=0.6,
                description=text[:80],
                source="transcript",
            ))

        # VAR
        elif any(kw in text_lower for kw in VAR_KEYWORDS):
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="var_review",
                confidence=0.5,
                description=text[:80],
                source="transcript",
            ))

        # Offside
        elif any(kw in text_lower for kw in OFFSIDE_KEYWORDS):
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="offside",
                confidence=0.5,
                description=text[:80],
                source="transcript",
            ))

        # Celebration
        elif any(kw in text_lower for kw in CELEBRATION_KEYWORDS):
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="celebration",
                confidence=0.5,
                has_celebration=True,
                description=text[:80],
                source="transcript",
            ))

        # Final whistle
        elif any(kw in text_lower for kw in FINAL_WHISTLE_KEYWORDS):
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="final_whistle",
                confidence=0.6,
                description=text[:80],
                source="transcript",
            ))

    return events


# ---------------------------------------------------------------------------
# Signal-based event detection
# ---------------------------------------------------------------------------

def _detect_from_signals(
    timeline_events: List[Any],
    audio_profile: Optional[Any],
    motion_profile: Optional[Any],
) -> List[SportsEvent]:
    """Detect events from audio/motion/vision timeline events."""
    events: List[SportsEvent] = []

    for ev in timeline_events:
        ev_type = ev.event_type if hasattr(ev, "event_type") else ""
        ts = ev.timestamp if hasattr(ev, "timestamp") else 0.0
        end_ts = ev.end_timestamp if hasattr(ev, "end_timestamp") else 0.0
        importance = ev.importance if hasattr(ev, "importance") else 0.0
        source = ev.source if hasattr(ev, "source") else ""

        # Crowd eruption → possible goal
        if ev_type == "crowd_cheer" and importance > 0.6:
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="crowd_eruption",
                confidence=0.6,
                crowd_intensity=importance,
                description="Crowd eruption detected",
                source=source,
            ))

        # Scoreboard change → score event
        elif ev_type == "scoreboard_change":
            events.append(SportsEvent(
                timestamp=ts,
                event_type="goal",
                confidence=0.8,
                description=ev.description if hasattr(ev, "description") else "Score change",
                source="ocr",
                metadata=ev.metadata if hasattr(ev, "metadata") else {},
            ))

        # Replay
        elif ev_type == "replay":
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="replay",
                confidence=0.6,
                has_replay=True,
                description="Replay detected",
                source=source,
            ))

        # High action with crowd = likely important play
        elif ev_type == "high_action" and importance > 0.5:
            events.append(SportsEvent(
                timestamp=ts,
                end_timestamp=end_ts,
                event_type="shot_on_target",
                confidence=0.3,
                description="High action moment",
                source=source,
            ))

    return events


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _merge_events(
    transcript_events: List[SportsEvent],
    signal_events: List[SportsEvent],
) -> List[SportsEvent]:
    """Merge events from different sources, boosting confidence on overlap."""
    merged: List[SportsEvent] = list(transcript_events)

    for sig_ev in signal_events:
        # Check if this overlaps with an existing transcript event
        found_overlap = False
        for tx_ev in merged:
            if abs(tx_ev.timestamp - sig_ev.timestamp) < 5.0:
                # Same moment — boost confidence
                if tx_ev.event_type == sig_ev.event_type or sig_ev.event_type == "crowd_eruption":
                    tx_ev.confidence = min(1.0, tx_ev.confidence + 0.2)
                    tx_ev.crowd_intensity = max(tx_ev.crowd_intensity, sig_ev.crowd_intensity)
                    if sig_ev.has_replay:
                        tx_ev.has_replay = True
                    if sig_ev.has_celebration:
                        tx_ev.has_celebration = True
                    found_overlap = True
                    break

        if not found_overlap:
            merged.append(sig_ev)

    return sorted(merged, key=lambda e: e.timestamp)


def _score_excitement(
    event: SportsEvent,
    audio_profile: Optional[Any],
    motion_profile: Optional[Any],
    timeline_events: List[Any],
) -> float:
    """Score the excitement level of a sports event.

    Factors:
        - Base importance for event type
        - Crowd volume around the event
        - Motion intensity
        - Whether a replay followed
        - Whether celebration detected
        - Confidence
    """
    # Base score from event type
    base = EVENT_IMPORTANCE.get(event.event_type, 0.3)

    # Crowd bonus
    crowd_bonus = 0.0
    if audio_profile and hasattr(audio_profile, "get_energy_in_range"):
        energy = audio_profile.get_energy_in_range(
            event.timestamp - 2, event.timestamp + 5
        )
        crowd_bonus = min(0.15, energy * 0.5)
    crowd_bonus = max(crowd_bonus, event.crowd_intensity * 0.15)

    # Motion bonus
    motion_bonus = 0.0
    if motion_profile and hasattr(motion_profile, "get_motion_in_range"):
        motion = motion_profile.get_motion_in_range(
            event.timestamp - 1, event.timestamp + 3
        )
        motion_bonus = min(0.1, motion * 0.2)

    # Replay bonus
    replay_bonus = 0.1 if event.has_replay else 0.0

    # Celebration bonus
    celebration_bonus = 0.1 if event.has_celebration else 0.0

    # Confidence weighting
    conf_factor = 0.7 + (event.confidence * 0.3)

    total = (base + crowd_bonus + motion_bonus + replay_bonus + celebration_bonus) * conf_factor
    return min(1.0, total)


def _extract_player_from_text(text: str, known_players: List[str]) -> str:
    """Try to extract a player name from commentary text."""
    for player in known_players:
        if player.lower() in text.lower():
            return player

    # Try to find capitalized names
    words = text.split()
    for i, word in enumerate(words):
        if word[0].isupper() and len(word) > 2 and word.isalpha():
            # Check if next word is also capitalized (full name)
            if i + 1 < len(words) and words[i + 1][0].isupper() and words[i + 1].isalpha():
                return f"{word} {words[i + 1]}"
    return ""


def _infer_team(player: str, text: str, ctx: SportsContext) -> str:
    """Try to infer which team an event belongs to."""
    text_lower = text.lower()
    if ctx.home_team and ctx.home_team.lower() in text_lower:
        return ctx.home_team
    if ctx.away_team and ctx.away_team.lower() in text_lower:
        return ctx.away_team
    return ""
