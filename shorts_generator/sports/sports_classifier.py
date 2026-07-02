"""Sports Classifier — determines which sport is being played.

Uses multimodal signals:
    - Vision (field color, equipment, player count)
    - OCR (scoreboard format, team abbreviations)
    - Transcript (sport-specific keywords)
    - Audio (crowd patterns, whistle detection)
    - Motion (movement patterns)

Returns sport type with confidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SUPPORTED_SPORTS = [
    "football", "basketball", "cricket", "tennis",
    "baseball", "volleyball", "unknown",
]

# Keyword signals per sport
SPORT_KEYWORDS: Dict[str, List[str]] = {
    "football": [
        "goal", "offside", "penalty", "free kick", "corner",
        "striker", "goalkeeper", "referee", "halftime", "red card",
        "yellow card", "tackle", "header", "dribble", "var",
        "premier league", "champions league", "la liga", "serie a",
        "bundesliga", "world cup", "fifa", "uefa",
    ],
    "basketball": [
        "three pointer", "dunk", "rebound", "assist", "turnover",
        "free throw", "quarter", "overtime", "foul", "slam dunk",
        "nba", "ncaa", "court", "basket", "layup", "block",
    ],
    "cricket": [
        "wicket", "bowler", "batsman", "over", "innings",
        "boundary", "six", "four", "lbw", "stumped",
        "run out", "maiden", "test match", "odi", "t20",
        "icc", "ashes", "ipl",
    ],
    "tennis": [
        "set", "match point", "break point", "deuce", "advantage",
        "serve", "ace", "volley", "backhand", "forehand",
        "grand slam", "wimbledon", "roland garros", "us open",
        "australian open", "atp", "wta",
    ],
    "baseball": [
        "home run", "strikeout", "inning", "pitcher", "batter",
        "base hit", "double play", "stolen base", "rbi",
        "mlb", "world series", "batting", "bullpen",
    ],
    "volleyball": [
        "spike", "block", "serve", "set", "dig", "rally",
        "match point", "libero", "rotation", "ace",
        "fivb", "volleyball",
    ],
}

# Scoreboard format patterns
SCOREBOARD_SIGNALS: Dict[str, List[str]] = {
    "football": ["'", "HT", "FT", "ET", "PK", "1H", "2H"],
    "basketball": ["Q1", "Q2", "Q3", "Q4", "OT"],
    "cricket": ["overs", "innings", "/", "wkts"],
    "tennis": ["SET", "GAME", "AD", "40", "30", "15"],
    "baseball": ["INN", "TOP", "BOT", "R H E"],
    "volleyball": ["SET"],
}

# Visual signals
VISUAL_SIGNALS: Dict[str, List[str]] = {
    "football": ["grass", "goalpost", "stadium", "green"],
    "basketball": ["court", "hoop", "hardwood"],
    "cricket": ["pitch", "crease", "oval"],
    "tennis": ["net", "court", "clay", "grass"],
    "baseball": ["diamond", "mound", "outfield"],
    "volleyball": ["net", "court", "indoor"],
}


def classify_sport(
    transcript_text: str = "",
    ocr_texts: Optional[List[Dict[str, Any]]] = None,
    visual_tags: Optional[Dict[str, Any]] = None,
    scoreboard: Optional[Dict[str, Any]] = None,
    content_type: str = "",
    audio_profile: Optional[Any] = None,
    motion_profile: Optional[Any] = None,
) -> Dict[str, Any]:
    """Classify which sport is being played using all available signals.

    Args:
        transcript_text: Full transcript text.
        ocr_texts: OCR text detections.
        visual_tags: Visual tags from vision module.
        scoreboard: Scoreboard data from OCR.
        content_type: Content classification type.
        audio_profile: Audio analysis results.
        motion_profile: Motion analysis results.

    Returns:
        Dict with: sport, confidence, signals_used
    """
    scores: Dict[str, float] = {s: 0.0 for s in SUPPORTED_SPORTS if s != "unknown"}

    signals_used: List[str] = []

    # --- Signal 1: Transcript keywords ---
    if transcript_text:
        text_lower = transcript_text.lower()
        for sport, keywords in SPORT_KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > 0:
                scores[sport] += count / len(keywords) * 2.0
                signals_used.append("transcript")

    # --- Signal 2: OCR / Scoreboard format ---
    if scoreboard:
        sb_text = " ".join(str(v) for v in scoreboard.values())
        for sport, patterns in SCOREBOARD_SIGNALS.items():
            if any(p.lower() in sb_text.lower() for p in patterns):
                scores[sport] += 0.5
                signals_used.append("scoreboard")

    if ocr_texts:
        all_ocr = " ".join(t.get("text", "") for t in ocr_texts).lower()
        for sport, patterns in SCOREBOARD_SIGNALS.items():
            if any(p.lower() in all_ocr for p in patterns):
                scores[sport] += 0.3

    # --- Signal 3: Visual tags ---
    if visual_tags:
        objects = visual_tags.get("objects", [])
        locations = visual_tags.get("locations", [])
        colors = visual_tags.get("colors", [])
        all_visual = " ".join(objects + locations + colors).lower()

        for sport, visual_kws in VISUAL_SIGNALS.items():
            if any(v in all_visual for v in visual_kws):
                scores[sport] += 0.4
                signals_used.append("vision")

        # Green field is a strong football signal
        if "green" in colors and "stadium" in locations:
            scores["football"] += 0.5

    # --- Signal 4: Content classification ---
    if content_type in ("football", "sports"):
        scores["football"] += 0.3
        signals_used.append("classification")
    elif content_type == "gaming":
        # Could be esports — reduce all sport scores
        for s in scores:
            scores[s] *= 0.5

    # --- Signal 5: Motion patterns ---
    if motion_profile and hasattr(motion_profile, "mean_motion"):
        if motion_profile.mean_motion > 0.25:
            # High motion favors action sports
            scores["football"] += 0.2
            scores["basketball"] += 0.2
            signals_used.append("motion")
        elif motion_profile.mean_motion < 0.05:
            # Low motion disfavors sports
            for s in scores:
                scores[s] *= 0.5

    # --- Signal 6: Audio patterns ---
    if audio_profile and hasattr(audio_profile, "mean_rms"):
        if audio_profile.mean_rms > 0.15:
            # High energy audio = likely sports
            scores["football"] += 0.15
            scores["basketball"] += 0.1
            signals_used.append("audio")

    # --- Determine winner ---
    if not any(s > 0 for s in scores.values()):
        return {"sport": "unknown", "confidence": 0.0, "signals_used": []}

    best_sport = max(scores, key=lambda k: scores[k])
    best_score = scores[best_sport]

    # Normalize confidence
    total = sum(scores.values())
    confidence = best_score / total if total > 0 else 0.0

    # Minimum threshold
    if best_score < 0.3:
        return {"sport": "unknown", "confidence": confidence, "signals_used": signals_used}

    return {
        "sport": best_sport,
        "confidence": round(min(1.0, confidence), 3),
        "signals_used": list(set(signals_used)),
        "all_scores": {k: round(v, 3) for k, v in scores.items() if v > 0},
    }
