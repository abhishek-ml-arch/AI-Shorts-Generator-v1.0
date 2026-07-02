"""Sports Analyzer — the orchestrator for sports intelligence.

Public API:
    result = analyze_sports(video_context)

Reasons ONLY from existing analysis outputs. Never decodes frames,
never reruns OCR, never reruns vision. Pure reasoning layer.

Pipeline:
    1. Classify sport (from all signals)
    2. Dispatch to sport-specific analyzer
    3. Build match timeline
    4. Score excitement
    5. Generate commentary contexts
    6. Return SportsContext
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .sports_classifier import classify_sport
from .sports_context import MatchTimeline, SportsContext, SportsEvent

logger = logging.getLogger(__name__)


@dataclass
class SportsAnalysisResult:
    """Result of sports analysis."""
    sports_context: SportsContext = field(default_factory=SportsContext)
    is_sports: bool = False
    sport: str = ""
    confidence: float = 0.0
    event_count: int = 0
    top_moments: List[SportsEvent] = field(default_factory=list)


def analyze_sports(video_context: Any) -> SportsAnalysisResult:
    """Analyze sports content from a fully populated VideoContext.

    This is the single public API for the sports package.
    It reads from VideoContext (which already has transcript, audio,
    motion, vision, OCR results) and reasons about game events.

    Args:
        video_context: A VideoContext instance with all analysis complete.

    Returns:
        SportsAnalysisResult with full sports intelligence.
    """
    print("\n[sports] ⚽ ─────────────────────────────────────────", flush=True)
    print("[sports] Sports Intelligence Engine", flush=True)
    print("[sports] ⚽ ─────────────────────────────────────────", flush=True)

    # --- Step 1: Classify sport ---
    print("[sports] Classifying sport...", flush=True)

    transcript_text = ""
    if hasattr(video_context, "transcript_text"):
        transcript_text = video_context.transcript_text
    elif hasattr(video_context, "transcript_segments"):
        transcript_text = " ".join(
            seg.text for seg in video_context.transcript_segments
        )

    classification = classify_sport(
        transcript_text=transcript_text,
        ocr_texts=getattr(video_context, "ocr_texts", None),
        visual_tags=getattr(video_context, "visual_tags", None),
        scoreboard=getattr(video_context, "scoreboard", None),
        content_type=getattr(video_context, "content_type", ""),
        audio_profile=getattr(video_context, "audio_profile", None),
        motion_profile=getattr(video_context, "motion_profile", None),
    )

    sport = classification.get("sport", "unknown")
    confidence = classification.get("confidence", 0.0)

    if sport == "unknown" or confidence < 0.2:
        print(f"[sports] Not a sports video (confidence={confidence:.2f})", flush=True)
        return SportsAnalysisResult(is_sports=False)

    print(f"[sports] Sport detected: {sport.title()} ({confidence * 100:.0f}%)", flush=True)

    # --- Step 2: Dispatch to sport-specific analyzer ---
    print(f"[sports] Running {sport} analyzer...", flush=True)

    # Gather common inputs
    timeline_events = []
    if hasattr(video_context, "timeline"):
        timeline_events = video_context.timeline.events

    transcript_segments = []
    if hasattr(video_context, "transcript_segments"):
        transcript_segments = [
            {"start": seg.start, "end": seg.end, "text": seg.text}
            for seg in video_context.transcript_segments
        ]

    common_kwargs = {
        "timeline_events": timeline_events,
        "transcript_segments": transcript_segments,
        "scoreboard": getattr(video_context, "scoreboard", None),
        "ocr_texts": getattr(video_context, "ocr_texts", None),
        "audio_profile": getattr(video_context, "audio_profile", None),
        "motion_profile": getattr(video_context, "motion_profile", None),
        "teams": getattr(video_context, "teams", None),
        "entities": getattr(video_context, "entities", None),
        "duration": getattr(video_context, "duration", 0.0),
    }

    sports_context = _dispatch_analyzer(sport, common_kwargs)
    sports_context.sport_confidence = confidence

    # --- Step 3: Results ---
    event_count = len(sports_context.match_timeline)
    top_moments = sports_context.match_timeline.get_top_moments(5)

    print(f"[sports] ⚽ ─────────────────────────────────────────", flush=True)
    print(
        f"[sports] Complete: {event_count} events detected",
        flush=True,
    )
    if sports_context.home_team and sports_context.away_team:
        print(
            f"[sports] Match: {sports_context.home_team} "
            f"{sports_context.home_score}-{sports_context.away_score} "
            f"{sports_context.away_team}",
            flush=True,
        )
    if top_moments:
        print(f"[sports] Top moments:", flush=True)
        for i, moment in enumerate(top_moments[:3]):
            print(
                f"[sports]   {i + 1}. {moment.event_type} "
                f"({moment.importance:.2f}) — {moment.description[:40]}",
                flush=True,
            )
    print(f"[sports] ⚽ ─────────────────────────────────────────\n", flush=True)

    return SportsAnalysisResult(
        sports_context=sports_context,
        is_sports=True,
        sport=sport,
        confidence=confidence,
        event_count=event_count,
        top_moments=top_moments,
    )


def _dispatch_analyzer(sport: str, kwargs: Dict[str, Any]) -> SportsContext:
    """Dispatch to the appropriate sport-specific analyzer."""
    if sport == "football":
        from .football import analyze_football
        return analyze_football(**kwargs)
    elif sport == "basketball":
        from .basketball import analyze_basketball
        return analyze_basketball(**kwargs)
    elif sport == "cricket":
        from .cricket import analyze_cricket
        return analyze_cricket(**kwargs)
    elif sport == "tennis":
        from .tennis import analyze_tennis
        return analyze_tennis(**kwargs)
    elif sport == "baseball":
        from .baseball import analyze_baseball
        return analyze_baseball(**kwargs)
    elif sport == "volleyball":
        from .volleyball import analyze_volleyball
        return analyze_volleyball(**kwargs)
    else:
        logger.warning("No analyzer for sport: %s", sport)
        return SportsContext(sport=sport)
