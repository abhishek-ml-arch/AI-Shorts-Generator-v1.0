"""Shot Selector — chooses the best camera angle/framing for each beat.

Recommends:
    - Wide shot for context/establishing
    - Close-up for emotion/reaction
    - Medium shot for action
    - Zoom for emphasis
    - Slow-motion for peak moments

Based on the narrative beat and available visual information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from .story_builder import BeatType, StoryBeat, StoryPlan


@dataclass
class ShotRecommendation:
    """A recommended shot/framing for a time range."""
    start_time: float = 0.0
    end_time: float = 0.0
    shot_type: str = ""  # wide, medium, close_up, extreme_close_up
    subject: str = ""  # person, ball, crowd, scoreboard, speaker
    speed: float = 1.0  # Playback speed (0.5 = slow-mo)
    transition_in: str = "cut"  # cut, dissolve, zoom_in, zoom_out
    reason: str = ""


# Shot selection rules per beat type and content type
BEAT_SHOT_MAP = {
    "football": {
        BeatType.HOOK: ("wide", "action"),
        BeatType.CONTEXT: ("wide", "field"),
        BeatType.BUILDUP: ("medium", "ball"),
        BeatType.PEAK: ("close_up", "action"),
        BeatType.REACTION: ("close_up", "person"),
        BeatType.ENDING: ("wide", "crowd"),
    },
    "podcast": {
        BeatType.HOOK: ("medium", "speaker"),
        BeatType.CONTEXT: ("medium", "speaker"),
        BeatType.BUILDUP: ("medium", "speaker"),
        BeatType.PEAK: ("close_up", "speaker"),
        BeatType.REACTION: ("medium", "listener"),
        BeatType.ENDING: ("medium", "speaker"),
    },
    "gaming": {
        BeatType.HOOK: ("medium", "screen"),
        BeatType.CONTEXT: ("wide", "screen"),
        BeatType.BUILDUP: ("medium", "action"),
        BeatType.PEAK: ("close_up", "action"),
        BeatType.REACTION: ("close_up", "person"),
        BeatType.ENDING: ("medium", "screen"),
    },
    "interview": {
        BeatType.HOOK: ("close_up", "speaker"),
        BeatType.CONTEXT: ("medium", "both"),
        BeatType.BUILDUP: ("medium", "speaker"),
        BeatType.PEAK: ("close_up", "speaker"),
        BeatType.REACTION: ("medium", "interviewer"),
        BeatType.ENDING: ("medium", "speaker"),
    },
    "comedy": {
        BeatType.HOOK: ("medium", "performer"),
        BeatType.CONTEXT: ("medium", "performer"),
        BeatType.BUILDUP: ("medium", "performer"),
        BeatType.PEAK: ("close_up", "performer"),
        BeatType.REACTION: ("wide", "audience"),
        BeatType.ENDING: ("medium", "performer"),
    },
    "education": {
        BeatType.HOOK: ("close_up", "speaker"),
        BeatType.CONTEXT: ("medium", "speaker"),
        BeatType.BUILDUP: ("medium", "visual_aid"),
        BeatType.PEAK: ("close_up", "visual_aid"),
        BeatType.REACTION: ("medium", "speaker"),
        BeatType.ENDING: ("medium", "speaker"),
    },
}


def select_shots(
    story_plan: StoryPlan,
    content_type: str = "other",
) -> List[ShotRecommendation]:
    """Select shot types for each beat in the story plan.

    Args:
        story_plan: The narrative plan with beats.
        content_type: Content type for shot selection rules.

    Returns:
        List of ShotRecommendation for the clipper.
    """
    # Map content type to shot rules
    type_map = {
        "football": "football", "sports": "football",
        "podcast": "podcast", "gaming": "gaming",
        "interview": "interview", "news": "interview",
        "comedy": "comedy", "education": "education",
        "tutorial": "education", "technology": "education",
    }
    shot_rules = BEAT_SHOT_MAP.get(
        type_map.get(content_type, "football"), BEAT_SHOT_MAP["football"]
    )

    shots: List[ShotRecommendation] = []
    prev_shot_type = ""

    for beat in story_plan.narrative.beats:
        rule = shot_rules.get(beat.beat_type, ("medium", "action"))
        shot_type, subject = rule

        # Determine transition
        transition = "cut"
        if beat.beat_type == BeatType.PEAK and prev_shot_type != "close_up":
            transition = "zoom_in"
        elif beat.beat_type == BeatType.ENDING:
            transition = "zoom_out"

        # Determine speed
        speed = 1.0
        if beat.beat_type == BeatType.PEAK and content_type in ("football", "gaming"):
            speed = 0.7  # Slight slow-mo for peak

        shots.append(ShotRecommendation(
            start_time=beat.start_time,
            end_time=beat.end_time,
            shot_type=shot_type,
            subject=subject,
            speed=speed,
            transition_in=transition,
            reason=f"{beat.beat_type} beat → {shot_type} on {subject}",
        ))

        prev_shot_type = shot_type

    return shots
