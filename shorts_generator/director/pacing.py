"""Pacing — controls the rhythm and duration of each story beat.

Different content types have different ideal pacing:
    - Football: Fast, 25-40s, build-up → peak → celebration
    - Podcast: Medium, 30-50s, setup → punchline → reaction
    - Gaming: Fast, 20-35s, action → climax → reaction
    - Interview: Slow-medium, 35-55s, question → answer → impact
    - Comedy: Variable, 20-45s, setup → punchline → laughter
    - Education: Medium, 30-50s, problem → solution → takeaway

Controls:
    - Total clip duration
    - Hook duration (first 1-3 seconds)
    - Build-up duration
    - Peak duration
    - Reaction/aftermath duration
    - Ending duration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class PacingProfile:
    """Timing constraints for a clip's narrative beats."""
    # Total
    min_duration: float = 20.0
    max_duration: float = 55.0
    ideal_duration: float = 35.0

    # Beat durations (seconds)
    hook_duration: float = 2.5  # First impression
    context_duration: float = 4.0  # Setting the scene
    buildup_duration: float = 8.0  # Rising tension
    peak_duration: float = 5.0  # The main moment
    reaction_duration: float = 6.0  # Aftermath / celebration
    ending_duration: float = 3.0  # Clean exit

    # Ratios (what percentage of the clip each beat gets)
    hook_ratio: float = 0.08
    context_ratio: float = 0.12
    buildup_ratio: float = 0.25
    peak_ratio: float = 0.20
    reaction_ratio: float = 0.20
    ending_ratio: float = 0.15

    # Pacing speed
    cuts_per_minute: float = 8.0  # Scene change frequency
    allow_slow_motion: bool = True
    allow_freeze_frame: bool = True
    replay_budget: float = 5.0  # Max seconds for replay


# Pacing profiles per content type
PACING_PROFILES: Dict[str, PacingProfile] = {
    "football": PacingProfile(
        min_duration=25.0,
        max_duration=50.0,
        ideal_duration=35.0,
        hook_duration=2.0,
        context_duration=3.0,
        buildup_duration=8.0,
        peak_duration=5.0,
        reaction_duration=8.0,
        ending_duration=3.0,
        cuts_per_minute=12.0,
        allow_slow_motion=True,
        allow_freeze_frame=True,
        replay_budget=6.0,
    ),
    "podcast": PacingProfile(
        min_duration=30.0,
        max_duration=55.0,
        ideal_duration=40.0,
        hook_duration=3.0,
        context_duration=5.0,
        buildup_duration=10.0,
        peak_duration=8.0,
        reaction_duration=6.0,
        ending_duration=3.0,
        cuts_per_minute=3.0,
        allow_slow_motion=False,
        allow_freeze_frame=False,
        replay_budget=0.0,
    ),
    "gaming": PacingProfile(
        min_duration=20.0,
        max_duration=40.0,
        ideal_duration=30.0,
        hook_duration=1.5,
        context_duration=3.0,
        buildup_duration=6.0,
        peak_duration=5.0,
        reaction_duration=7.0,
        ending_duration=2.5,
        cuts_per_minute=15.0,
        allow_slow_motion=True,
        allow_freeze_frame=True,
        replay_budget=4.0,
    ),
    "interview": PacingProfile(
        min_duration=30.0,
        max_duration=55.0,
        ideal_duration=42.0,
        hook_duration=3.0,
        context_duration=5.0,
        buildup_duration=10.0,
        peak_duration=10.0,
        reaction_duration=6.0,
        ending_duration=4.0,
        cuts_per_minute=4.0,
        allow_slow_motion=False,
        allow_freeze_frame=False,
        replay_budget=0.0,
    ),
    "comedy": PacingProfile(
        min_duration=20.0,
        max_duration=45.0,
        ideal_duration=30.0,
        hook_duration=2.0,
        context_duration=4.0,
        buildup_duration=8.0,
        peak_duration=4.0,
        reaction_duration=7.0,
        ending_duration=3.0,
        cuts_per_minute=6.0,
        allow_slow_motion=False,
        allow_freeze_frame=True,
        replay_budget=0.0,
    ),
    "education": PacingProfile(
        min_duration=30.0,
        max_duration=50.0,
        ideal_duration=38.0,
        hook_duration=3.0,
        context_duration=5.0,
        buildup_duration=10.0,
        peak_duration=8.0,
        reaction_duration=5.0,
        ending_duration=4.0,
        cuts_per_minute=5.0,
        allow_slow_motion=False,
        allow_freeze_frame=True,
        replay_budget=0.0,
    ),
}


def get_pacing_profile(content_type: str) -> PacingProfile:
    """Get the pacing profile for a content type.

    Falls back to football profile if type not found (fast-paced default).
    """
    # Map content classifier types to pacing profiles
    type_map = {
        "football": "football",
        "sports": "football",
        "podcast": "podcast",
        "gaming": "gaming",
        "interview": "interview",
        "comedy": "comedy",
        "education": "education",
        "tutorial": "education",
        "technology": "education",
        "news": "interview",
        "motivation": "interview",
        "travel": "podcast",
    }
    key = type_map.get(content_type, "football")
    return PACING_PROFILES.get(key, PACING_PROFILES["football"])
