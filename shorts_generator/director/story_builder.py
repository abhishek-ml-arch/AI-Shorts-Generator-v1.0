"""Story Builder — constructs narrative arcs for Shorts.

Transforms raw timestamps into stories with structure:
    Hook → Context → Build-up → Peak → Reaction → Ending

Each StoryPlan is a complete creative brief for the clipper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class BeatType(str, Enum):
    """Narrative beat types in a Short's story arc."""
    HOOK = "hook"
    CONTEXT = "context"
    BUILDUP = "buildup"
    PEAK = "peak"
    REACTION = "reaction"
    ENDING = "ending"


@dataclass
class StoryBeat:
    """A single beat in the narrative arc."""
    beat_type: str = ""  # BeatType value
    start_time: float = 0.0
    end_time: float = 0.0
    description: str = ""
    energy_level: float = 0.0  # Expected energy [0.0, 1.0]
    emotion: str = "neutral"
    text: str = ""  # Transcript text in this beat

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass
class NarrativeArc:
    """The complete narrative structure of a Short."""
    beats: List[StoryBeat] = field(default_factory=list)
    arc_type: str = "standard"  # standard, climax_first, slow_burn, question_answer

    @property
    def hook(self) -> Optional[StoryBeat]:
        return next((b for b in self.beats if b.beat_type == BeatType.HOOK), None)

    @property
    def peak(self) -> Optional[StoryBeat]:
        return next((b for b in self.beats if b.beat_type == BeatType.PEAK), None)

    @property
    def total_duration(self) -> float:
        if not self.beats:
            return 0.0
        return self.beats[-1].end_time - self.beats[0].start_time


@dataclass
class ZoomRecommendation:
    """A recommended zoom/crop point."""
    timestamp: float = 0.0
    duration: float = 2.0
    target: str = ""  # face, ball, scoreboard, speaker
    intensity: float = 1.2  # Zoom factor (1.0 = no zoom)
    reason: str = ""


@dataclass
class ReplayRecommendation:
    """A recommended replay insertion."""
    source_start: float = 0.0
    source_end: float = 0.0
    insert_after: float = 0.0  # When to insert the replay
    speed: float = 0.5  # Playback speed (0.5 = half speed)
    reason: str = ""


@dataclass
class FreezeRecommendation:
    """A recommended freeze-frame moment."""
    timestamp: float = 0.0
    duration: float = 1.0  # How long to hold
    reason: str = ""


@dataclass
class OverlayRecommendation:
    """A recommended text/graphic overlay."""
    timestamp: float = 0.0
    duration: float = 3.0
    text: str = ""
    position: str = "bottom"  # top, bottom, center
    style: str = "subtitle"  # subtitle, title, score, caption
    reason: str = ""


@dataclass
class SubtitleTiming:
    """Timing for subtitle display."""
    start_time: float = 0.0
    end_time: float = 0.0
    text: str = ""
    emphasis: bool = False  # Bold/large for key moments


@dataclass
class StoryPlan:
    """Complete creative plan for a single Short.

    This is the Director's output — a full creative brief that tells
    the clipper exactly how to construct the Short narratively.
    """
    # --- Core timing ---
    start_time: float = 0.0
    end_time: float = 0.0

    # --- Narrative structure ---
    narrative: NarrativeArc = field(default_factory=NarrativeArc)

    # --- Creative decisions ---
    title: str = ""
    hook_text: str = ""  # The opening line/moment
    content_type: str = ""

    # --- Enhancement recommendations ---
    zoom_recommendations: List[ZoomRecommendation] = field(default_factory=list)
    replay_recommendations: List[ReplayRecommendation] = field(default_factory=list)
    freeze_recommendations: List[FreezeRecommendation] = field(default_factory=list)
    overlay_recommendations: List[OverlayRecommendation] = field(default_factory=list)
    subtitle_timings: List[SubtitleTiming] = field(default_factory=list)

    # --- Scores ---
    narrative_score: float = 0.0  # How well-structured the story is [0-1]
    viewer_retention_score: float = 0.0  # Predicted retention [0-1]
    emotion_score: float = 0.0  # Emotional impact [0-1]

    # --- Metadata ---
    peak_moment: str = ""  # Description of the peak
    emotions_present: List[str] = field(default_factory=list)
    source_events: List[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def beat_count(self) -> int:
        return len(self.narrative.beats)

    def __repr__(self) -> str:
        return (
            f"StoryPlan({self.start_time:.0f}-{self.end_time:.0f}s, "
            f"'{self.title[:30]}', "
            f"narrative={self.narrative_score:.2f}, "
            f"retention={self.viewer_retention_score:.2f})"
        )
