"""Transition Planner — plans transitions between beats and clips.

Ensures smooth flow between narrative beats:
    - Hard cuts for energy/action
    - Dissolves for emotion/mood changes
    - Zoom transitions for emphasis
    - Speed ramps for dramatic effect

Also plans clip boundaries to land on natural break points:
    - Sentence endings
    - Scene boundaries
    - Silence gaps
    - Musical phrases
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .story_builder import BeatType, NarrativeArc, StoryBeat


@dataclass
class Transition:
    """A planned transition between two beats or clips."""
    timestamp: float = 0.0
    duration: float = 0.3  # Transition duration in seconds
    transition_type: str = "cut"  # cut, dissolve, fade, zoom_in, zoom_out, wipe, speed_ramp
    from_beat: str = ""
    to_beat: str = ""
    reason: str = ""


# Transition rules: (from_beat, to_beat) → transition_type
TRANSITION_RULES: Dict[tuple, str] = {
    (BeatType.HOOK, BeatType.CONTEXT): "cut",
    (BeatType.CONTEXT, BeatType.BUILDUP): "cut",
    (BeatType.BUILDUP, BeatType.PEAK): "speed_ramp",
    (BeatType.PEAK, BeatType.REACTION): "cut",
    (BeatType.REACTION, BeatType.ENDING): "dissolve",
}

# Content-specific overrides
CONTENT_TRANSITIONS: Dict[str, Dict[tuple, str]] = {
    "football": {
        (BeatType.BUILDUP, BeatType.PEAK): "cut",  # Football is fast
        (BeatType.PEAK, BeatType.REACTION): "cut",
    },
    "podcast": {
        (BeatType.BUILDUP, BeatType.PEAK): "cut",
        (BeatType.PEAK, BeatType.REACTION): "dissolve",
        (BeatType.REACTION, BeatType.ENDING): "fade",
    },
    "comedy": {
        (BeatType.BUILDUP, BeatType.PEAK): "cut",  # Timing is everything
        (BeatType.PEAK, BeatType.REACTION): "cut",  # Don't cut the laughter
    },
}


class TransitionPlanner:
    """Plans transitions for a narrative arc.

    Usage:
        planner = TransitionPlanner(content_type="football")
        transitions = planner.plan(narrative_arc)
    """

    def __init__(self, content_type: str = "other") -> None:
        self._content_type = content_type
        self._rules = self._build_rules(content_type)

    def _build_rules(self, content_type: str) -> Dict[tuple, str]:
        """Merge default rules with content-specific overrides."""
        rules = dict(TRANSITION_RULES)
        type_map = {
            "football": "football", "sports": "football",
            "podcast": "podcast", "comedy": "comedy",
        }
        key = type_map.get(content_type, "")
        if key in CONTENT_TRANSITIONS:
            rules.update(CONTENT_TRANSITIONS[key])
        return rules

    def plan(self, narrative: NarrativeArc) -> List[Transition]:
        """Plan transitions for all beat boundaries.

        Args:
            narrative: The narrative arc with beats.

        Returns:
            List of Transition objects at each beat boundary.
        """
        transitions: List[Transition] = []
        beats = narrative.beats

        for i in range(1, len(beats)):
            from_beat = beats[i - 1]
            to_beat = beats[i]
            key = (from_beat.beat_type, to_beat.beat_type)
            transition_type = self._rules.get(key, "cut")

            # Determine duration based on transition type
            duration = 0.0
            if transition_type == "cut":
                duration = 0.0
            elif transition_type == "dissolve":
                duration = 0.5
            elif transition_type == "fade":
                duration = 0.8
            elif transition_type in ("zoom_in", "zoom_out"):
                duration = 0.3
            elif transition_type == "speed_ramp":
                duration = 0.5

            transitions.append(Transition(
                timestamp=to_beat.start_time,
                duration=duration,
                transition_type=transition_type,
                from_beat=from_beat.beat_type,
                to_beat=to_beat.beat_type,
                reason=f"{from_beat.beat_type} → {to_beat.beat_type}",
            ))

        return transitions

    def find_clean_cut_point(
        self,
        target_time: float,
        video_context: Any,
        search_window: float = 2.0,
        direction: str = "nearest",
    ) -> float:
        """Find the nearest clean cut point to a target time.

        Prefers:
            1. Scene boundaries
            2. Silence gaps
            3. Sentence endings

        Args:
            target_time: The desired cut time.
            video_context: VideoContext for boundary data.
            search_window: How far to search (seconds).
            direction: "before", "after", or "nearest".

        Returns:
            The best cut point timestamp.
        """
        candidates: List[float] = [target_time]

        # Scene boundaries
        boundaries = getattr(video_context, "scene_boundaries", None) or []
        for b in boundaries:
            ts = float(b.timestamp) if hasattr(b, "timestamp") else float(b)
            if abs(ts - target_time) <= search_window:
                if direction == "before" and ts > target_time:
                    continue
                if direction == "after" and ts < target_time:
                    continue
                candidates.append(ts)

        # Silence gaps (from transcript)
        segments = getattr(video_context, "transcript_segments", [])
        for i in range(len(segments) - 1):
            gap_start = getattr(segments[i], "end", 0.0)
            gap_end = getattr(segments[i + 1], "start", 0.0)
            if gap_end - gap_start > 0.5:
                mid = (gap_start + gap_end) / 2
                if abs(mid - target_time) <= search_window:
                    candidates.append(mid)

        # Sentence endings
        for seg in segments:
            seg_end = getattr(seg, "end", 0.0)
            text = getattr(seg, "text", "")
            if text.rstrip().endswith((".", "!", "?")):
                if abs(seg_end - target_time) <= search_window:
                    candidates.append(seg_end)

        # Pick the best candidate
        if direction == "before":
            candidates = [c for c in candidates if c <= target_time + 0.1]
        elif direction == "after":
            candidates = [c for c in candidates if c >= target_time - 0.1]

        if not candidates:
            return target_time

        return min(candidates, key=lambda c: abs(c - target_time))
