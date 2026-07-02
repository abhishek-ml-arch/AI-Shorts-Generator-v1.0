"""Render Timeline — ordered collection of segments and effects for rendering.

The RenderTimeline is the final representation before FFmpeg execution.
It contains ordered segments (video chunks) with effects layered on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .effects import Effect


@dataclass
class RenderSegment:
    """A single video segment in the render timeline."""
    source_start: float = 0.0  # Absolute time in source video
    source_end: float = 0.0
    output_start: float = 0.0  # Time in the output video
    output_end: float = 0.0
    speed: float = 1.0  # Playback speed for this segment
    is_replay: bool = False
    label: str = ""  # For debugging: "hook", "buildup", "peak", etc.

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def output_duration(self) -> float:
        return max(0.0, self.output_end - self.output_start)


class RenderTimeline:
    """Ordered collection of segments and effects for final rendering.

    Segments define WHAT source video to use and WHEN.
    Effects define visual/audio modifications applied on top.
    """

    def __init__(self) -> None:
        self._segments: List[RenderSegment] = []
        self._effects: List[Effect] = []

    def add_segment(self, segment: RenderSegment) -> None:
        """Add a video segment."""
        self._segments.append(segment)

    def add_effect(self, effect: Effect) -> None:
        """Add an effect to the timeline."""
        self._effects.append(effect)

    @property
    def segments(self) -> List[RenderSegment]:
        """Segments sorted by output start time."""
        return sorted(self._segments, key=lambda s: s.output_start)

    @property
    def effects(self) -> List[Effect]:
        """Effects sorted by start time, then priority."""
        return sorted(self._effects, key=lambda e: (e.start_time, e.priority))

    @property
    def total_duration(self) -> float:
        """Total output duration."""
        if not self._segments:
            return 0.0
        return max(s.output_end for s in self._segments)

    @property
    def segment_count(self) -> int:
        return len(self._segments)

    @property
    def effect_count(self) -> int:
        return len(self._effects)

    def get_effects_at(self, time: float) -> List[Effect]:
        """Get all effects active at a specific output time."""
        return [
            e for e in self._effects
            if e.start_time <= time <= e.end_time
        ]

    def get_effects_by_type(self, effect_type: str) -> List[Effect]:
        """Get all effects of a specific type."""
        return [e for e in self._effects if e.effect_type == effect_type]

    def __repr__(self) -> str:
        return (
            f"RenderTimeline(segments={self.segment_count}, "
            f"effects={self.effect_count}, "
            f"duration={self.total_duration:.1f}s)"
        )
