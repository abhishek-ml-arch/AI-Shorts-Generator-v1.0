"""Effects — base effect system for the render pipeline.

Every visual effect (zoom, freeze, speed, transition) is an Effect
placed on the RenderTimeline at a specific time range.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class EffectType(str, Enum):
    """Types of render effects."""
    ZOOM = "zoom"
    FREEZE = "freeze"
    SPEED = "speed"
    REPLAY = "replay"
    TRANSITION = "transition"
    SUBTITLE = "subtitle"
    GRAPHIC = "graphic"
    AUDIO = "audio"


@dataclass
class Effect:
    """Base effect placed on the render timeline."""
    effect_type: str = ""
    start_time: float = 0.0  # Relative to clip start
    end_time: float = 0.0
    params: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0  # Higher = applied later (on top)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Convert to FFmpeg filter string. Override in subclasses."""
        return ""

    def __repr__(self) -> str:
        return f"Effect({self.effect_type}, {self.start_time:.1f}-{self.end_time:.1f}s)"
