"""Replay Effects — automatic replay section rendering.

Renders replay at configurable speed (25%-100%) with optional
visual indicators (border flash, slow-mo ramp, "REPLAY" overlay).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .effects import Effect, EffectType


@dataclass
class ReplayEffect(Effect):
    """A replay segment inserted into the timeline."""
    source_start: float = 0.0  # Source video timestamp (absolute)
    source_end: float = 0.0
    playback_speed: float = 0.5  # 0.25, 0.5, 0.75, 1.0
    show_indicator: bool = True  # Show "REPLAY" text overlay
    ramp_in: bool = True  # Speed ramp into replay (1.0 → target speed)
    ramp_out: bool = True  # Speed ramp out of replay

    def __post_init__(self) -> None:
        self.effect_type = EffectType.REPLAY
        self.priority = 20

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def output_duration(self) -> float:
        """Duration in the final output accounting for speed."""
        if self.playback_speed <= 0:
            return self.source_duration
        base = self.source_duration / self.playback_speed
        # Add ramp time
        ramp_time = 0.0
        if self.ramp_in:
            ramp_time += 0.3
        if self.ramp_out:
            ramp_time += 0.3
        return base + ramp_time

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Generate FFmpeg filter for replay speed change."""
        pts_factor = 1.0 / self.playback_speed
        filters: List[str] = [f"setpts={pts_factor:.3f}*PTS"]

        # Audio pitch correction for slow-mo
        if self.playback_speed < 1.0:
            filters.append(f"atempo={self.playback_speed:.3f}")

        return ",".join(filters)


def create_replay_from_recommendation(rec: dict, clip_start: float) -> ReplayEffect:
    """Create a ReplayEffect from a Director ReplayRecommendation dict."""
    return ReplayEffect(
        start_time=rec.get("insert_after", 0.0) - clip_start,
        end_time=rec.get("insert_after", 0.0) - clip_start + 5.0,  # Estimated
        source_start=rec.get("source_start", 0.0),
        source_end=rec.get("source_end", 0.0),
        playback_speed=rec.get("speed", 0.5),
        show_indicator=True,
    )
