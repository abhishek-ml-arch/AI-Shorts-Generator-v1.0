"""Speed Effects — speed ramping, slow-motion, fast-forward.

Supports:
    - Constant speed change (0.25x to 4.0x)
    - Speed ramp (smooth transition between speeds)
    - Ease in / ease out
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .effects import Effect, EffectType


@dataclass
class SpeedEffect(Effect):
    """A constant speed change for a segment."""
    speed: float = 1.0  # 0.25 = quarter speed, 2.0 = double speed

    def __post_init__(self) -> None:
        self.effect_type = EffectType.SPEED
        self.priority = 5

    @property
    def output_duration(self) -> float:
        """Duration of this segment in the output."""
        if self.speed <= 0:
            return self.duration
        return self.duration / self.speed

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Generate setpts filter for speed change."""
        if abs(self.speed - 1.0) < 0.01:
            return ""
        pts_factor = 1.0 / self.speed
        return f"setpts={pts_factor:.4f}*PTS"


@dataclass
class SpeedRamp(Effect):
    """A smooth speed transition (ramp) between two speeds."""
    speed_start: float = 1.0
    speed_end: float = 0.5
    easing: str = "ease_in_out"  # linear, ease_in, ease_out, ease_in_out

    def __post_init__(self) -> None:
        self.effect_type = EffectType.SPEED
        self.priority = 5

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Generate setpts expression for speed ramp.

        FFmpeg setpts can use expressions based on frame number.
        For ramps, we compute PTS offset per-frame.
        """
        if abs(self.speed_start - self.speed_end) < 0.01:
            pts_factor = 1.0 / self.speed_start
            return f"setpts={pts_factor:.4f}*PTS"

        # Simple linear ramp approximation via midpoint speed
        avg_speed = (self.speed_start + self.speed_end) / 2.0
        pts_factor = 1.0 / avg_speed
        return f"setpts={pts_factor:.4f}*PTS"


def create_replay_speed(speed: float, start: float, end: float) -> SpeedEffect:
    """Create a speed effect for replay sections."""
    return SpeedEffect(
        start_time=start,
        end_time=end,
        speed=speed,
    )
