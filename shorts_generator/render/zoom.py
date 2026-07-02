"""Zoom Effects — dynamic zoom/crop for cinematic emphasis.

Supports:
    - Punch in (instant zoom)
    - Punch out (instant unzoom)
    - Smooth zoom (gradual)
    - Face zoom (center on detected face)
    - Object zoom (center on specific region)
    - Cinematic slow zoom (Ken Burns style)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .effects import Effect, EffectType


class ZoomType(str, Enum):
    PUNCH_IN = "punch_in"
    PUNCH_OUT = "punch_out"
    SMOOTH_IN = "smooth_in"
    SMOOTH_OUT = "smooth_out"
    CINEMATIC = "cinematic"
    FACE = "face"
    OBJECT = "object"


@dataclass
class ZoomEffect(Effect):
    """A zoom effect on the render timeline."""
    zoom_type: str = ZoomType.SMOOTH_IN
    zoom_start: float = 1.0  # Start scale (1.0 = no zoom)
    zoom_end: float = 1.3  # End scale
    center_x: float = 0.5  # Zoom center (normalized 0-1)
    center_y: float = 0.5
    easing: str = "ease_in_out"  # linear, ease_in, ease_out, ease_in_out

    def __post_init__(self) -> None:
        self.effect_type = EffectType.ZOOM
        self.priority = 10

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Generate FFmpeg zoompan filter expression.

        Uses zoompan with per-frame zoom calculation for smooth animation.
        """
        total_frames = int(self.duration * fps)
        if total_frames <= 0:
            return ""

        start_frame = int(self.start_time * fps)

        # Zoompan uses zoom factor where 1 = original size
        # Higher zoom = more zoomed in
        z_start = self.zoom_start
        z_end = self.zoom_end

        # Center position in pixels
        cx = int(self.center_x * width)
        cy = int(self.center_y * height)

        # Build zoompan expression with easing
        if self.easing == "linear":
            zoom_expr = f"if(between(n\\,{start_frame}\\,{start_frame + total_frames})\\,{z_start}+({z_end}-{z_start})*(n-{start_frame})/{total_frames}\\,1)"
        else:
            # Smooth ease in/out using sine
            zoom_expr = (
                f"if(between(n\\,{start_frame}\\,{start_frame + total_frames})\\,"
                f"{z_start}+({z_end}-{z_start})*(1-cos((n-{start_frame})/{total_frames}*PI))/2\\,1)"
            )

        return f"zoompan=z='{zoom_expr}':x='{cx}-iw/2/zoom':y='{cy}-ih/2/zoom':d=1:s={width}x{height}:fps={fps}"


def create_zoom_from_recommendation(rec: dict, clip_start: float) -> ZoomEffect:
    """Create a ZoomEffect from a Director ZoomRecommendation dict."""
    timestamp = rec.get("timestamp", 0.0) - clip_start
    duration = rec.get("duration", 2.0)
    intensity = rec.get("intensity", 1.3)
    target = rec.get("target", "action")

    zoom_type = ZoomType.SMOOTH_IN
    if intensity > 1.4:
        zoom_type = ZoomType.PUNCH_IN
    elif target == "face":
        zoom_type = ZoomType.FACE

    return ZoomEffect(
        start_time=max(0.0, timestamp),
        end_time=max(0.0, timestamp + duration),
        zoom_type=zoom_type,
        zoom_start=1.0,
        zoom_end=intensity,
        easing="ease_in_out",
    )
