"""Graphics — overlay graphics for broadcast-quality output.

Supports:
    - Score overlay (team A 2-1 team B)
    - Player name lower-third
    - "GOAL" / "REPLAY" flash graphics
    - AI commentary overlay
    - Progress bar / timer

All rendered via FFmpeg drawtext/drawbox filters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .effects import Effect, EffectType


@dataclass
class GraphicOverlay(Effect):
    """A graphic overlay on the render timeline."""
    graphic_type: str = ""  # score, goal, replay, player, breaking, caption
    text: str = ""
    position: str = "top"  # top, bottom, center, lower_third
    font_size: int = 42
    color: str = "white"
    bg_color: str = "black@0.6"
    animation: str = "fade"  # fade, slide_in, pop, none

    def __post_init__(self) -> None:
        self.effect_type = EffectType.GRAPHIC
        self.priority = 30

    def to_ffmpeg_filter(self, fps: float = 30.0, width: int = 1080, height: int = 1920) -> str:
        """Generate FFmpeg drawtext filter for this graphic."""
        start_frame = int(self.start_time * fps)
        end_frame = int(self.end_time * fps)

        # Position mapping
        positions = {
            "top": f"x=(w-text_w)/2:y=60",
            "bottom": f"x=(w-text_w)/2:y=h-text_h-100",
            "center": f"x=(w-text_w)/2:y=(h-text_h)/2",
            "lower_third": f"x=40:y=h*0.72",
        }
        pos = positions.get(self.position, positions["top"])

        # Escape text for FFmpeg
        escaped_text = self.text.replace("'", "'\\''").replace(":", "\\:")

        # Fade animation
        alpha_expr = "1"
        if self.animation == "fade":
            fade_frames = int(0.3 * fps)
            alpha_expr = (
                f"if(lt(n-{start_frame}\\,{fade_frames})\\,"
                f"(n-{start_frame})/{fade_frames}\\,"
                f"if(gt(n\\,{end_frame - fade_frames})\\,"
                f"({end_frame}-n)/{fade_frames}\\,1))"
            )

        enable = f"between(n\\,{start_frame}\\,{end_frame})"

        # Background box + text
        box_filter = (
            f"drawbox=x=0:y={'40' if self.position == 'top' else 'h*0.7'}:"
            f"w=iw:h={'80' if self.graphic_type == 'score' else '100'}:"
            f"color={self.bg_color}:t=fill:enable='{enable}'"
        )

        text_filter = (
            f"drawtext=text='{escaped_text}':"
            f"fontsize={self.font_size}:fontcolor={self.color}:"
            f"{pos}:enable='{enable}':"
            f"alpha='{alpha_expr}'"
        )

        return f"{box_filter},{text_filter}"


def create_score_overlay(
    text: str,
    start_time: float,
    duration: float = 4.0,
) -> GraphicOverlay:
    """Create a score display overlay."""
    return GraphicOverlay(
        start_time=start_time,
        end_time=start_time + duration,
        graphic_type="score",
        text=text,
        position="top",
        font_size=38,
        color="white",
        animation="fade",
    )


def create_goal_flash(start_time: float) -> GraphicOverlay:
    """Create a "GOAL!" flash graphic."""
    return GraphicOverlay(
        start_time=start_time,
        end_time=start_time + 2.0,
        graphic_type="goal",
        text="GOAL!",
        position="center",
        font_size=72,
        color="white",
        animation="pop",
    )


def create_replay_indicator(start_time: float, duration: float) -> GraphicOverlay:
    """Create a "REPLAY" indicator overlay."""
    return GraphicOverlay(
        start_time=start_time,
        end_time=start_time + duration,
        graphic_type="replay",
        text="⟲ REPLAY",
        position="top",
        font_size=32,
        color="white",
        bg_color="black@0.5",
        animation="fade",
    )


def create_player_caption(
    player_name: str,
    team: str,
    start_time: float,
    duration: float = 3.0,
) -> GraphicOverlay:
    """Create a player name lower-third."""
    text = f"{player_name} | {team}" if team else player_name
    return GraphicOverlay(
        start_time=start_time,
        end_time=start_time + duration,
        graphic_type="player",
        text=text,
        position="lower_third",
        font_size=36,
        color="white",
        animation="slide_in",
    )
