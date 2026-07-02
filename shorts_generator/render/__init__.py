"""AI Cinematic Render Engine.

Transforms StoryPlans into professionally edited video using FFmpeg.
Supports dynamic zoom, freeze frames, replays, speed ramping,
transitions, subtitles, graphics overlays, and audio processing.

Public API:
    from shorts_generator.render import render_story_plan, RenderPlan

    output_path = render_story_plan(video_path, story_plan)
"""

from .render_plan import RenderPlan, RenderSegment, render_story_plan
from .effects import Effect, EffectType
from .zoom import ZoomEffect, ZoomType
from .speed import SpeedEffect, SpeedRamp
from .replay import ReplayEffect
from .timeline import RenderTimeline

__all__ = [
    "render_story_plan",
    "RenderPlan",
    "RenderSegment",
    "Effect",
    "EffectType",
    "ZoomEffect",
    "ZoomType",
    "SpeedEffect",
    "SpeedRamp",
    "ReplayEffect",
    "RenderTimeline",
]
