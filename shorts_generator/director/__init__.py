"""AI Director — turns understanding into storytelling.

The Director is the creative layer. It reads from VideoContext (which already
contains transcript, audio, motion, vision, OCR, sports intelligence) and
produces a StoryPlan that tells the clipper HOW to edit — not just where to cut.

Every Short follows a narrative arc:
    Hook → Context → Build-up → Peak → Reaction → Ending

Public API:
    from shorts_generator.director import direct, StoryPlan, DirectorDecision

    plans = direct(video_context, num_clips=3)
"""

from .director import direct, DirectorDecision
from .story_builder import StoryPlan, NarrativeArc, StoryBeat
from .emotion_curve import EmotionCurve, EmotionFrame
from .clip_planner import ClipPlan
from .hook_detector import HookCandidate

__all__ = [
    "direct",
    "DirectorDecision",
    "StoryPlan",
    "NarrativeArc",
    "StoryBeat",
    "EmotionCurve",
    "EmotionFrame",
    "ClipPlan",
    "HookCandidate",
]
