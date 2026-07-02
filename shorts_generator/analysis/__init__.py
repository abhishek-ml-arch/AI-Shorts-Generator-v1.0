"""Video analysis modules for intelligent highlight selection.

Provides scene detection, audio energy analysis, and motion estimation
to enrich the transcript with multi-modal signals before LLM highlight selection.
"""

from .audio_energy import analyze_audio_energy, AudioEnergyProfile
from .motion import analyze_motion, MotionProfile
from .scene_detect import detect_scenes, SceneBoundary

__all__ = [
    "analyze_audio_energy",
    "AudioEnergyProfile",
    "analyze_motion",
    "MotionProfile",
    "detect_scenes",
    "SceneBoundary",
]
