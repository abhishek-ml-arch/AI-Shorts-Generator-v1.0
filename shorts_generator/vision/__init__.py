"""Vision Intelligence Package.

Teaches the AI to SEE. Extracts visual understanding from video frames
using configurable vision models (Florence-2, Qwen2.5-VL, MiniCPM-V,
Gemini Vision, OpenAI Vision).

Integrates directly with the Understanding Engine:
    - VideoContext
    - EventTimeline
    - ContextBuilder

Public API:
    from shorts_generator.vision import analyze_vision, VisionConfig

    results = analyze_vision(video_path, config=VisionConfig(...))
"""

from .vision_analyzer import analyze_vision, VisionResult
from .frame_sampler import FrameSampler, SamplingStrategy
from .keyframe_selector import KeyframeSelector, Keyframe
from .vision_cache import VisionCache
from .scene_classifier import SceneClassification
from .object_detector import DetectedVisualObject
from .face_detector import DetectedFace
from .entity_detector import VisualEntity

__all__ = [
    "analyze_vision",
    "VisionResult",
    "FrameSampler",
    "SamplingStrategy",
    "KeyframeSelector",
    "Keyframe",
    "VisionCache",
    "SceneClassification",
    "DetectedVisualObject",
    "DetectedFace",
    "VisualEntity",
]
