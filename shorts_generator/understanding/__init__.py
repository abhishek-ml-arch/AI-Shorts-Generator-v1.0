"""Video Understanding Engine.

The brain of the AI YouTube Shorts Generator. This package provides a
unified API for deep multimodal video analysis — scene, motion, audio,
vision, OCR — merged into a coherent event timeline and video context.

Public API:
    from shorts_generator.understanding import analyze_video, VideoContext

All other internals are implementation details.
"""

from .analyzer import analyze_video
from .video_context import VideoContext

__all__ = ["analyze_video", "VideoContext"]
