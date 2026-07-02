"""OCR & Broadcast Intelligence Package.

Teaches the AI to READ. Extracts and understands all visible text in video
frames — scoreboards, timers, subtitles, player names, lower thirds,
captions, news banners, logos, watermarks, jersey text, signs, advertisements.

Integrates with the Understanding Engine:
    - VideoContext
    - EventTimeline
    - ContextBuilder

Public API:
    from shorts_generator.ocr import analyze_ocr, OCRConfig, OCRResult

    result = analyze_ocr(video_path, config=OCRConfig(...))
"""

from .ocr_analyzer import analyze_ocr, OCRAnalysisResult, OCRConfig
from .text_detector import TextDetection, TextRegion
from .scoreboard_detector import ScoreboardInfo, ScoreboardDetector
from .subtitle_detector import SubtitleLine, SubtitleDetector
from .watermark_detector import WatermarkInfo, WatermarkDetector

__all__ = [
    "analyze_ocr",
    "OCRAnalysisResult",
    "OCRConfig",
    "TextDetection",
    "TextRegion",
    "ScoreboardInfo",
    "ScoreboardDetector",
    "SubtitleLine",
    "SubtitleDetector",
    "WatermarkInfo",
    "WatermarkDetector",
]
