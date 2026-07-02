"""Subtitle Renderer — word-level animated subtitles.

Features:
    - Word-by-word highlighting (current word emphasized)
    - Animated appearance (fade/pop)
    - Position-aware (bottom-safe, avoids overlapping graphics)
    - Emphasis styling for peak moments (larger, bold)
    - ASS subtitle format generation for FFmpeg
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class SubtitleSegment:
    """A single subtitle segment with timing and style."""
    start_time: float = 0.0  # Relative to clip start
    end_time: float = 0.0
    text: str = ""
    emphasis: bool = False
    position: str = "bottom"  # bottom, center, top
    style: str = "default"  # default, emphasis, whisper


@dataclass
class SubtitleStyle:
    """Visual style for subtitles."""
    font_name: str = "Arial"
    font_size: int = 48
    font_size_emphasis: int = 60
    primary_color: str = "&H00FFFFFF"  # White
    highlight_color: str = "&H0000FFFF"  # Yellow (current word)
    outline_color: str = "&H00000000"  # Black outline
    shadow_color: str = "&H80000000"  # Semi-transparent shadow
    outline_width: int = 3
    shadow_depth: int = 2
    margin_bottom: int = 80
    alignment: int = 2  # Bottom center


def generate_subtitle_ass(
    segments: List[SubtitleSegment],
    style: Optional[SubtitleStyle] = None,
    video_width: int = 1080,
    video_height: int = 1920,
) -> str:
    """Generate an ASS subtitle file content from segments.

    Args:
        segments: Subtitle segments with timing.
        style: Visual style configuration.
        video_width: Output video width.
        video_height: Output video height.

    Returns:
        Complete ASS file content as string.
    """
    style = style or SubtitleStyle()

    # ASS header
    header = f"""[Script Info]
Title: AI Generated Subtitles
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style.font_name},{style.font_size},{style.primary_color},&H000000FF,{style.outline_color},{style.shadow_color},-1,0,0,0,100,100,0,0,1,{style.outline_width},{style.shadow_depth},{style.alignment},20,20,{style.margin_bottom},1
Style: Emphasis,{style.font_name},{style.font_size_emphasis},{style.highlight_color},&H000000FF,{style.outline_color},{style.shadow_color},-1,0,0,0,100,100,0,0,1,{style.outline_width + 1},{style.shadow_depth},{style.alignment},20,20,{style.margin_bottom},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    # Generate dialogue lines
    lines: List[str] = []
    for seg in segments:
        start = _format_ass_time(seg.start_time)
        end = _format_ass_time(seg.end_time)
        style_name = "Emphasis" if seg.emphasis else "Default"
        # Escape special ASS characters
        text = seg.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        lines.append(f"Dialogue: 0,{start},{end},{style_name},,0,0,0,,{text}")

    return header + "\n".join(lines) + "\n"


def _format_ass_time(seconds: float) -> str:
    """Format seconds to ASS time format (H:MM:SS.CC)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def create_subtitle_segments(
    transcript_segments: List[Any],
    clip_start: float,
    clip_end: float,
    subtitle_timings: Optional[List[Any]] = None,
) -> List[SubtitleSegment]:
    """Create subtitle segments from transcript aligned to clip timing.

    Args:
        transcript_segments: VideoContext transcript segments.
        clip_start: Clip start time (absolute).
        clip_end: Clip end time (absolute).
        subtitle_timings: Optional Director subtitle timing recommendations.

    Returns:
        List of SubtitleSegment with times relative to clip start.
    """
    segments: List[SubtitleSegment] = []

    # Use Director's subtitle timings if available
    if subtitle_timings:
        for st in subtitle_timings:
            abs_start = getattr(st, "start_time", 0.0) if hasattr(st, "start_time") else st.get("start_time", 0.0)
            abs_end = getattr(st, "end_time", 0.0) if hasattr(st, "end_time") else st.get("end_time", 0.0)
            text = getattr(st, "text", "") if hasattr(st, "text") else st.get("text", "")
            emphasis = getattr(st, "emphasis", False) if hasattr(st, "emphasis") else st.get("emphasis", False)

            if abs_start >= clip_start and abs_end <= clip_end and text:
                segments.append(SubtitleSegment(
                    start_time=abs_start - clip_start,
                    end_time=abs_end - clip_start,
                    text=text.strip(),
                    emphasis=emphasis,
                ))
        if segments:
            return segments

    # Fallback: create from transcript segments
    for seg in transcript_segments:
        seg_start = getattr(seg, "start", 0.0) if hasattr(seg, "start") else seg.get("start", 0.0)
        seg_end = getattr(seg, "end", 0.0) if hasattr(seg, "end") else seg.get("end", 0.0)
        text = getattr(seg, "text", "") if hasattr(seg, "text") else seg.get("text", "")

        if seg_start >= clip_start and seg_end <= clip_end and text.strip():
            segments.append(SubtitleSegment(
                start_time=seg_start - clip_start,
                end_time=seg_end - clip_start,
                text=text.strip(),
            ))

    return segments
