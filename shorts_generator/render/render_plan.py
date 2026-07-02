"""Render Plan — converts StoryPlan into professional video output.

Architecture:
    1. Face-tracked crop (existing clipper — proven quality, no black borders)
    2. Post-process: subtitles, graphics, audio normalization

The face-tracking clipper produces the best vertical crop. The cinematic
layer adds storytelling on top: subtitles, score overlays, audio normalization.

Public API:
    output_path = render_story_plan(video_path, story_plan, ...)
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .effects import Effect, EffectType
from .graphics import GraphicOverlay, create_score_overlay, create_replay_indicator
from .replay import ReplayEffect, create_replay_from_recommendation
from .speed import SpeedEffect
from .subtitle_renderer import (
    SubtitleSegment, SubtitleStyle, create_subtitle_segments, generate_subtitle_ass,
)
from .timeline import RenderSegment, RenderTimeline
from .zoom import ZoomEffect, create_zoom_from_recommendation

logger = logging.getLogger(__name__)

OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
VIDEO_BITRATE: str = "10M"
AUDIO_BITRATE: str = "192k"
CRF_VALUE: str = "17"


@dataclass
class RenderPlan:
    """Complete render plan ready for FFmpeg execution."""
    video_path: str = ""
    clip_start: float = 0.0
    clip_end: float = 0.0
    timeline: RenderTimeline = field(default_factory=RenderTimeline)
    subtitle_segments: List[SubtitleSegment] = field(default_factory=list)
    graphics: List[GraphicOverlay] = field(default_factory=list)
    output_path: str = ""
    output_width: int = OUTPUT_WIDTH
    output_height: int = OUTPUT_HEIGHT
    use_gpu: bool = False
    include_subtitles: bool = True
    include_graphics: bool = True
    audio_normalize: bool = True

    @property
    def duration(self) -> float:
        return max(0.0, self.clip_end - self.clip_start)


def render_story_plan(
    video_path: str,
    story_plan: Any,
    output_path: Optional[str] = None,
    video_context: Optional[Any] = None,
    aspect_ratio: str = "9:16",
    include_subtitles: bool = True,
    include_graphics: bool = True,
    audio_normalize: bool = True,
) -> str:
    """Render a StoryPlan into a final video file.

    Two-pass approach:
        Pass 1: Face-tracked vertical crop (existing clipper — no black bars)
        Pass 2: Post-process with subtitles, graphics, audio normalization

    Falls back to face-tracking clipper only (no post-process) if pass 2 fails.

    Args:
        video_path: Path to source video.
        story_plan: A StoryPlan from the Director (or None for fallback).
        output_path: Output file path (auto-generated if None).
        video_context: VideoContext for transcript/subtitles.
        aspect_ratio: Target aspect ratio.
        include_subtitles: Whether to burn subtitles.
        include_graphics: Whether to add graphic overlays.
        audio_normalize: Whether to normalize audio.

    Returns:
        Path to the rendered output file.
    """
    # Extract timing from story plan
    if story_plan and hasattr(story_plan, "start_time"):
        clip_start = story_plan.start_time
        clip_end = story_plan.end_time
    else:
        clip_start = 0.0
        clip_end = 30.0

    # Generate output path
    if output_path is None:
        from ..config import LOCAL_OUTPUT_DIR
        os.makedirs(LOCAL_OUTPUT_DIR, exist_ok=True)
        stem = Path(video_path).stem
        output_path = os.path.join(
            LOCAL_OUTPUT_DIR,
            f"{stem}_short_{clip_start:.0f}_{clip_end:.0f}.mp4",
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    has_narrative = (
        story_plan is not None
        and hasattr(story_plan, "narrative")
        and hasattr(story_plan.narrative, "beats")
        and len(story_plan.narrative.beats) > 0
    )

    print("\n[render] 🎞️  ──────────────────────────────────────────", flush=True)
    print("[render] AI Cinematic Render Engine", flush=True)
    print(f"[render] Clip: {clip_start:.1f}s → {clip_end:.1f}s ({clip_end - clip_start:.1f}s)", flush=True)
    if has_narrative:
        print(f"[render] Beats: {len(story_plan.narrative.beats)}", flush=True)
    print("[render] 🎞️  ──────────────────────────────────────────", flush=True)

    # --- Pass 1: Face-tracked crop (produces quality vertical video) ---
    print("[render] Pass 1: Face-tracked vertical crop...", flush=True)
    from ..local.clipper import crop_clip_local

    # Use a temp path for the intermediate if we need post-processing
    needs_postprocess = (
        (include_subtitles and video_context and _has_subtitle_content(video_context, clip_start, clip_end, story_plan))
        or (include_graphics and has_narrative and _has_graphics(story_plan))
        or audio_normalize
    )

    if needs_postprocess:
        tmp_dir = tempfile.mkdtemp(prefix="shorts_render_")
        intermediate_path = os.path.join(tmp_dir, "crop.mp4")
    else:
        tmp_dir = None
        intermediate_path = output_path

    try:
        crop_clip_local(
            video_path, clip_start, clip_end,
            aspect_ratio=aspect_ratio,
            output_path=intermediate_path,
        )

        if not needs_postprocess:
            print(f"[render] Output: {output_path}", flush=True)
            print("[render] 🎞️  ──────────────────────────────────────────\n", flush=True)
            return output_path

        # --- Pass 2: Post-process (subtitles + graphics + audio) ---
        print("[render] Pass 2: Post-processing (subtitles, graphics, audio)...", flush=True)

        plan = _build_render_plan(
            intermediate_path, story_plan, video_context, output_path,
            clip_start, include_subtitles, include_graphics, audio_normalize,
        )

        _execute_postprocess(plan)

        print(f"[render] Output: {output_path}", flush=True)
        print("[render] 🎞️  ──────────────────────────────────────────\n", flush=True)
        return output_path

    except Exception as e:
        # If postprocess fails, the intermediate (cropped) video is still valid
        if tmp_dir and os.path.exists(intermediate_path):
            shutil.copy2(intermediate_path, output_path)
            print(f"[render] Post-process failed ({e}), using face-tracked crop", flush=True)
            return output_path
        raise
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _has_subtitle_content(
    video_context: Any, clip_start: float, clip_end: float, story_plan: Any,
) -> bool:
    """Check if there's subtitle content to render."""
    segments = getattr(video_context, "transcript_segments", [])
    for seg in segments:
        s = getattr(seg, "start", 0.0)
        e = getattr(seg, "end", 0.0)
        if s >= clip_start and e <= clip_end:
            return True
    sub_timings = getattr(story_plan, "subtitle_timings", []) if story_plan else []
    return len(sub_timings) > 0


def _has_graphics(story_plan: Any) -> bool:
    """Check if the story plan has graphics to render."""
    overlays = getattr(story_plan, "overlay_recommendations", [])
    return len(overlays) > 0


def _build_render_plan(
    cropped_video_path: str,
    story_plan: Any,
    video_context: Optional[Any],
    output_path: str,
    clip_start: float,
    include_subtitles: bool,
    include_graphics: bool,
    audio_normalize: bool,
) -> RenderPlan:
    """Build post-processing plan from StoryPlan."""
    use_gpu = _has_nvenc()

    clip_end = getattr(story_plan, "end_time", clip_start + 30.0) if story_plan else clip_start + 30.0

    plan = RenderPlan(
        video_path=cropped_video_path,
        clip_start=0.0,  # Already trimmed — post-process starts at 0
        clip_end=clip_end - clip_start,  # Duration of the trimmed clip
        output_path=output_path,
        use_gpu=use_gpu,
        include_subtitles=include_subtitles,
        include_graphics=include_graphics,
        audio_normalize=audio_normalize,
    )

    # --- Subtitles ---
    if include_subtitles and video_context:
        transcript_segs = getattr(video_context, "transcript_segments", [])
        sub_timings = getattr(story_plan, "subtitle_timings", []) if story_plan else []
        plan.subtitle_segments = create_subtitle_segments(
            transcript_segs, clip_start, clip_end, sub_timings
        )
        if plan.subtitle_segments:
            print(f"[render] Subtitles: {len(plan.subtitle_segments)} segments", flush=True)

    # --- Graphics overlays ---
    if include_graphics and story_plan:
        overlay_recs = getattr(story_plan, "overlay_recommendations", [])
        for rec in overlay_recs:
            ts = (getattr(rec, "timestamp", 0.0) if hasattr(rec, "timestamp") else 0.0) - clip_start
            dur = getattr(rec, "duration", 3.0) if hasattr(rec, "duration") else 3.0
            text = getattr(rec, "text", "") if hasattr(rec, "text") else ""
            pos = getattr(rec, "position", "top") if hasattr(rec, "position") else "top"
            style = getattr(rec, "style", "caption") if hasattr(rec, "style") else "caption"

            if text and ts >= 0:
                plan.graphics.append(GraphicOverlay(
                    start_time=ts,
                    end_time=ts + dur,
                    graphic_type=style,
                    text=text,
                    position=pos,
                    animation="fade",
                ))
        if plan.graphics:
            print(f"[render] Graphics: {len(plan.graphics)} overlays", flush=True)

    return plan


def _execute_postprocess(plan: RenderPlan) -> str:
    """Post-process the face-tracked clip with subtitles, graphics, audio."""
    tmp_dir = tempfile.mkdtemp(prefix="shorts_post_")
    subtitle_path: Optional[str] = None

    try:
        # --- Generate subtitle file ---
        if plan.include_subtitles and plan.subtitle_segments:
            subtitle_path = os.path.join(tmp_dir, "subtitles.ass")
            ass_content = generate_subtitle_ass(
                plan.subtitle_segments,
                video_width=plan.output_width,
                video_height=plan.output_height,
            )
            with open(subtitle_path, "w", encoding="utf-8") as f:
                f.write(ass_content)

        # --- Build video filter ---
        vf_parts: List[str] = []

        # Graphics overlays
        if plan.include_graphics and plan.graphics:
            for gfx in plan.graphics:
                gfx_filter = gfx.to_ffmpeg_filter(
                    fps=30.0, width=plan.output_width, height=plan.output_height
                )
                if gfx_filter:
                    vf_parts.append(gfx_filter)

        # Subtitles
        if subtitle_path:
            escaped = subtitle_path.replace("\\", "/").replace(":", "\\:")
            vf_parts.append(f"ass='{escaped}'")

        # --- Build audio filter ---
        af_parts: List[str] = []
        if plan.audio_normalize:
            af_parts.append("loudnorm=I=-16:TP=-1.5:LRA=11")

        # --- Build FFmpeg command ---
        cmd: List[str] = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", plan.video_path,
        ]

        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])
            cmd.extend(_build_encoder_args(plan.use_gpu))
        else:
            cmd.extend(["-c:v", "copy"])

        if af_parts:
            cmd.extend(["-af", ",".join(af_parts)])
            cmd.extend(["-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ac", "2"])
        else:
            cmd.extend(["-c:a", "copy"])

        cmd.extend(["-movflags", "+faststart", plan.output_path])

        print(f"[render] Post-processing with {'NVENC' if plan.use_gpu else 'libx264'}...", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            raise RuntimeError(f"Post-process failed:\n{result.stderr[-300:]}")

        if not os.path.exists(plan.output_path):
            raise RuntimeError("Post-process output missing")

        size_mb = os.path.getsize(plan.output_path) / (1024 * 1024)
        print(f"[render] Post-process complete: {size_mb:.1f} MB", flush=True)
        return plan.output_path

    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _build_encoder_args(use_gpu: bool) -> List[str]:
    """Build FFmpeg encoder arguments."""
    if use_gpu:
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p5",
            "-rc", "vbr",
            "-cq", CRF_VALUE,
            "-b:v", VIDEO_BITRATE,
            "-maxrate", "12M",
            "-bufsize", "16M",
            "-profile:v", "high",
        ]
    return [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", CRF_VALUE,
        "-profile:v", "high",
    ]


def _has_nvenc() -> bool:
    """Check for NVENC availability."""
    try:
        from ..local.clipper import has_nvenc
        return has_nvenc()
    except Exception:
        return False
