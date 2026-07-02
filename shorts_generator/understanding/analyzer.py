"""Analyzer — the single public entry point for video understanding.

Exposes one function:

    context = analyze_video(video_path, transcript=..., llm_fn=...)

This orchestrates all analysis modules, builds the event timeline, and
returns a complete VideoContext. The rest of the pipeline consumes this.

Design principles:
    - No duplicated frame decoding (reuses existing analysis modules)
    - Stream-based processing (no unnecessary RAM usage)
    - Graceful degradation (each analyzer can fail independently)
    - All logging follows a consistent pattern
"""

from __future__ import annotations

import logging
import subprocess
from typing import Any, Callable, Dict, Optional

from .context_builder import ContextBuilder
from .content_classifier import classify_content, get_legacy_content_type
from .video_context import VideoContext

logger = logging.getLogger(__name__)

LLMFn = Callable[[str], str]


def _probe_video_metadata(video_path: str) -> Dict[str, Any]:
    """Extract basic video metadata using ffprobe.

    Returns dict with: duration, fps, width, height.
    Non-fatal — returns defaults on failure.
    """
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            video_path,
        ]
        import json
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            return {}

        data = json.loads(result.stdout)

        # Find video stream
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        if video_stream is None:
            return {}

        # Parse FPS from r_frame_rate (e.g. "30/1" or "30000/1001")
        fps = 0.0
        r_frame_rate = video_stream.get("r_frame_rate", "")
        if "/" in r_frame_rate:
            num, den = r_frame_rate.split("/")
            if int(den) > 0:
                fps = int(num) / int(den)

        duration = float(data.get("format", {}).get("duration", 0))

        return {
            "duration": duration,
            "fps": fps,
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
        }
    except Exception as e:
        logger.warning("ffprobe metadata extraction failed: %s", e)
        return {}


def analyze_video(
    video_path: str,
    transcript: Optional[Dict[str, Any]] = None,
    llm_fn: Optional[LLMFn] = None,
    language: Optional[str] = None,
    vision_enabled: bool = True,
    ocr_enabled: bool = True,
    sports_enabled: bool = True,
) -> VideoContext:
    """Analyze a video and return a complete VideoContext.

    This is the single public API for the understanding engine.
    It orchestrates all analysis in the correct order:

        1. Probe metadata (duration, fps, resolution)
        2. Transcribe (if transcript not provided)
        3. Scene detection
        4. Motion analysis
        5. Audio analysis
        6. Vision analysis (frame sampling, keyframes, objects, faces, entities)
        7. OCR analysis (text detection, scoreboards, subtitles, watermarks)
        8. Content classification
        9. Build event timeline
        10. Build context

    Each step is independent and non-fatal. If an analyzer fails,
    the context will be incomplete but usable.

    Args:
        video_path: Path to the video file on disk.
        transcript: Pre-computed transcript dict (optional).
            If not provided, runs local transcription.
        llm_fn: LLM callable for content classification (optional).
            If not provided, falls back to heuristic classification.
        language: ISO-639-1 language hint for transcription.
        vision_enabled: Whether to run vision analysis (default True).
        ocr_enabled: Whether to run OCR analysis (default True).
        sports_enabled: Whether to run sports analysis (default True).

    Returns:
        A fully populated VideoContext.
    """
    print("\n[understanding] ═══════════════════════════════════════", flush=True)
    print("[understanding] Video Understanding Engine", flush=True)
    print("[understanding] ═══════════════════════════════════════", flush=True)

    # --- Step 0: Probe metadata ---
    print("[understanding] Probing video metadata...", flush=True)
    meta = _probe_video_metadata(video_path)
    duration = meta.get("duration", 0.0)
    fps = meta.get("fps", 0.0)
    width = meta.get("width", 0)
    height = meta.get("height", 0)

    if duration > 0:
        print(
            f"[understanding] Video: {duration:.0f}s, "
            f"{width}x{height}, {fps:.1f}fps",
            flush=True,
        )

    # --- Initialize builder ---
    builder = ContextBuilder(
        video_path=video_path,
        duration=duration,
        fps=fps,
        width=width,
        height=height,
    )

    # --- Step 1: Transcript ---
    if transcript is None:
        print("[understanding] Transcribing...", flush=True)
        transcript = _run_transcription(video_path, language)

    if transcript and transcript.get("segments"):
        builder.add_transcript(transcript)
        duration = max(duration, transcript.get("duration", 0.0))
        print(
            f"[understanding] Transcript: {len(transcript['segments'])} segments, "
            f"language={transcript.get('language', 'unknown')}",
            flush=True,
        )
    else:
        print("[understanding] No transcript available", flush=True)

    # --- Step 2: Scene detection ---
    print("[understanding] Analyzing scenes...", flush=True)
    scene_boundaries = _run_scene_detection(video_path)
    builder.add_scenes(scene_boundaries)
    if scene_boundaries:
        print(f"[understanding] Scenes: {len(scene_boundaries)} boundaries", flush=True)

    # --- Step 3: Motion analysis ---
    print("[understanding] Analyzing motion...", flush=True)
    motion_profile = _run_motion_analysis(video_path)
    builder.add_motion(motion_profile)
    if motion_profile and hasattr(motion_profile, "mean_motion"):
        print(
            f"[understanding] Motion: mean={motion_profile.mean_motion:.3f}, "
            f"peak={motion_profile.peak_motion:.3f}",
            flush=True,
        )

    # --- Step 4: Audio analysis ---
    print("[understanding] Analyzing audio...", flush=True)
    audio_profile = _run_audio_analysis(video_path)
    builder.add_audio(audio_profile)
    if audio_profile and hasattr(audio_profile, "mean_rms"):
        print(
            f"[understanding] Audio: mean_rms={audio_profile.mean_rms:.3f}, "
            f"silence={audio_profile.silence_ratio:.0%}",
            flush=True,
        )

    # --- Step 5: Content classification ---
    print("[understanding] Classifying content...", flush=True)
    transcript_text = " ".join(
        seg.get("text", "") for seg in (transcript or {}).get("segments", [])
    )

    # --- Step 5b: Vision analysis ---
    vision_result = None
    if vision_enabled:
        print("[understanding] Analyzing vision...", flush=True)
        vision_result = _run_vision_analysis(
            video_path,
            duration=duration,
            fps=fps,
            scene_boundaries=scene_boundaries,
            motion_profile=motion_profile,
            transcript_text=transcript_text,
        )
        builder.add_vision(vision_result)
        if vision_result and hasattr(vision_result, "keyframe_count"):
            print(
                f"[understanding] Vision: {vision_result.keyframe_count} keyframes, "
                f"{len(vision_result.vision_events)} events",
                flush=True,
            )

    # --- Step 5c: OCR analysis ---
    ocr_result = None
    if ocr_enabled:
        print("[understanding] Analyzing OCR...", flush=True)
        ocr_result = _run_ocr_analysis(
            video_path,
            duration=duration,
            scene_boundaries=scene_boundaries,
        )
        builder.add_ocr_analysis(ocr_result)
        if ocr_result and hasattr(ocr_result, "text_region_count"):
            print(
                f"[understanding] OCR: {ocr_result.text_region_count} text regions, "
                f"{len(ocr_result.ocr_events)} events",
                flush=True,
            )

    content_info = classify_content(
        transcript_text=transcript_text,
        llm_fn=llm_fn,
        audio_profile=audio_profile,
        motion_profile=motion_profile,
    )
    builder.add_classification(content_info)

    ct = content_info.get("content_type", "other")
    conf = content_info.get("confidence", 0.0)
    print(
        f"[understanding] Content type detected: "
        f"{ct.title()} ({conf * 100:.0f}%)",
        flush=True,
    )

    # --- Step 6: Build context ---
    print("[understanding] Building context...", flush=True)
    context = builder.build()

    # --- Step 7: Sports analysis (post-build, reads from context) ---
    if sports_enabled:
        print("[understanding] Analyzing sports...", flush=True)
        sports_result = _run_sports_analysis(context)
        if sports_result and getattr(sports_result, "is_sports", False):
            builder.add_sports(sports_result)
            # Rebuild context with sports data
            context = builder.build()
            print(
                f"[understanding] Sports: {sports_result.sport} "
                f"({sports_result.event_count} events)",
                flush=True,
            )

    print(
        f"[understanding] ═══════════════════════════════════════",
        flush=True,
    )
    print(
        f"[understanding] Complete: {len(context.timeline)} events, "
        f"{len(context.transcript_segments)} segments, "
        f"type={context.content_type}",
        flush=True,
    )
    print(
        f"[understanding] ═══════════════════════════════════════\n",
        flush=True,
    )

    return context


# ---------------------------------------------------------------------------
# Analysis runners (delegate to existing modules, handle failures)
# ---------------------------------------------------------------------------


def _run_transcription(
    video_path: str, language: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Run local transcription. Returns None on failure."""
    try:
        from ..local.transcriber import transcribe_local
        return transcribe_local(video_path, language=language)
    except Exception as e:
        logger.warning("Transcription failed (non-fatal): %s", e)
        print(f"[understanding] Transcription failed: {e}", flush=True)
        return None


def _run_scene_detection(video_path: str) -> Optional[list]:
    """Run scene detection. Returns None on failure."""
    try:
        from ..analysis.scene_detect import detect_scenes
        return detect_scenes(video_path)
    except Exception as e:
        logger.warning("Scene detection failed (non-fatal): %s", e)
        print(f"[understanding] Scene detection failed: {e}", flush=True)
        return None


def _run_motion_analysis(video_path: str) -> Optional[Any]:
    """Run motion analysis. Returns None on failure."""
    try:
        from ..analysis.motion import analyze_motion
        return analyze_motion(video_path)
    except Exception as e:
        logger.warning("Motion analysis failed (non-fatal): %s", e)
        print(f"[understanding] Motion analysis failed: {e}", flush=True)
        return None


def _run_audio_analysis(video_path: str) -> Optional[Any]:
    """Run audio energy analysis. Returns None on failure."""
    try:
        from ..analysis.audio_energy import analyze_audio_energy
        return analyze_audio_energy(video_path)
    except Exception as e:
        logger.warning("Audio analysis failed (non-fatal): %s", e)
        print(f"[understanding] Audio analysis failed: {e}", flush=True)
        return None


def _run_vision_analysis(
    video_path: str,
    duration: float = 0.0,
    fps: float = 0.0,
    scene_boundaries: Optional[list] = None,
    motion_profile: Optional[Any] = None,
    transcript_text: str = "",
) -> Optional[Any]:
    """Run vision analysis. Returns None on failure."""
    try:
        from ..vision import analyze_vision
        return analyze_vision(
            video_path,
            duration=duration,
            fps=fps,
            scene_boundaries=scene_boundaries,
            motion_profile=motion_profile,
            transcript_text=transcript_text,
        )
    except Exception as e:
        logger.warning("Vision analysis failed (non-fatal): %s", e)
        print(f"[understanding] Vision analysis failed: {e}", flush=True)
        return None


def _run_ocr_analysis(
    video_path: str,
    duration: float = 0.0,
    scene_boundaries: Optional[list] = None,
) -> Optional[Any]:
    """Run OCR analysis. Returns None on failure."""
    try:
        from ..ocr import analyze_ocr
        return analyze_ocr(
            video_path,
            duration=duration,
            scene_boundaries=scene_boundaries,
        )
    except Exception as e:
        logger.warning("OCR analysis failed (non-fatal): %s", e)
        print(f"[understanding] OCR analysis failed: {e}", flush=True)
        return None


def _run_sports_analysis(video_context: Any) -> Optional[Any]:
    """Run sports analysis on a populated VideoContext. Returns None on failure."""
    try:
        from ..sports import analyze_sports
        return analyze_sports(video_context)
    except Exception as e:
        logger.warning("Sports analysis failed (non-fatal): %s", e)
        print(f"[understanding] Sports analysis failed: {e}", flush=True)
        return None
