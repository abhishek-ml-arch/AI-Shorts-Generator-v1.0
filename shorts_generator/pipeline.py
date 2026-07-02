"""End-to-end orchestrator.

Two modes:
  * mode="api"   (default) — MuAPI does download / transcribe / LLM / autocrop.
                              Fast, no local deps, pay-per-call.
  * mode="local"            — yt-dlp + faster-whisper + OpenAI or Gemini + ffmpeg/opencv.
                              Self-hosted, LLM_PROVIDER selects OpenAI or Gemini.

Local pipeline (AI Director):
  Video → Download → Understanding Engine (transcript + audio + motion + scenes + vision + OCR + sports)
       → AI Director (emotion curve + hooks + narrative arcs)
       → Cinematic Render Engine (story-driven editing with zoom, subtitles, graphics)

Falls back to legacy pipeline if the AI Director path fails.
"""
from typing import Dict, List, Optional

from .clipper import crop_highlights
from .downloader import download_youtube
from .highlight_refiner import refine_highlights
from .highlights import call_muapi_llm, get_highlights
from .scoring import score_highlights
from .transcriber import transcribe


def _run_local(
    youtube_url: str,
    num_clips: int,
    aspect_ratio: str,
    download_format: str,
    language: Optional[str],
) -> Dict:
    from .local.clipper import crop_highlights_local
    from .local.downloader import download_youtube_local
    from .local.llm import call_local_llm
    from .local.transcriber import transcribe_local

    # Step 1: Download
    source_path = download_youtube_local(youtube_url, fmt=download_format)

    # Step 2: Transcribe
    transcript = transcribe_local(source_path, language=language)
    if not transcript["segments"]:
        raise RuntimeError(
            "Whisper produced no segments. The video may have no detectable speech."
        )

    # Step 3: Multi-modal analysis (scene + audio + motion)
    audio_profile, motion_profile, scene_boundaries = _run_analysis(source_path)
    scene_count = len(scene_boundaries) if scene_boundaries else 0

    # Step 4: Content classification + LLM highlight generation
    highlights_result = get_highlights(
        transcript,
        num_clips=num_clips,
        llm_fn=call_local_llm,
        audio_profile=audio_profile,
        motion_profile=motion_profile,
        scene_count=scene_count,
    )
    all_highlights: List[Dict] = highlights_result.get("highlights", [])
    content_info: Dict = highlights_result.get("content_info", {})

    if not all_highlights:
        raise RuntimeError("Highlight generator returned zero clips.")

    # Step 5: Multi-signal weighted scoring
    all_highlights = score_highlights(
        all_highlights,
        transcript,
        content_type=content_info.get("content_type", "other"),
        audio_profile=audio_profile,
        motion_profile=motion_profile,
        scene_boundaries=scene_boundaries,
    )

    # Step 6: Select top candidates
    top = sorted(
        all_highlights, key=lambda h: int(h.get("score", 0)), reverse=True
    )[:num_clips]
    print(
        f"[pipeline/local] selected {len(top)} of {len(all_highlights)} candidates",
        flush=True,
    )

    # Step 7: Intelligent boundary refinement
    top = refine_highlights(top, transcript)

    # Step 8: AI Director + Cinematic Render (with fallback)
    shorts = _render_with_director(
        source_path, top, transcript, content_info,
        audio_profile, motion_profile, scene_boundaries,
        aspect_ratio, call_local_llm,
    )

    # Step 9: Generate metadata using full context
    metadata = _generate_metadata(shorts, transcript, content_info)

    return {
        "mode": "local",
        "source_video_url": source_path,
        "transcript": transcript,
        "content_info": content_info,
        "highlights": all_highlights,
        "shorts": shorts,
        "metadata": metadata,
    }


def _render_with_director(
    source_path: str,
    highlights: List[Dict],
    transcript: Dict,
    content_info: Dict,
    audio_profile: object,
    motion_profile: object,
    scene_boundaries: Optional[List],
    aspect_ratio: str,
    llm_fn: object,
) -> List[Dict]:
    """Render highlights using AI Director + Cinematic Render Engine.

    Falls back to the legacy face-tracked clipper if the Director
    path fails for any reason.
    """
    try:
        return _director_render_path(
            source_path, highlights, transcript, content_info,
            audio_profile, motion_profile, scene_boundaries,
            aspect_ratio, llm_fn,
        )
    except Exception as e:
        print(
            f"[pipeline/local] Director path failed ({e}), "
            f"falling back to legacy clipper",
            flush=True,
        )
        from .local.clipper import crop_highlights_local
        return crop_highlights_local(source_path, highlights, aspect_ratio=aspect_ratio)


def _director_render_path(
    source_path: str,
    highlights: List[Dict],
    transcript: Dict,
    content_info: Dict,
    audio_profile: object,
    motion_profile: object,
    scene_boundaries: Optional[List],
    aspect_ratio: str,
    llm_fn: object,
) -> List[Dict]:
    """Full AI Director render path.

    1. Build VideoContext from existing analysis
    2. Run Director to produce StoryPlans
    3. Render each StoryPlan with the cinematic engine
    """
    from .understanding.context_builder import ContextBuilder
    from .understanding.video_context import VideoContext
    from .director import direct
    from .render import render_story_plan

    # --- Build VideoContext from already-computed analysis ---
    # (Reuses existing data — no re-decoding, no re-analysis)
    import subprocess, json as _json
    duration = transcript.get("duration", 0.0)
    # Quick probe for resolution
    width, height, fps = 0, 0, 30.0
    try:
        probe_cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_streams", source_path,
        ]
        probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10)
        if probe_result.returncode == 0:
            probe_data = _json.loads(probe_result.stdout)
            for stream in probe_data.get("streams", []):
                if stream.get("codec_type") == "video":
                    width = int(stream.get("width", 0))
                    height = int(stream.get("height", 0))
                    r = stream.get("r_frame_rate", "30/1")
                    if "/" in r:
                        n, d = r.split("/")
                        fps = int(n) / max(1, int(d))
                    break
    except Exception:
        pass

    builder = ContextBuilder(
        video_path=source_path,
        duration=duration,
        fps=fps,
        width=width,
        height=height,
    )
    builder.add_transcript(transcript)
    builder.add_scenes(scene_boundaries)
    builder.add_audio(audio_profile)
    builder.add_motion(motion_profile)
    builder.add_classification(content_info)

    # Run Vision + OCR (graceful — never crashes pipeline)
    _enrich_context_with_vision_ocr(builder, source_path, duration, fps,
                                     scene_boundaries, motion_profile, transcript)

    # Run sports analysis on the built context
    context = builder.build()

    try:
        from .sports import analyze_sports
        sports_result = analyze_sports(context)
        if sports_result and getattr(sports_result, "is_sports", False):
            builder.add_sports(sports_result)
            context = builder.build()
    except Exception:
        pass  # Sports is optional

    # --- Run Director ---
    content_type = content_info.get("content_type", "other")
    decisions = direct(context, num_clips=len(highlights), content_type=content_type)

    if not decisions:
        raise RuntimeError("Director produced no decisions")

    # --- Render each decision ---
    print(f"[pipeline/local] Rendering {len(decisions)} directed clips...", flush=True)
    shorts: List[Dict] = []

    for i, decision in enumerate(decisions, 1):
        plan = decision.story_plan
        title = plan.title or f"Clip {i}"
        print(
            f"\n[pipeline/local] === Directed Clip {i}/{len(decisions)}: {title} ===",
            flush=True,
        )
        print(
            f"[pipeline/local] Narrative: {len(plan.narrative.beats)} beats, "
            f"score={decision.overall_score:.2f}",
            flush=True,
        )

        try:
            output_path = render_story_plan(
                source_path,
                plan,
                video_context=context,
                aspect_ratio=aspect_ratio,
                include_subtitles=True,
                include_graphics=True,
                audio_normalize=True,
            )

            shorts.append({
                "title": title,
                "start_time": plan.start_time,
                "end_time": plan.end_time,
                "score": int(decision.overall_score * 100),
                "hook_sentence": plan.hook_text,
                "virality_reason": plan.peak_moment,
                "narrative_score": decision.narrative_score,
                "retention_score": decision.viewer_retention_score,
                "clip_url": output_path,
            })
        except Exception as e:
            print(f"[pipeline/local] Directed clip {i} failed: {e}", flush=True)
            # Fallback: render this clip with legacy clipper
            from .local.clipper import crop_clip_local
            try:
                fallback_path = crop_clip_local(
                    source_path, plan.start_time, plan.end_time,
                    aspect_ratio=aspect_ratio,
                )
                shorts.append({
                    "title": title,
                    "start_time": plan.start_time,
                    "end_time": plan.end_time,
                    "score": int(decision.overall_score * 100),
                    "hook_sentence": plan.hook_text,
                    "clip_url": fallback_path,
                })
            except Exception as e2:
                print(f"[pipeline/local] Fallback also failed: {e2}", flush=True)
                shorts.append({
                    "title": title,
                    "start_time": plan.start_time,
                    "end_time": plan.end_time,
                    "score": int(decision.overall_score * 100),
                    "clip_url": None,
                    "error": str(e2),
                })

    if not shorts:
        raise RuntimeError("All directed renders failed")

    successful = sum(1 for s in shorts if s.get("clip_url"))
    print(
        f"\n[pipeline/local] Director complete: {successful}/{len(shorts)} clips rendered",
        flush=True,
    )
    return shorts


def _enrich_context_with_vision_ocr(
    builder: object,
    source_path: str,
    duration: float,
    fps: float,
    scene_boundaries: Optional[List],
    motion_profile: object,
    transcript: Dict,
) -> None:
    """Run Vision and OCR analysis to enrich VideoContext.

    Graceful: if dependencies are missing or models unavailable,
    silently skips without crashing the pipeline.
    """
    transcript_text = " ".join(
        seg.get("text", "") for seg in transcript.get("segments", [])
    )

    # Vision analysis
    try:
        from .vision import analyze_vision
        from .vision.vision_analyzer import VisionConfig

        config = VisionConfig.from_env()
        # Only run if not explicitly disabled
        if config.model != "disabled":
            print("[pipeline/local] Running vision analysis...", flush=True)
            vision_result = analyze_vision(
                source_path,
                config=config,
                duration=duration,
                fps=fps,
                scene_boundaries=scene_boundaries,
                motion_profile=motion_profile,
                transcript_text=transcript_text,
            )
            if vision_result:
                builder.add_vision(vision_result)
                kf = getattr(vision_result, "keyframe_count", 0)
                ev = len(getattr(vision_result, "vision_events", []))
                print(f"[pipeline/local] Vision: {kf} keyframes, {ev} events", flush=True)
    except Exception as e:
        print(f"[pipeline/local] Vision skipped: {e}", flush=True)

    # OCR analysis
    try:
        from .ocr import analyze_ocr
        from .ocr.ocr_analyzer import OCRConfig

        ocr_config = OCRConfig.from_env()
        if ocr_config.backend != "disabled":
            print("[pipeline/local] Running OCR analysis...", flush=True)
            ocr_result = analyze_ocr(
                source_path,
                config=ocr_config,
                duration=duration,
                scene_boundaries=scene_boundaries,
            )
            if ocr_result:
                builder.add_ocr_analysis(ocr_result)
                regions = getattr(ocr_result, "text_region_count", 0)
                ev = len(getattr(ocr_result, "ocr_events", []))
                print(f"[pipeline/local] OCR: {regions} regions, {ev} events", flush=True)
    except Exception as e:
        print(f"[pipeline/local] OCR skipped: {e}", flush=True)


def _generate_metadata(
    shorts: List[Dict],
    transcript: Dict,
    content_info: Dict,
) -> List[Dict]:
    """Generate metadata for each rendered short using available context.

    Uses content classification, transcript, and clip data to produce
    title, description, hashtags, keywords, and category.
    """
    content_type = content_info.get("content_type", "other")
    energy = content_info.get("energy", "moderate")

    metadata_list: List[Dict] = []
    for clip in shorts:
        title = clip.get("title", "")
        start = float(clip.get("start_time", 0))
        end = float(clip.get("end_time", 0))
        hook = clip.get("hook_sentence", "")

        # Extract transcript for this clip
        segments = transcript.get("segments", [])
        clip_text = " ".join(
            s.get("text", "").strip()
            for s in segments
            if s.get("start", 0) >= start and s.get("end", 0) <= end
        )

        # Generate hashtags from content type
        hashtags = _content_type_hashtags(content_type)

        # Extract keywords from clip text
        keywords = _extract_keywords(clip_text, content_type)

        # Build description
        description = hook if hook else (clip_text[:150] + "..." if len(clip_text) > 150 else clip_text)

        # Category mapping
        category = _map_category(content_type)

        metadata_list.append({
            "title": title or "Untitled Short",
            "description": description,
            "hashtags": hashtags,
            "keywords": keywords,
            "category": category,
            "content_type": content_type,
            "language": transcript.get("language", "en"),
        })

    return metadata_list


def _content_type_hashtags(content_type: str) -> List[str]:
    """Generate relevant hashtags based on content type."""
    base = ["#shorts", "#viral"]
    type_tags = {
        "football": ["#football", "#soccer", "#goal", "#highlights"],
        "sports": ["#sports", "#highlights", "#bestmoments"],
        "podcast": ["#podcast", "#clips", "#conversation"],
        "gaming": ["#gaming", "#gameplay", "#gamer"],
        "interview": ["#interview", "#conversation", "#insight"],
        "comedy": ["#comedy", "#funny", "#lol"],
        "education": ["#education", "#learning", "#howto"],
        "tutorial": ["#tutorial", "#howto", "#tips"],
        "technology": ["#tech", "#technology", "#review"],
        "news": ["#news", "#breaking", "#update"],
        "motivation": ["#motivation", "#inspiration", "#mindset"],
        "travel": ["#travel", "#explore", "#adventure"],
    }
    return base + type_tags.get(content_type, ["#content"])


def _extract_keywords(text: str, content_type: str) -> List[str]:
    """Extract meaningful keywords from clip text."""
    if not text:
        return [content_type]

    # Simple keyword extraction: most frequent meaningful words
    stop_words = {
        "the", "a", "an", "is", "it", "to", "and", "of", "in", "for",
        "on", "that", "this", "with", "you", "he", "she", "they", "we",
        "was", "are", "be", "have", "has", "had", "do", "does", "did",
        "but", "or", "so", "if", "at", "by", "from", "not", "will",
        "can", "all", "just", "very", "what", "there", "when", "who",
        "how", "its", "my", "your", "his", "her", "our", "their",
    }
    words = text.lower().split()
    meaningful = [w.strip(".,!?;:'\"") for w in words if len(w) > 3 and w.lower() not in stop_words]

    # Count frequencies
    freq: Dict[str, int] = {}
    for w in meaningful:
        freq[w] = freq.get(w, 0) + 1

    # Top keywords
    sorted_kw = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [kw for kw, _ in sorted_kw[:8]]


def _map_category(content_type: str) -> str:
    """Map content type to a YouTube-style category."""
    mapping = {
        "football": "Sports",
        "sports": "Sports",
        "basketball": "Sports",
        "podcast": "Entertainment",
        "gaming": "Gaming",
        "interview": "People & Blogs",
        "comedy": "Comedy",
        "education": "Education",
        "tutorial": "Howto & Style",
        "technology": "Science & Technology",
        "news": "News & Politics",
        "motivation": "People & Blogs",
        "travel": "Travel & Events",
    }
    return mapping.get(content_type, "Entertainment")


def _run_analysis(source_path: str):
    """Run multi-modal analysis on the source video.

    Returns (audio_profile, motion_profile, scene_boundaries).
    All are optional — if an analysis fails, returns None for that signal.
    """
    from .analysis.audio_energy import analyze_audio_energy, AudioEnergyProfile
    from .analysis.motion import analyze_motion, MotionProfile
    from .analysis.scene_detect import detect_scenes, SceneBoundary

    print("\n[pipeline/local] === Multi-modal Analysis ===", flush=True)

    # Audio energy analysis
    audio_profile = None
    try:
        audio_profile = analyze_audio_energy(source_path)
    except Exception as e:
        print(f"[pipeline/local] Audio analysis failed (non-fatal): {e}", flush=True)

    # Motion analysis
    motion_profile = None
    try:
        motion_profile = analyze_motion(source_path)
    except Exception as e:
        print(f"[pipeline/local] Motion analysis failed (non-fatal): {e}", flush=True)

    # Scene detection
    scene_boundaries = None
    try:
        scene_boundaries = detect_scenes(source_path)
    except Exception as e:
        print(f"[pipeline/local] Scene detection failed (non-fatal): {e}", flush=True)

    print("[pipeline/local] === Analysis Complete ===\n", flush=True)
    return audio_profile, motion_profile, scene_boundaries


def _run_api(
    youtube_url: str,
    num_clips: int,
    aspect_ratio: str,
    download_format: str,
    language: Optional[str],
) -> Dict:
    source_url = download_youtube(youtube_url, fmt=download_format)

    transcript = transcribe(source_url, language=language)
    if not transcript["segments"]:
        raise RuntimeError(
            "Whisper produced no segments. The video may have no detectable speech."
        )

    # API mode: no local analysis available, use transcript-only highlights
    highlights_result = get_highlights(
        transcript, num_clips=num_clips, llm_fn=call_muapi_llm
    )
    all_highlights: List[Dict] = highlights_result.get("highlights", [])
    if not all_highlights:
        raise RuntimeError("Highlight generator returned zero clips.")

    top = sorted(
        all_highlights, key=lambda h: int(h.get("score", 0)), reverse=True
    )[:num_clips]
    print(f"[pipeline] cropping {len(top)} of {len(all_highlights)} candidates", flush=True)

    # Apply boundary refinement (transcript-only in API mode)
    top = refine_highlights(top, transcript)

    shorts = crop_highlights(source_url, top, aspect_ratio=aspect_ratio)

    return {
        "mode": "api",
        "source_video_url": source_url,
        "transcript": transcript,
        "highlights": all_highlights,
        "shorts": shorts,
    }


def generate_shorts(
    youtube_url: str,
    num_clips: int = 3,
    aspect_ratio: str = "9:16",
    download_format: str = "720",
    language: Optional[str] = None,
    mode: str = "api",
) -> Dict:
    """Run the full pipeline and return a structured result.

    Args:
        youtube_url: source URL.
        num_clips: how many shorts to render.
        aspect_ratio: e.g. "9:16", "1:1".
        download_format: source resolution ("360" / "480" / "720" / "1080").
        language: ISO-639-1 to force Whisper language detection.
        mode: "api" (default, MuAPI) or "local" (yt-dlp + faster-whisper +
            OpenAI or Gemini + ffmpeg).

    Returns:
        {
          "mode": "api" | "local",
          "source_video_url": str,
          "transcript": {...},
          "highlights": [...],
          "shorts": [...],
        }
    """
    mode = (mode or "api").lower()
    if mode == "local":
        return _run_local(youtube_url, num_clips, aspect_ratio, download_format, language)
    if mode == "api":
        return _run_api(youtube_url, num_clips, aspect_ratio, download_format, language)
    raise ValueError(f"Unknown mode: {mode!r}. Use 'api' or 'local'.")
