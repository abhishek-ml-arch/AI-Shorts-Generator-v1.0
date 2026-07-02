"""Find the most viral-worthy highlights in a transcript.

Uses content-type-specific prompts and multi-signal analysis to select
highlights that feel professionally edited rather than randomly chosen.

The LLM call is pluggable via the `llm_fn` argument so the same prompts can
drive either MuAPI (default, --mode api) or a direct local LLM client
(--mode local).
"""
import json
import re
from typing import Callable, Dict, List, Optional

from . import muapi
from .content_classifier import get_specialized_prompt

LLMFn = Callable[[str], str]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

HIGHLIGHT_SYSTEM_PROMPT = """You are a professional short-form video editor.

{specialized_prompt}

---

ANALYSIS CONTEXT:
Content type: {content_type} | Density: {density} | Energy: {energy}
{analysis_context}

---

YOUR TASK: Identify the most clip-worthy moments from this transcript.

CRITICAL RULES:
- Each clip must tell a COMPLETE STORY (setup → event → payoff)
- Every clip must open with a HOOK in the first 3 seconds
- Duration target: 25-45 seconds. Shorter (15-24s) only for perfect one-liners. Longer (46-60s) only when the story arc demands it.
- NEVER cut mid-sentence or mid-thought
- NEVER start a clip with confusion (viewer must immediately understand context)
- NEVER end abruptly — end on a natural conclusion, reaction, or pause
- Clips must not significantly overlap each other
- Score 0-100 on viral potential considering the content type
- Generate {num_clips_instruction}

For EACH highlight provide:
- title: compelling short title
- start_time: where to begin (include setup/context)
- end_time: where to end (include payoff/reaction)
- score: 0-100 viral potential
- hook_sentence: the opening line that grabs attention
- virality_reason: one sentence explaining why this works

Respond ONLY with valid JSON (no markdown, no explanation):
{{"highlights":[{{"title":"string","start_time":float,"end_time":float,"score":int,"hook_sentence":"string","virality_reason":"string"}}]}}"""


CHUNK_SIZE_SECONDS = 1200       # 20-min chunks for long videos
LONG_VIDEO_THRESHOLD = 1800     # chunk videos longer than 30 min
CHUNK_OVERLAP_SECONDS = 60
GPT_CALL_TIMEOUT_SECONDS = 300
MAX_HIGHLIGHT_API_ATTEMPTS = 3


# ---------------------------------------------------------------------------
# MuAPI LLM backend (API mode default)
# ---------------------------------------------------------------------------

def call_muapi_llm(prompt: str) -> str:
    """Default LLM backend: MuAPI gpt-5-mini."""
    result = muapi.run(
        "gpt-5-mini",
        {"prompt": prompt},
        label="gpt-5-mini",
        timeout=GPT_CALL_TIMEOUT_SECONDS,
    )

    outputs = result.get("outputs")
    if isinstance(outputs, list) and outputs and isinstance(outputs[0], str) and outputs[0].strip():
        return outputs[0]

    for key in ("output", "text", "response", "result", "content"):
        v = result.get(key)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, dict):
            inner = v.get("text") or v.get("content")
            if isinstance(inner, str) and inner.strip():
                return inner
        if isinstance(v, list) and v and isinstance(v[0], str):
            return v[0]

    raise RuntimeError(f"Could not extract gpt-5-mini text from response: {result}")


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _parse_json_loose(raw: str) -> Dict:
    """Parse JSON that may be wrapped in markdown fences."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])
        raise


def _coerce_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _sanitize_highlights(raw_highlights: object, duration: float) -> List[Dict]:
    """Normalize model output into the expected shape; skip invalid entries."""
    if not isinstance(raw_highlights, list):
        return []

    max_end = duration if duration > 0 else float("inf")
    cleaned: List[Dict] = []
    for item in raw_highlights:
        if not isinstance(item, dict):
            continue

        start = _coerce_float(item.get("start_time"), default=-1.0)
        end = _coerce_float(item.get("end_time"), default=-1.0)
        if start < 0 or end <= start:
            continue

        if max_end != float("inf"):
            start = min(start, max_end)
            end = min(end, max_end)
            if end <= start:
                continue

        cleaned.append(
            {
                "title": str(item.get("title") or "Untitled Highlight").strip(),
                "start_time": start,
                "end_time": end,
                "score": max(0, min(100, _coerce_int(item.get("score"), default=0))),
                "hook_sentence": str(item.get("hook_sentence") or "").strip(),
                "virality_reason": str(item.get("virality_reason") or "").strip(),
            }
        )

    return cleaned


# ---------------------------------------------------------------------------
# Transcript helpers
# ---------------------------------------------------------------------------

def build_transcript_text(transcript: Dict) -> str:
    """Format transcript segments with timestamps for LLM consumption.

    Used as a simpler alternative to build_enriched_transcript_text when
    no audio/motion profiles are available (e.g., API mode).
    """
    segments = transcript.get("segments", [])
    return "\n".join(f"[{s['start']:.1f}s] {s['text'].strip()}" for s in segments)


def build_enriched_transcript_text(
    transcript: Dict,
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
) -> str:
    """Build transcript with inline energy/motion annotations.

    Adds markers like [🔊HIGH] or [⚡ACTION] to help the LLM
    identify high-energy moments it cannot hear from text alone.
    """
    segments = transcript.get("segments", [])
    lines: List[str] = []

    for s in segments:
        time = s["start"]
        text = s["text"].strip()
        markers: List[str] = []

        # Audio energy markers
        if audio_profile and hasattr(audio_profile, "get_energy_at"):
            energy = audio_profile.get_energy_at(time)
            if energy > 0.25:
                markers.append("🔊LOUD")
            elif energy > 0.15:
                markers.append("🔊energy")

        # Motion markers
        if motion_profile and hasattr(motion_profile, "get_motion_at"):
            motion = motion_profile.get_motion_at(time)
            if motion > 0.6:
                markers.append("⚡ACTION")
            elif motion > 0.3:
                markers.append("⚡motion")

        marker_str = f" [{' '.join(markers)}]" if markers else ""
        lines.append(f"[{time:.1f}s]{marker_str} {text}")

    return "\n".join(lines)


def chunk_transcript(transcript: Dict) -> List[Dict]:
    """Split long transcripts into overlapping chunks."""
    segments = transcript.get("segments", [])
    duration = transcript.get("duration", segments[-1]["end"] if segments else 0)
    chunks = []
    start = 0
    while start < duration:
        end = min(start + CHUNK_SIZE_SECONDS, duration)
        chunk_segs = [
            s for s in segments
            if s["start"] >= start and s["end"] <= end + CHUNK_OVERLAP_SECONDS
        ]
        if chunk_segs:
            chunk = dict(transcript)
            chunk["segments"] = chunk_segs
            chunk["duration"] = end - start
            chunk["_offset"] = start
            chunks.append(chunk)
        start += CHUNK_SIZE_SECONDS - CHUNK_OVERLAP_SECONDS
    return chunks


# ---------------------------------------------------------------------------
# Analysis context builder
# ---------------------------------------------------------------------------

def _build_analysis_context(
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
    scene_count: int = 0,
) -> str:
    """Build a text summary of analysis signals for the LLM prompt."""
    parts: List[str] = []

    if audio_profile and hasattr(audio_profile, "mean_rms"):
        energy_level = "high" if audio_profile.mean_rms > 0.12 else (
            "low" if audio_profile.mean_rms < 0.04 else "moderate"
        )
        parts.append(f"Audio energy: {energy_level} (silence {audio_profile.silence_ratio:.0%})")

    if motion_profile and hasattr(motion_profile, "mean_motion"):
        motion_level = "high" if motion_profile.mean_motion > 0.2 else (
            "low" if motion_profile.mean_motion < 0.05 else "moderate"
        )
        parts.append(f"Visual motion: {motion_level}")

    if scene_count > 0:
        parts.append(f"Scene cuts detected: {scene_count}")

    parts.append(
        "Markers in transcript: 🔊LOUD = audio peak, ⚡ACTION = high motion. "
        "Prioritize moments with these markers."
    )

    return "\n".join(parts) if parts else "No additional analysis available."


# ---------------------------------------------------------------------------
# Core highlight generation
# ---------------------------------------------------------------------------

def call_highlight_api(
    transcript_text: str,
    content_info: Dict,
    duration: float,
    num_clips: int,
    is_chunk: bool = False,
    llm_fn: LLMFn = call_muapi_llm,
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
    scene_count: int = 0,
) -> Dict:
    """Call the LLM with a specialized prompt to generate highlights."""
    content_type = content_info.get("content_type", "other")
    specialized = get_specialized_prompt(content_type)
    analysis_context = _build_analysis_context(
        audio_profile, motion_profile, scene_count
    )

    target = max(num_clips * 2, 5)
    natural_max = max(2 if is_chunk else 3, int(duration / 60))
    min_clips = min(target, natural_max, 10)

    system = HIGHLIGHT_SYSTEM_PROMPT.format(
        specialized_prompt=specialized,
        content_type=content_type,
        density=content_info.get("density", "medium"),
        energy=content_info.get("energy", "moderate"),
        analysis_context=analysis_context,
        num_clips_instruction=f"at least {min_clips} highlights",
    )

    base_prompt = f"{system}\n\nTranscript:\n{transcript_text}"
    prompt = base_prompt
    last_error = "unknown"

    for attempt in range(1, MAX_HIGHLIGHT_API_ATTEMPTS + 1):
        raw = llm_fn(prompt)
        try:
            parsed = _parse_json_loose(raw)
            highlights = _sanitize_highlights(
                parsed.get("highlights"), duration=duration
            )
            if highlights:
                return {"highlights": highlights}
            last_error = "no valid highlights in response"
        except Exception as e:
            last_error = str(e)

        if attempt < MAX_HIGHLIGHT_API_ATTEMPTS:
            print(
                f"[highlights] attempt {attempt}/{MAX_HIGHLIGHT_API_ATTEMPTS} "
                f"failed ({last_error}); retrying",
                flush=True,
            )
            prompt = (
                base_prompt
                + "\n\nIMPORTANT: Return ONLY valid JSON with a top-level 'highlights' array."
                + " Each item MUST include: title, start_time, end_time, score, hook_sentence, virality_reason."
                + " No markdown fences. No commentary. JSON only."
            )

    raise RuntimeError(
        f"Highlight generator failed after {MAX_HIGHLIGHT_API_ATTEMPTS} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_highlights(
    transcript: Dict,
    num_clips: int = 3,
    llm_fn: Optional[LLMFn] = None,
    content_info: Optional[Dict] = None,
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
    scene_count: int = 0,
) -> Dict:
    """Main entry point — returns {highlights: [...]} sorted by score.

    Args:
        transcript: Full transcript with segments and duration.
        num_clips: Target number of clips.
        llm_fn: LLM callable (defaults to MuAPI).
        content_info: Pre-computed content classification (optional).
        audio_profile: AudioEnergyProfile (optional).
        motion_profile: MotionProfile (optional).
        scene_count: Number of detected scene boundaries.

    Returns:
        {"highlights": [...]} sorted by score descending.
    """
    from .content_classifier import classify_content

    llm_fn = llm_fn or call_muapi_llm
    duration = transcript.get("duration", 0)

    # Content classification (use provided or detect)
    if content_info is None:
        content_info = classify_content(
            transcript, llm_fn, audio_profile, motion_profile
        )

    content_type = content_info.get("content_type", "other")
    print(
        f"[highlights] content={content_type} "
        f"density={content_info.get('density')} "
        f"energy={content_info.get('energy')} "
        f"duration={duration:.0f}s",
        flush=True,
    )

    # Build enriched transcript with audio/motion markers
    if duration >= LONG_VIDEO_THRESHOLD:
        chunks = chunk_transcript(transcript)
        print(f"[highlights] long video — splitting into {len(chunks)} chunks", flush=True)
        all_highlights: List[Dict] = []
        for i, chunk in enumerate(chunks):
            offset = chunk.get("_offset", 0)
            text = build_enriched_transcript_text(
                chunk, audio_profile, motion_profile
            )
            print(f"[highlights] chunk {i + 1}/{len(chunks)} (offset {offset:.0f}s)", flush=True)
            result = call_highlight_api(
                text, content_info, chunk["duration"],
                num_clips=num_clips, is_chunk=True, llm_fn=llm_fn,
                audio_profile=audio_profile,
                motion_profile=motion_profile,
                scene_count=scene_count,
            )
            for h in result.get("highlights", []):
                h["start_time"] = float(h["start_time"]) + offset
                h["end_time"] = float(h["end_time"]) + offset
                all_highlights.append(h)
        highlights = all_highlights
    else:
        text = build_enriched_transcript_text(
            transcript, audio_profile, motion_profile
        )
        result = call_highlight_api(
            text, content_info, duration,
            num_clips=num_clips, llm_fn=llm_fn,
            audio_profile=audio_profile,
            motion_profile=motion_profile,
            scene_count=scene_count,
        )
        highlights = result.get("highlights", [])

    return {"highlights": highlights, "content_info": content_info}
