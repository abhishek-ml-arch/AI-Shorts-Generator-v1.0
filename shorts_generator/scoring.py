"""Multi-signal weighted scoring for highlight quality.

Combines multiple signals to produce a final quality score for each
highlight candidate. This replaces simple LLM-only scoring with a
data-driven approach.

Scoring inputs:
  - LLM confidence (base score from transcript analysis)
  - Audio energy (crowd intensity, commentator excitement)
  - Motion intensity (action, camera movement)
  - Scene quality (clean boundaries, no mid-scene cuts)
  - Speech intensity (talking speed, emphasis)
  - Duration quality (how close to ideal duration)
  - Context quality (setup + payoff present)
  - Ending quality (clean ending, not abrupt)
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ScoreBreakdown:
    """Detailed scoring breakdown for a single highlight."""
    llm_score: float = 0.0          # Original LLM score [0-100]
    audio_energy: float = 0.0       # Audio energy score [0-100]
    motion_score: float = 0.0       # Motion intensity score [0-100]
    scene_quality: float = 0.0      # Scene boundary alignment [0-100]
    speech_intensity: float = 0.0   # Speech density/emphasis [0-100]
    duration_quality: float = 0.0   # Duration optimality [0-100]
    context_quality: float = 0.0    # Setup+payoff presence [0-100]
    ending_quality: float = 0.0     # Clean ending score [0-100]
    final_score: float = 0.0        # Weighted final score [0-100]

# ---------------------------------------------------------------------------
# Weight profiles per content type
# ---------------------------------------------------------------------------

# Default weights (sum to 1.0)
DEFAULT_WEIGHTS = {
    "llm_score": 0.30,
    "audio_energy": 0.15,
    "motion_score": 0.10,
    "scene_quality": 0.10,
    "speech_intensity": 0.10,
    "duration_quality": 0.10,
    "context_quality": 0.10,
    "ending_quality": 0.05,
}

# Content-type specific weight overrides
CONTENT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "sports": {
        "llm_score": 0.20,
        "audio_energy": 0.25,   # Crowd/commentator excitement is key
        "motion_score": 0.20,   # Action matters a lot
        "scene_quality": 0.05,
        "speech_intensity": 0.05,
        "duration_quality": 0.10,
        "context_quality": 0.10,
        "ending_quality": 0.05,
    },
    "podcast": {
        "llm_score": 0.35,      # Transcript quality is paramount
        "audio_energy": 0.10,
        "motion_score": 0.02,   # Motion doesn't matter in podcasts
        "scene_quality": 0.05,
        "speech_intensity": 0.15,
        "duration_quality": 0.10,
        "context_quality": 0.15,  # Setup+payoff is critical
        "ending_quality": 0.08,
    },
    "interview": {
        "llm_score": 0.35,
        "audio_energy": 0.08,
        "motion_score": 0.02,
        "scene_quality": 0.05,
        "speech_intensity": 0.15,
        "duration_quality": 0.10,
        "context_quality": 0.18,
        "ending_quality": 0.07,
    },
    "tutorial": {
        "llm_score": 0.30,
        "audio_energy": 0.05,
        "motion_score": 0.05,
        "scene_quality": 0.10,
        "speech_intensity": 0.15,
        "duration_quality": 0.15,
        "context_quality": 0.15,
        "ending_quality": 0.05,
    },
    "comedy": {
        "llm_score": 0.30,
        "audio_energy": 0.20,   # Laughter/audience reaction
        "motion_score": 0.05,
        "scene_quality": 0.05,
        "speech_intensity": 0.10,
        "duration_quality": 0.10,
        "context_quality": 0.12,
        "ending_quality": 0.08,
    },
    "gaming": {
        "llm_score": 0.20,
        "audio_energy": 0.20,   # Player reactions
        "motion_score": 0.25,   # Action is key
        "scene_quality": 0.05,
        "speech_intensity": 0.05,
        "duration_quality": 0.10,
        "context_quality": 0.10,
        "ending_quality": 0.05,
    },
    "travel": {
        "llm_score": 0.25,
        "audio_energy": 0.10,
        "motion_score": 0.15,   # Visual beauty / movement
        "scene_quality": 0.15,  # Clean scene boundaries matter
        "speech_intensity": 0.08,
        "duration_quality": 0.10,
        "context_quality": 0.10,
        "ending_quality": 0.07,
    },
    "motivation": {
        "llm_score": 0.35,
        "audio_energy": 0.10,
        "motion_score": 0.03,
        "scene_quality": 0.05,
        "speech_intensity": 0.18,
        "duration_quality": 0.10,
        "context_quality": 0.12,
        "ending_quality": 0.07,
    },
}


# ---------------------------------------------------------------------------
# Individual signal scoring functions
# ---------------------------------------------------------------------------

def _score_audio_energy(
    highlight: Dict,
    audio_profile: Optional[object],
) -> float:
    """Score based on audio energy in the highlight's time range."""
    if audio_profile is None or not hasattr(audio_profile, "get_energy_in_range"):
        return 50.0  # Neutral if no audio data

    start = float(highlight["start_time"])
    end = float(highlight["end_time"])

    avg_energy = audio_profile.get_energy_in_range(start, end)
    peak_energy = audio_profile.get_peak_in_range(start, end)
    crowd = audio_profile.get_crowd_intensity(start, end)
    slope = audio_profile.get_energy_slope_in_range(start, end)

    # Normalize to 0-100
    energy_score = min(100.0, avg_energy * 300)  # RMS of 0.33 = 100
    peak_bonus = min(20.0, peak_energy * 50)
    crowd_bonus = crowd * 30.0
    slope_bonus = max(0.0, min(15.0, slope * 100))

    return min(100.0, energy_score + peak_bonus + crowd_bonus + slope_bonus)


def _score_motion(
    highlight: Dict,
    motion_profile: Optional[object],
) -> float:
    """Score based on motion intensity in the highlight's time range."""
    if motion_profile is None or not hasattr(motion_profile, "get_motion_in_range"):
        return 50.0  # Neutral if no motion data

    start = float(highlight["start_time"])
    end = float(highlight["end_time"])

    avg_motion = motion_profile.get_motion_in_range(start, end)
    peak_motion = motion_profile.get_peak_motion_in_range(start, end)

    # Normalize: motion intensity of 0.5 = 75, 1.0 = 100
    score = min(100.0, avg_motion * 150 + peak_motion * 20)
    return score


def _score_scene_quality(
    highlight: Dict,
    scene_boundaries: Optional[List],
) -> float:
    """Score how well the highlight aligns with scene boundaries.

    Higher score if start/end are near scene cuts (clean transitions).
    """
    if not scene_boundaries:
        return 70.0  # No scenes detected = neutral-positive

    start = float(highlight["start_time"])
    end = float(highlight["end_time"])

    # Check if start is near a scene boundary (within 2s)
    start_aligned = any(
        abs(b.timestamp - start) < 2.0 for b in scene_boundaries
    )
    # Check if end is near a scene boundary
    end_aligned = any(
        abs(b.timestamp - end) < 2.0 for b in scene_boundaries
    )
    # Check no scene cut happens in the middle (bad = cutting mid-scene)
    mid_cuts = sum(
        1 for b in scene_boundaries
        if start + 3.0 < b.timestamp < end - 3.0
    )

    score = 60.0
    if start_aligned:
        score += 15.0
    if end_aligned:
        score += 15.0
    # Penalize many mid-scene cuts (means we're spanning too many scenes)
    if mid_cuts > 5:
        score -= 15.0
    elif mid_cuts > 3:
        score -= 5.0

    return max(0.0, min(100.0, score))


def _score_speech_intensity(
    highlight: Dict,
    transcript: Dict,
) -> float:
    """Score based on speech density and emphasis in the highlight range."""
    segments = transcript.get("segments", [])
    start = float(highlight["start_time"])
    end = float(highlight["end_time"])
    duration = end - start

    if duration <= 0:
        return 0.0

    # Find segments in range
    relevant = [
        s for s in segments
        if s["end"] > start and s["start"] < end
    ]

    if not relevant:
        return 20.0  # No speech = low score

    # Speech coverage ratio
    speech_time = sum(
        min(s["end"], end) - max(s["start"], start)
        for s in relevant
    )
    coverage = speech_time / duration

    # Word density (words per second)
    total_words = sum(len(s.get("text", "").split()) for s in relevant)
    words_per_sec = total_words / duration if duration > 0 else 0

    # Emphasis indicators (exclamation, questions)
    emphasis_count = sum(
        s.get("text", "").count("!") + s.get("text", "").count("?")
        for s in relevant
    )

    score = coverage * 50.0  # 50% speech coverage = 25 points
    score += min(30.0, words_per_sec * 10)  # 3 wps = 30 points
    score += min(20.0, emphasis_count * 5)   # 4 emphasis marks = 20 points

    return min(100.0, score)


def _score_duration_quality(highlight: Dict) -> float:
    """Score based on how close duration is to the ideal range (25-45s)."""
    start = float(highlight["start_time"])
    end = float(highlight["end_time"])
    duration = end - start

    # Ideal range: 25-45 seconds
    if 25.0 <= duration <= 45.0:
        return 100.0
    elif 20.0 <= duration < 25.0:
        return 80.0
    elif 45.0 < duration <= 60.0:
        return 75.0
    elif 15.0 <= duration < 20.0:
        return 50.0
    elif 60.0 < duration <= 90.0:
        return 50.0
    elif duration < 15.0:
        return 20.0
    else:  # > 90s
        return 30.0


def _score_context_quality(
    highlight: Dict,
    transcript: Dict,
) -> float:
    """Score based on whether the clip has proper setup and payoff.

    Good clips start with context (a question, a statement that sets up)
    and end with resolution (an answer, a punchline, a conclusion).
    """
    segments = transcript.get("segments", [])
    start = float(highlight["start_time"])
    end = float(highlight["end_time"])

    # Find first and last segments in range
    first_seg = None
    last_seg = None
    for s in segments:
        if s["end"] > start and s["start"] < end:
            if first_seg is None:
                first_seg = s
            last_seg = s

    score = 50.0  # Base score

    if first_seg:
        text = first_seg.get("text", "").strip().lower()
        # Bonus for strong hooks (questions, bold statements)
        if "?" in text:
            score += 15.0  # Starts with a question = good setup
        if any(hook in text for hook in [
            "the secret", "nobody", "here's", "let me tell",
            "the thing is", "what if", "imagine", "actually",
            "the truth", "this is why", "i'm going to show",
        ]):
            score += 10.0

    if last_seg:
        text = last_seg.get("text", "").strip()
        # Bonus for clean endings
        if text.endswith((".", "!", "?")):
            score += 10.0  # Ends at sentence boundary
        if any(end_phrase in text.lower() for end_phrase in [
            "that's it", "so yeah", "and that's", "simple as that",
            "that's the", "so there you", "boom", "done",
        ]):
            score += 10.0

    return min(100.0, score)


def _score_ending_quality(
    highlight: Dict,
    transcript: Dict,
) -> float:
    """Score the quality of the clip's ending.

    Penalizes abrupt endings, rewards natural pauses and conclusions.
    """
    segments = transcript.get("segments", [])
    end = float(highlight["end_time"])

    # Find segment at or near end time
    end_seg = None
    for s in segments:
        if s["start"] <= end <= s["end"] + 1.0:
            end_seg = s
            break

    if end_seg is None:
        # Ends in silence/gap between segments = clean
        return 80.0

    text = end_seg.get("text", "").strip()

    # Check if we're cutting mid-sentence
    if not text.endswith((".", "!", "?", "…")):
        return 30.0  # Bad: mid-sentence cut

    # Check if there's a natural pause after this segment
    next_seg = None
    for s in segments:
        if s["start"] > end_seg["end"]:
            next_seg = s
            break

    if next_seg and next_seg["start"] - end_seg["end"] > 1.0:
        return 95.0  # Natural pause after ending = excellent

    return 70.0  # Ends at sentence but no pause


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_highlights(
    highlights: List[Dict],
    transcript: Dict,
    content_type: str = "other",
    audio_profile: Optional[object] = None,
    motion_profile: Optional[object] = None,
    scene_boundaries: Optional[List] = None,
) -> List[Dict]:
    """Apply weighted multi-signal scoring to all highlights.

    Replaces the raw LLM score with a composite score based on
    multiple analysis signals.

    Args:
        highlights: List of highlight dicts with start_time, end_time, score.
        transcript: Full transcript with segments.
        content_type: Detected content type for weight selection.
        audio_profile: AudioEnergyProfile (or None).
        motion_profile: MotionProfile (or None).
        scene_boundaries: List of SceneBoundary (or None).

    Returns:
        Same highlights list with updated 'score' and added 'score_breakdown'.
    """
    weights = CONTENT_WEIGHTS.get(content_type, DEFAULT_WEIGHTS)

    print(
        f"[scoring] Scoring {len(highlights)} highlights "
        f"(type={content_type}, weights={list(weights.keys())})",
        flush=True,
    )

    for h in highlights:
        llm_score = float(h.get("score", 50))
        audio_score = _score_audio_energy(h, audio_profile)
        motion_score = _score_motion(h, motion_profile)
        scene_score = _score_scene_quality(h, scene_boundaries)
        speech_score = _score_speech_intensity(h, transcript)
        duration_score = _score_duration_quality(h)
        context_score = _score_context_quality(h, transcript)
        ending_score = _score_ending_quality(h, transcript)

        # Compute weighted final score
        final = (
            weights["llm_score"] * llm_score
            + weights["audio_energy"] * audio_score
            + weights["motion_score"] * motion_score
            + weights["scene_quality"] * scene_score
            + weights["speech_intensity"] * speech_score
            + weights["duration_quality"] * duration_score
            + weights["context_quality"] * context_score
            + weights["ending_quality"] * ending_score
        )

        breakdown = ScoreBreakdown(
            llm_score=round(llm_score, 1),
            audio_energy=round(audio_score, 1),
            motion_score=round(motion_score, 1),
            scene_quality=round(scene_score, 1),
            speech_intensity=round(speech_score, 1),
            duration_quality=round(duration_score, 1),
            context_quality=round(context_score, 1),
            ending_quality=round(ending_score, 1),
            final_score=round(final, 1),
        )

        h["score"] = int(round(final))
        h["score_breakdown"] = {
            "llm": breakdown.llm_score,
            "audio": breakdown.audio_energy,
            "motion": breakdown.motion_score,
            "scene": breakdown.scene_quality,
            "speech": breakdown.speech_intensity,
            "duration": breakdown.duration_quality,
            "context": breakdown.context_quality,
            "ending": breakdown.ending_quality,
            "final": breakdown.final_score,
        }

    # Log top scores
    sorted_hl = sorted(highlights, key=lambda x: x.get("score", 0), reverse=True)
    for i, h in enumerate(sorted_hl[:5]):
        bd = h.get("score_breakdown", {})
        print(
            f"[scoring]   #{i+1} score={h['score']:3d} "
            f"(llm={bd.get('llm',0):.0f} audio={bd.get('audio',0):.0f} "
            f"motion={bd.get('motion',0):.0f} speech={bd.get('speech',0):.0f}) "
            f"'{h.get('title', '?')[:35]}'",
            flush=True,
        )

    return highlights
