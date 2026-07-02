"""Enhanced Content Classifier for the Understanding Engine.

Replaces the simple transcript-only classifier with a multimodal approach
that combines transcript, visual cues, motion, and audio to determine
video content type with confidence.

Supported categories:
    football, podcast, gaming, technology, interview, education,
    movie, comedy, animals, cars, travel, news, other
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

LLMFn = Callable[[str], str]

# ---------------------------------------------------------------------------
# Content type registry
# ---------------------------------------------------------------------------

CONTENT_TYPES: List[str] = [
    "football",
    "podcast",
    "gaming",
    "technology",
    "interview",
    "education",
    "movie",
    "comedy",
    "animals",
    "cars",
    "travel",
    "news",
    "other",
]

# Mapping from new types to the legacy types used by existing scoring/prompts
LEGACY_TYPE_MAP: Dict[str, str] = {
    "football": "sports",
    "podcast": "podcast",
    "gaming": "gaming",
    "technology": "tutorial",
    "interview": "interview",
    "education": "tutorial",
    "movie": "other",
    "comedy": "comedy",
    "animals": "travel",
    "cars": "travel",
    "travel": "travel",
    "news": "news",
    "other": "other",
}

# ---------------------------------------------------------------------------
# Signal-based heuristic scoring
# ---------------------------------------------------------------------------

# Keywords that suggest a content type from transcript
KEYWORD_SIGNALS: Dict[str, List[str]] = {
    "football": [
        "goal", "offside", "penalty", "referee", "halftime", "free kick",
        "corner", "striker", "goalkeeper", "red card", "yellow card",
        "match", "league", "champions", "premier league", "fifa",
        "tackle", "header", "cross", "dribble", "shoot",
    ],
    "podcast": [
        "episode", "podcast", "listeners", "subscribe", "welcome back",
        "today's guest", "let's talk about", "so tell me", "that's a great point",
        "sponsor", "patreon",
    ],
    "gaming": [
        "gg", "clutch", "headshot", "respawn", "noob", "stream", "chat",
        "twitch", "lets go", "ez", "rage quit", "nerf", "buff", "meta",
        "fortnite", "minecraft", "valorant", "apex", "warzone",
    ],
    "technology": [
        "algorithm", "api", "code", "database", "framework", "deploy",
        "javascript", "python", "machine learning", "ai", "startup",
        "software", "hardware", "processor", "gpu", "benchmark",
    ],
    "interview": [
        "tell me about", "how did you", "what's your", "in your experience",
        "career", "when you started", "what advice", "your journey",
    ],
    "education": [
        "lesson", "chapter", "example", "formula", "equation", "theorem",
        "homework", "student", "teacher", "class", "lecture",
        "step one", "step two", "first thing", "remember",
    ],
    "comedy": [
        "haha", "joke", "funny", "laugh", "punchline", "audience",
        "stand up", "roast", "comedy", "hilarious",
    ],
    "animals": [
        "dog", "cat", "puppy", "kitten", "animal", "wildlife",
        "pet", "zoo", "breed", "veterinarian", "species",
    ],
    "cars": [
        "horsepower", "engine", "turbo", "mph", "0-60", "exhaust",
        "transmission", "drift", "race", "circuit", "lap time",
        "ferrari", "lamborghini", "porsche", "tesla", "bmw",
    ],
    "travel": [
        "hotel", "flight", "destination", "beach", "mountain",
        "backpack", "trip", "journey", "explore", "passport",
        "culture", "local food", "tourist",
    ],
    "news": [
        "breaking", "report", "according to", "officials", "government",
        "president", "minister", "election", "crisis", "investigation",
        "confirmed", "sources say", "statement",
    ],
}


def _score_keywords(transcript_text: str) -> Dict[str, float]:
    """Score each content type based on keyword frequency in transcript."""
    text_lower = transcript_text.lower()
    scores: Dict[str, float] = {}

    for content_type, keywords in KEYWORD_SIGNALS.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        # Normalize by number of keywords to avoid bias toward types with more keywords
        scores[content_type] = count / len(keywords) if keywords else 0.0

    return scores


def _score_audio_signals(audio_profile: Optional[Any]) -> Dict[str, float]:
    """Derive content type hints from audio characteristics."""
    scores: Dict[str, float] = {t: 0.0 for t in CONTENT_TYPES}

    if audio_profile is None or not hasattr(audio_profile, "mean_rms"):
        return scores

    mean_rms = audio_profile.mean_rms
    silence_ratio = getattr(audio_profile, "silence_ratio", 0.0)

    # High energy + crowd noise → sports
    if mean_rms > 0.15:
        scores["football"] += 0.3
        scores["gaming"] += 0.2
        scores["comedy"] += 0.1

    # Many silent gaps → interview/education/podcast
    if silence_ratio > 0.3:
        scores["interview"] += 0.2
        scores["education"] += 0.2
        scores["podcast"] += 0.15

    # Moderate energy, low silence → podcast/news
    if 0.05 < mean_rms < 0.12 and silence_ratio < 0.15:
        scores["podcast"] += 0.15
        scores["news"] += 0.1

    return scores


def _score_motion_signals(motion_profile: Optional[Any]) -> Dict[str, float]:
    """Derive content type hints from motion characteristics."""
    scores: Dict[str, float] = {t: 0.0 for t in CONTENT_TYPES}

    if motion_profile is None or not hasattr(motion_profile, "mean_motion"):
        return scores

    mean_motion = motion_profile.mean_motion
    high_ratio = getattr(motion_profile, "high_motion_ratio", 0.0)

    # Very high motion → sports/gaming/cars/travel
    if mean_motion > 0.3:
        scores["football"] += 0.3
        scores["cars"] += 0.2
        scores["gaming"] += 0.15
        scores["travel"] += 0.1

    # Very low motion → podcast/interview/education
    elif mean_motion < 0.05:
        scores["podcast"] += 0.3
        scores["interview"] += 0.25
        scores["education"] += 0.2

    # Moderate motion with high peaks → gaming/comedy
    elif high_ratio > 0.4:
        scores["gaming"] += 0.15
        scores["comedy"] += 0.1

    return scores


# ---------------------------------------------------------------------------
# LLM-based classification
# ---------------------------------------------------------------------------

CLASSIFICATION_PROMPT = """Analyze this video transcript and classify it into EXACTLY ONE content category.

Available categories:
- football: Football/soccer commentary, highlights, match analysis
- podcast: Long-form conversations, multiple speakers, casual discussion
- gaming: Gaming commentary, esports, walkthroughs, reactions
- technology: Tech reviews, coding tutorials, software/hardware
- interview: One-on-one or panel Q&A, host asking questions
- education: Educational content, lectures, how-to, academic
- movie: Movie clips, trailers, film analysis, cinematography
- comedy: Stand-up, sketches, funny moments, roasts, pranks
- animals: Animal content, wildlife, pets, nature
- cars: Automotive content, car reviews, racing, driving
- travel: Travel vlogs, location reviews, adventure content
- news: News reporting, current events, political commentary
- other: Anything that doesn't fit the above

Also assess:
- density: low (filler-heavy) / medium / high (dense content)
- energy: calm / moderate / high (excitement level)
- speakers: single / duo / multiple
- confidence: 0.0-1.0 how certain you are about the classification

{signal_hints}

Respond ONLY with JSON:
{{"content_type": "...", "density": "...", "energy": "...", "speakers": "...", "confidence": 0.0}}

Transcript sample:
{sample}"""


def classify_content(
    transcript_text: str,
    llm_fn: Optional[LLMFn] = None,
    audio_profile: Optional[Any] = None,
    motion_profile: Optional[Any] = None,
) -> Dict[str, Any]:
    """Classify video content type using multimodal signals.

    Combines:
        1. Keyword-based heuristic scoring (fast, no LLM needed)
        2. Audio signal scoring
        3. Motion signal scoring
        4. LLM classification (if llm_fn provided)

    The LLM result is weighted more heavily but heuristic scores break
    ties and provide fallback if the LLM fails.

    Args:
        transcript_text: Plain text transcript (or first ~4000 chars).
        llm_fn: Optional LLM callable for classification.
        audio_profile: Optional AudioEnergyProfile.
        motion_profile: Optional MotionProfile.

    Returns:
        Dict with: content_type, density, energy, speakers, confidence.
    """
    # --- Heuristic scoring ---
    keyword_scores = _score_keywords(transcript_text[:6000])
    audio_scores = _score_audio_signals(audio_profile)
    motion_scores = _score_motion_signals(motion_profile)

    # Combine heuristic scores
    combined: Dict[str, float] = {}
    for ct in CONTENT_TYPES:
        combined[ct] = (
            keyword_scores.get(ct, 0.0) * 0.5
            + audio_scores.get(ct, 0.0) * 0.25
            + motion_scores.get(ct, 0.0) * 0.25
        )

    heuristic_best = max(combined, key=lambda k: combined[k])
    heuristic_confidence = combined[heuristic_best]

    # --- LLM classification (if available) ---
    llm_result: Optional[Dict[str, Any]] = None
    if llm_fn is not None:
        llm_result = _classify_with_llm(
            transcript_text, llm_fn, audio_profile, motion_profile
        )

    # --- Final decision ---
    if llm_result and llm_result.get("content_type") in CONTENT_TYPES:
        # LLM wins but adjust confidence based on agreement with heuristics
        final_type = llm_result["content_type"]
        llm_confidence = float(llm_result.get("confidence", 0.7))

        if final_type == heuristic_best:
            # Full agreement — high confidence
            final_confidence = min(1.0, llm_confidence + 0.1)
        elif heuristic_confidence < 0.1:
            # Heuristics are ambiguous — trust LLM
            final_confidence = llm_confidence
        else:
            # Disagreement — lower confidence
            final_confidence = llm_confidence * 0.8

        return {
            "content_type": final_type,
            "density": llm_result.get("density", "medium"),
            "energy": llm_result.get("energy", "moderate"),
            "speakers": llm_result.get("speakers", "single"),
            "confidence": round(final_confidence, 2),
        }

    # Fallback to heuristic if LLM failed/unavailable
    # Combined score is keyword*0.5 + audio*0.25 + motion*0.25
    # A keyword score of 0.2 yields combined ~0.1 with no audio/motion
    if heuristic_confidence > 0.05:
        return {
            "content_type": heuristic_best,
            "density": "medium",
            "energy": "moderate",
            "speakers": "single",
            "confidence": round(min(0.6, heuristic_confidence * 3), 2),
        }

    return {
        "content_type": "other",
        "density": "medium",
        "energy": "moderate",
        "speakers": "single",
        "confidence": 0.0,
    }


def _classify_with_llm(
    transcript_text: str,
    llm_fn: LLMFn,
    audio_profile: Optional[Any],
    motion_profile: Optional[Any],
) -> Optional[Dict[str, Any]]:
    """Run LLM-based classification."""
    sample = transcript_text[:4000]

    # Build signal hints
    hints_parts: List[str] = []
    if audio_profile and hasattr(audio_profile, "mean_rms"):
        if audio_profile.mean_rms > 0.15:
            hints_parts.append("[Audio: HIGH energy, likely sports/gaming/comedy]")
        elif audio_profile.silence_ratio > 0.3:
            hints_parts.append("[Audio: Many silent gaps, likely interview/education]")

    if motion_profile and hasattr(motion_profile, "mean_motion"):
        if motion_profile.mean_motion > 0.3:
            hints_parts.append("[Video: HIGH motion, likely sports/gaming/cars]")
        elif motion_profile.mean_motion < 0.05:
            hints_parts.append("[Video: VERY LOW motion, likely podcast/interview]")

    signal_hints = "\n".join(hints_parts) if hints_parts else ""

    prompt = CLASSIFICATION_PROMPT.format(sample=sample, signal_hints=signal_hints)

    try:
        raw = llm_fn(prompt)
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            result = json.loads(text[start:end + 1])
        else:
            result = json.loads(text)

        ct = result.get("content_type", "other").lower().strip()
        if ct not in CONTENT_TYPES:
            ct = "other"
        result["content_type"] = ct
        return result

    except Exception as e:
        logger.warning("LLM classification failed: %s", e)
        return None


def get_legacy_content_type(content_type: str) -> str:
    """Map an understanding-layer content type to the legacy type.

    The existing scoring and prompt modules use a smaller set of types.
    This maps the expanded taxonomy back for backward compatibility.
    """
    return LEGACY_TYPE_MAP.get(content_type, "other")
