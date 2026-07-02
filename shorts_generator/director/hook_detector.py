"""Hook Detector — finds the strongest opening moments for a Short.

The first 3 seconds determine whether a viewer stays or scrolls.
This module identifies moments that create instant engagement:
    - Curiosity gaps ("You won't believe...")
    - Shock moments (sudden crowd eruption)
    - Visual spectacle (goal, dunk, explosion)
    - Bold statements
    - Questions
    - Mid-action starts (already exciting)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .emotion_curve import EmotionCurve


@dataclass
class HookCandidate:
    """A potential hook (opening) for a Short."""
    timestamp: float = 0.0
    hook_type: str = ""  # action, question, statement, spectacle, curiosity, shock
    strength: float = 0.0  # [0.0, 1.0] — how compelling this hook is
    text: str = ""  # Opening text/quote if available
    description: str = ""
    energy_at_hook: float = 0.0
    curiosity_at_hook: float = 0.0


# Hook type weights per content type
HOOK_WEIGHTS: Dict[str, Dict[str, float]] = {
    "football": {
        "action": 1.0,
        "spectacle": 0.9,
        "shock": 0.8,
        "statement": 0.5,
        "question": 0.3,
        "curiosity": 0.4,
    },
    "podcast": {
        "statement": 1.0,
        "question": 0.9,
        "curiosity": 0.8,
        "shock": 0.7,
        "action": 0.2,
        "spectacle": 0.2,
    },
    "gaming": {
        "action": 1.0,
        "shock": 0.9,
        "spectacle": 0.8,
        "statement": 0.4,
        "question": 0.3,
        "curiosity": 0.5,
    },
    "interview": {
        "question": 1.0,
        "statement": 0.9,
        "curiosity": 0.8,
        "shock": 0.6,
        "action": 0.2,
        "spectacle": 0.2,
    },
    "comedy": {
        "statement": 0.9,
        "curiosity": 0.8,
        "shock": 0.7,
        "question": 0.6,
        "action": 0.3,
        "spectacle": 0.4,
    },
    "education": {
        "question": 1.0,
        "curiosity": 0.9,
        "statement": 0.8,
        "spectacle": 0.4,
        "shock": 0.3,
        "action": 0.2,
    },
}


def detect_hooks(
    video_context: Any,
    emotion_curve: EmotionCurve,
    content_type: str = "other",
    max_hooks: int = 20,
) -> List[HookCandidate]:
    """Detect all potential hook moments in the video.

    Args:
        video_context: Populated VideoContext.
        emotion_curve: Pre-built EmotionCurve.
        content_type: Content type for weight selection.
        max_hooks: Maximum hooks to return.

    Returns:
        List of HookCandidate sorted by strength.
    """
    hooks: List[HookCandidate] = []
    weights = HOOK_WEIGHTS.get(content_type, HOOK_WEIGHTS.get("football", {}))

    # --- Source 1: High-energy peaks (action/spectacle hooks) ---
    peaks = emotion_curve.get_peaks(threshold=0.5, min_gap=8.0)
    for peak in peaks[:15]:
        # Start just before the peak for build-up
        hook_time = max(0.0, peak.time - 2.0)
        hook_type = "spectacle" if peak.importance > 0.6 else "action"
        strength = peak.energy * weights.get(hook_type, 0.5)
        hooks.append(HookCandidate(
            timestamp=hook_time,
            hook_type=hook_type,
            strength=min(1.0, strength),
            energy_at_hook=peak.energy,
            curiosity_at_hook=peak.composite_score,
            description=f"Energy peak ({peak.energy:.2f})",
        ))

    # --- Source 2: Questions in transcript ---
    segments = getattr(video_context, "transcript_segments", [])
    for seg in segments:
        text = getattr(seg, "text", "")
        if "?" in text and len(text) > 15:
            ts = getattr(seg, "start", 0.0)
            ef = emotion_curve.get_at(ts)
            hooks.append(HookCandidate(
                timestamp=ts,
                hook_type="question",
                strength=min(1.0, 0.5 + ef.curiosity * 0.3) * weights.get("question", 0.5),
                text=text[:60],
                energy_at_hook=ef.energy,
                curiosity_at_hook=ef.curiosity,
                description=f"Question: {text[:40]}",
            ))

    # --- Source 3: Bold statements (short, punchy sentences) ---
    for seg in segments:
        text = getattr(seg, "text", "").strip()
        if (
            len(text) > 10
            and len(text) < 80
            and "?" not in text
            and (text[0].isupper() or "!" in text)
        ):
            ts = getattr(seg, "start", 0.0)
            ef = emotion_curve.get_at(ts)
            # Exclamation marks or ALL CAPS suggest emphasis
            emphasis = text.count("!") * 0.1 + (0.2 if text.isupper() else 0.0)
            if ef.energy > 0.3 or emphasis > 0:
                hooks.append(HookCandidate(
                    timestamp=ts,
                    hook_type="statement",
                    strength=min(1.0, (ef.energy + emphasis) * 0.7) * weights.get("statement", 0.5),
                    text=text[:60],
                    energy_at_hook=ef.energy,
                    curiosity_at_hook=ef.curiosity,
                    description=f"Statement: {text[:40]}",
                ))

    # --- Source 4: Sports events (goal, dunk, etc.) ---
    sports_events = getattr(video_context, "sports_events", [])
    for se in sports_events:
        ts = getattr(se, "timestamp", 0.0)
        imp = getattr(se, "importance", 0.0)
        if imp > 0.5:
            hook_time = max(0.0, ts - 3.0)  # Start before the event
            ef = emotion_curve.get_at(hook_time)
            hooks.append(HookCandidate(
                timestamp=hook_time,
                hook_type="spectacle",
                strength=min(1.0, imp * 0.9) * weights.get("spectacle", 0.5),
                energy_at_hook=ef.energy,
                curiosity_at_hook=imp,
                description=f"Sports: {getattr(se, 'event_type', 'event')}",
            ))

    # --- Source 5: Curiosity gaps (build-ups) ---
    for i, peak in enumerate(peaks[:10]):
        buildup = emotion_curve.get_buildup_before(peak.time, window=8.0)
        if buildup > 0.3:
            hook_time = max(0.0, peak.time - 8.0)
            ef = emotion_curve.get_at(hook_time)
            hooks.append(HookCandidate(
                timestamp=hook_time,
                hook_type="curiosity",
                strength=min(1.0, buildup * 1.2) * weights.get("curiosity", 0.5),
                energy_at_hook=ef.energy,
                curiosity_at_hook=buildup,
                description=f"Build-up to peak (slope={buildup:.2f})",
            ))

    # Deduplicate nearby hooks (within 3 seconds)
    hooks.sort(key=lambda h: h.strength, reverse=True)
    deduped: List[HookCandidate] = []
    for hook in hooks:
        if not any(abs(hook.timestamp - d.timestamp) < 3.0 for d in deduped):
            deduped.append(hook)
        if len(deduped) >= max_hooks:
            break

    return deduped
