"""Intelligent highlight boundary refinement.

Post-processes raw LLM-generated highlights to produce broadcast-quality
clip boundaries comparable to Opus Clip / Vidyo.ai / Klap.

Features:
  1. Pre-roll: extend start 3–5s before the detected event
  2. Post-roll: extend end 5–8s after the event
  3. Celebration detection: extend if energy continues (capped)
  4. Replay detection: include replays that follow the event (capped)
  5. Speech-safe cuts: never cut mid-sentence
  6. Overlap resolution: shrink boundaries instead of merging
  7. Same-event merge: only merge if clips describe the same event
  8. Duration hard cap: never exceed 40s (absolute max 45s)
  9. Diversity preservation: always output N distinct clips when possible
"""

import logging
import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Pre-roll / post-roll (seconds)
PRE_ROLL_MIN: float = 3.0
PRE_ROLL_MAX: float = 5.0
POST_ROLL_MIN: float = 5.0
POST_ROLL_MAX: float = 8.0

# Duration targets (seconds)
TARGET_DURATION_MIN: float = 25.0
TARGET_DURATION_MAX: float = 40.0
ABSOLUTE_MAX_DURATION: float = 45.0  # Hard ceiling — never exceed
ABSOLUTE_MIN_DURATION: float = 20.0

# Same-event detection thresholds
TITLE_SIMILARITY_THRESHOLD: float = 0.6   # Titles must be >60% similar to merge
TRANSCRIPT_SIMILARITY_THRESHOLD: float = 0.5  # Transcript overlap >50% to merge
OVERLAP_MERGE_THRESHOLD: float = 0.5      # Time overlap >50% of shorter clip

# Celebration / energy continuation detection
CELEBRATION_KEYWORDS: List[str] = [
    "yeah", "yes", "woo", "wow", "oh my", "let's go", "incredible",
    "amazing", "unbelievable", "goal", "score", "winner", "champion",
    "beautiful", "fantastic", "brilliant", "perfect", "insane",
    "crazy", "huge", "massive", "clutch", "legendary",
]

# Replay indicators in transcript
REPLAY_KEYWORDS: List[str] = [
    "replay", "watch again", "look at that again", "one more time",
    "let's see that", "take another look", "slow motion", "slow-mo",
    "instant replay", "watch this",
]

# Sentence-ending punctuation patterns
_SENTENCE_END_PATTERN = re.compile(r"[.!?…]+\s*$")


# ---------------------------------------------------------------------------
# Transcript helpers
# ---------------------------------------------------------------------------

def _find_segment_at(segments: List[Dict], time: float) -> Optional[Dict]:
    """Find the transcript segment that contains the given time."""
    for seg in segments:
        if seg["start"] <= time <= seg["end"]:
            return seg
    return None


def _find_segment_before(segments: List[Dict], time: float) -> Optional[Dict]:
    """Find the last segment that ends before or at the given time."""
    result = None
    for seg in segments:
        if seg["end"] <= time + 0.5:
            result = seg
    return result


def _find_segments_in_range(
    segments: List[Dict], start: float, end: float
) -> List[Dict]:
    """Return all segments that overlap with [start, end]."""
    return [
        s for s in segments
        if s["end"] > start and s["start"] < end
    ]


def _get_text_in_range(segments: List[Dict], start: float, end: float) -> str:
    """Get concatenated transcript text within a time range."""
    relevant = _find_segments_in_range(segments, start, end)
    return " ".join(s.get("text", "").strip() for s in relevant)


def _sentence_ends_at(segment: Dict) -> bool:
    """Check if a segment's text ends at a sentence boundary."""
    text = segment.get("text", "").strip()
    if not text:
        return True
    return bool(_SENTENCE_END_PATTERN.search(text))


def _find_sentence_boundary_before(
    segments: List[Dict], time: float, max_search: float = 4.0
) -> float:
    """Find the nearest sentence boundary before `time`."""
    min_time = time - max_search
    candidates: List[float] = []

    for seg in reversed(segments):
        if seg["end"] > time + 0.1:
            continue
        if seg["end"] < min_time:
            break
        if _sentence_ends_at(seg):
            candidates.append(seg["end"])

    if candidates:
        return max(candidates)
    return time


def _find_sentence_boundary_after(
    segments: List[Dict], time: float, max_search: float = 4.0
) -> float:
    """Find the nearest sentence boundary after `time`."""
    max_time = time + max_search

    for seg in segments:
        if seg["start"] > max_time:
            break
        if seg["end"] < time - 0.1:
            continue
        if seg["end"] >= time and _sentence_ends_at(seg):
            return seg["end"]

    return time


# ---------------------------------------------------------------------------
# Celebration / Replay detection (capped to respect duration limits)
# ---------------------------------------------------------------------------

def _detect_celebration_continuation(
    segments: List[Dict],
    event_end: float,
    max_extension: float = 6.0,
) -> float:
    """Detect if celebratory energy continues after event_end.

    Capped at max_extension to prevent runaway clip duration.
    """
    search_end = event_end + max_extension
    post_segments = _find_segments_in_range(segments, event_end, search_end)

    celebration_end = event_end
    for seg in post_segments:
        text_lower = seg.get("text", "").lower()
        has_celebration = any(kw in text_lower for kw in CELEBRATION_KEYWORDS)
        has_exclamation = "!" in seg.get("text", "")
        is_short_burst = len(text_lower.strip()) < 25

        if has_celebration or (has_exclamation and is_short_burst):
            celebration_end = seg["end"]
        else:
            break

    return min(celebration_end, event_end + max_extension)


def _detect_replay(
    segments: List[Dict],
    event_end: float,
    max_search: float = 8.0,
) -> float:
    """Detect if a replay occurs immediately after the event.

    Capped to prevent clips from becoming too long.
    """
    search_end = event_end + max_search
    post_segments = _find_segments_in_range(segments, event_end, search_end)

    for seg in post_segments:
        text_lower = seg.get("text", "").lower()
        if any(kw in text_lower for kw in REPLAY_KEYWORDS):
            # Include replay but cap extension
            replay_end = min(seg["end"] + 3.0, event_end + max_search)
            return replay_end

    return event_end


# ---------------------------------------------------------------------------
# Pre-roll / Post-roll
# ---------------------------------------------------------------------------

def _compute_pre_roll(
    segments: List[Dict],
    original_start: float,
    video_duration: float,
) -> float:
    """Compute intelligent pre-roll start time (3–5s before event)."""
    target_start = max(0.0, original_start - 4.0)
    best_start = target_start

    for seg in segments:
        if seg["start"] > original_start:
            break
        if abs(seg["start"] - target_start) <= 2.0:
            prev_seg = _find_segment_before(segments, seg["start"])
            if prev_seg is None or _sentence_ends_at(prev_seg):
                best_start = seg["start"]
                break

    min_start = max(0.0, original_start - PRE_ROLL_MAX)
    max_start = max(0.0, original_start - PRE_ROLL_MIN)
    best_start = max(min_start, min(max_start, best_start))

    return max(0.0, best_start)


def _compute_post_roll(
    segments: List[Dict],
    original_end: float,
    video_duration: float,
    remaining_budget: float = 999.0,
) -> float:
    """Compute intelligent post-roll end time.

    Args:
        remaining_budget: Maximum seconds we can extend (respects duration cap).
    """
    # Base post-roll (5s — conservative to avoid over-extension)
    max_post = min(POST_ROLL_MAX, remaining_budget)
    target_end = min(video_duration, original_end + min(5.0, max_post))

    # Celebration — only if budget allows
    if remaining_budget > 5.0:
        celebration_end = _detect_celebration_continuation(
            segments, original_end, max_extension=min(6.0, remaining_budget - 2.0)
        )
        if celebration_end > target_end:
            target_end = min(celebration_end, original_end + remaining_budget)

    # Replay — only if budget allows
    if remaining_budget > 8.0:
        replay_end = _detect_replay(
            segments, original_end, max_search=min(8.0, remaining_budget - 2.0)
        )
        if replay_end > target_end:
            target_end = min(replay_end, original_end + remaining_budget)

    # Find sentence boundary (never cut mid-sentence)
    sentence_end = _find_sentence_boundary_after(segments, target_end, max_search=2.0)
    if sentence_end > target_end and sentence_end <= original_end + remaining_budget:
        target_end = sentence_end

    return min(video_duration, target_end)


# ---------------------------------------------------------------------------
# Speech-safe cut validation
# ---------------------------------------------------------------------------

def _ensure_speech_safe_start(segments: List[Dict], start_time: float) -> float:
    """Ensure start doesn't cut mid-speech."""
    seg_at = _find_segment_at(segments, start_time)
    if seg_at is None:
        return start_time

    if start_time - seg_at["start"] < 0.5:
        return seg_at["start"]

    prev_boundary = _find_sentence_boundary_before(segments, start_time, max_search=3.0)
    if prev_boundary < start_time - 0.5:
        return prev_boundary

    return seg_at["start"]


def _ensure_speech_safe_end(
    segments: List[Dict], end_time: float, video_duration: float
) -> float:
    """Ensure end doesn't cut mid-speech."""
    seg_at = _find_segment_at(segments, end_time)
    if seg_at is None:
        return end_time

    if _sentence_ends_at(seg_at):
        return min(video_duration, seg_at["end"] + 0.2)

    boundary = _find_sentence_boundary_after(segments, end_time, max_search=3.0)
    return min(video_duration, boundary + 0.2)


# ---------------------------------------------------------------------------
# Duration enforcement (hard cap at 40s target, 45s absolute max)
# ---------------------------------------------------------------------------

def _enforce_duration(
    start_time: float,
    end_time: float,
    segments: List[Dict],
    video_duration: float,
) -> Tuple[float, float]:
    """Enforce duration: target 25–40s, hard max 45s, minimum 20s."""
    duration = end_time - start_time

    # Within target range — no change
    if TARGET_DURATION_MIN <= duration <= TARGET_DURATION_MAX:
        return start_time, end_time

    # Too short — extend
    if duration < ABSOLUTE_MIN_DURATION:
        deficit = ABSOLUTE_MIN_DURATION - duration
        extend_start = min(deficit / 2, start_time)
        extend_end = deficit - extend_start

        new_start = start_time - extend_start
        new_end = min(video_duration, end_time + extend_end)

        new_duration = new_end - new_start
        if new_duration < ABSOLUTE_MIN_DURATION:
            remaining = ABSOLUTE_MIN_DURATION - new_duration
            if new_start > 0:
                new_start = max(0.0, new_start - remaining)
            elif new_end < video_duration:
                new_end = min(video_duration, new_end + remaining)

        new_start = _ensure_speech_safe_start(segments, new_start)
        new_end = _ensure_speech_safe_end(segments, new_end, video_duration)
        return new_start, new_end

    if duration < TARGET_DURATION_MIN:
        deficit = TARGET_DURATION_MIN - duration
        new_end = min(video_duration, end_time + deficit)
        new_end = _ensure_speech_safe_end(segments, new_end, video_duration)

        if new_end - start_time < TARGET_DURATION_MIN:
            remaining = TARGET_DURATION_MIN - (new_end - start_time)
            new_start = max(0.0, start_time - remaining)
            new_start = _ensure_speech_safe_start(segments, new_start)
            return new_start, new_end

        return start_time, new_end

    # Too long — trim from end (hard cap)
    if duration > ABSOLUTE_MAX_DURATION:
        new_end = start_time + TARGET_DURATION_MAX
        cut_boundary = _find_sentence_boundary_before(segments, new_end, max_search=5.0)
        if cut_boundary > start_time + ABSOLUTE_MIN_DURATION:
            new_end = cut_boundary + 0.2
        else:
            new_end = start_time + TARGET_DURATION_MAX
        return start_time, min(video_duration, new_end)

    if duration > TARGET_DURATION_MAX:
        # Between 40–45s — try to trim to a sentence boundary
        new_end = start_time + TARGET_DURATION_MAX
        cut_boundary = _find_sentence_boundary_before(segments, new_end, max_search=3.0)
        if cut_boundary > start_time + TARGET_DURATION_MIN:
            new_end = cut_boundary + 0.2
        # If we can't find a good boundary, allow up to ABSOLUTE_MAX
        if end_time - start_time <= ABSOLUTE_MAX_DURATION:
            return start_time, end_time
        return start_time, min(video_duration, new_end)

    return start_time, end_time


# ---------------------------------------------------------------------------
# Same-event detection (smart merge logic)
# ---------------------------------------------------------------------------

def _title_similarity(a: str, b: str) -> float:
    """Compute title similarity using SequenceMatcher (0.0 to 1.0)."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _transcript_overlap(
    segments: List[Dict],
    start_a: float, end_a: float,
    start_b: float, end_b: float,
) -> float:
    """Compute what fraction of transcript words are shared between two ranges."""
    text_a = _get_text_in_range(segments, start_a, end_a).lower().split()
    text_b = _get_text_in_range(segments, start_b, end_b).lower().split()

    if not text_a or not text_b:
        return 0.0

    set_a = set(text_a)
    set_b = set(text_b)
    intersection = len(set_a & set_b)
    shorter = min(len(set_a), len(set_b))

    return intersection / shorter if shorter > 0 else 0.0


def _is_same_event(
    h1: Dict, h2: Dict, segments: List[Dict]
) -> bool:
    """Determine if two highlights describe the same event.

    Requires ALL THREE:
      1. Title similarity >60%
      2. Transcript word overlap >50%
      3. Time overlap >50% of the shorter clip

    Time overlap alone is NOT sufficient — the LLM often generates
    overlapping time ranges for distinct moments.
    """
    start_a = float(h1["start_time"])
    end_a = float(h1["end_time"])
    start_b = float(h2["start_time"])
    end_b = float(h2["end_time"])

    # Time overlap check (required but not sufficient)
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)
    time_overlap = max(0.0, overlap_end - overlap_start)
    shorter_dur = min(end_a - start_a, end_b - start_b)

    if shorter_dur <= 0:
        return False

    time_overlap_ratio = time_overlap / shorter_dur
    if time_overlap_ratio < OVERLAP_MERGE_THRESHOLD:
        # Less than 50% time overlap — definitely different events
        return False

    # Title similarity check (required)
    title_sim = _title_similarity(
        h1.get("title", ""), h2.get("title", "")
    )
    if title_sim < TITLE_SIMILARITY_THRESHOLD:
        return False

    # Transcript similarity check (required)
    transcript_sim = _transcript_overlap(
        segments, start_a, end_a, start_b, end_b
    )
    if transcript_sim < TRANSCRIPT_SIMILARITY_THRESHOLD:
        return False

    # All three conditions met — same event
    print(
        f"[refiner] Same-event detected: "
        f"title_sim={title_sim:.2f} transcript_sim={transcript_sim:.2f} "
        f"time_overlap={time_overlap_ratio:.2f} "
        f"'{h1.get('title', '?')[:25]}' ≈ '{h2.get('title', '?')[:25]}'",
        flush=True,
    )
    return True


def _merge_same_events(
    highlights: List[Dict], segments: List[Dict]
) -> List[Dict]:
    """Merge only highlights that describe the same event.

    Unlike the previous approach, this does NOT merge based on proximity
    or small gaps. Only merges when content analysis confirms same event.
    """
    if len(highlights) <= 1:
        return highlights

    sorted_hl = sorted(highlights, key=lambda h: float(h["start_time"]))
    merged: List[Dict] = [sorted_hl[0].copy()]

    for h in sorted_hl[1:]:
        prev = merged[-1]

        if _is_same_event(prev, h, segments):
            # Same event — merge (take union of time, keep higher score)
            new_start = min(float(prev["start_time"]), float(h["start_time"]))
            new_end = max(float(prev["end_time"]), float(h["end_time"]))

            if int(h.get("score", 0)) > int(prev.get("score", 0)):
                merged[-1] = h.copy()

            merged[-1]["start_time"] = new_start
            merged[-1]["end_time"] = new_end
            logger.debug(
                "Same-event merge: '%s' + '%s'",
                prev.get("title", "?")[:25], h.get("title", "?")[:25],
            )
        else:
            merged.append(h.copy())

    return merged


# ---------------------------------------------------------------------------
# Overlap resolution (shrink instead of merge)
# ---------------------------------------------------------------------------

def _resolve_overlaps(highlights: List[Dict], segments: List[Dict]) -> List[Dict]:
    """Resolve overlapping clips by shrinking boundaries, NOT merging.

    When pre/post-roll causes two distinct highlights to overlap,
    shrink the overlapping region by trimming the post-roll of the
    earlier clip and/or pre-roll of the later clip.

    Preserves clip diversity by keeping all highlights separate.
    """
    if len(highlights) <= 1:
        return highlights

    sorted_hl = sorted(highlights, key=lambda h: float(h["start_time"]))
    result: List[Dict] = []

    for i, h in enumerate(sorted_hl):
        h = h.copy()
        if i > 0:
            prev = result[-1]
            prev_end = float(prev["end_time"])
            curr_start = float(h["start_time"])

            if curr_start < prev_end:
                # Overlap detected — shrink boundaries
                overlap = prev_end - curr_start
                midpoint = curr_start + overlap / 2.0

                # Try to find speech-safe cut points near midpoint
                new_prev_end = _find_sentence_boundary_before(
                    segments, midpoint, max_search=overlap / 2 + 1.0
                )
                new_curr_start = _find_sentence_boundary_after(
                    segments, midpoint, max_search=overlap / 2 + 1.0
                )

                # Ensure we actually resolved the overlap
                if new_prev_end >= new_curr_start:
                    new_prev_end = midpoint - 0.5
                    new_curr_start = midpoint + 0.5

                # Don't shrink below minimum duration
                prev_start = float(prev["start_time"])
                if new_prev_end - prev_start >= ABSOLUTE_MIN_DURATION:
                    prev["end_time"] = round(new_prev_end, 2)
                    result[-1] = prev

                curr_end = float(h["end_time"])
                if curr_end - new_curr_start >= ABSOLUTE_MIN_DURATION:
                    h["start_time"] = round(new_curr_start, 2)

        result.append(h)

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def refine_highlights(
    highlights: List[Dict],
    transcript: Dict,
    video_duration: float = 0.0,
) -> List[Dict]:
    """Apply intelligent boundary refinement to raw LLM-generated highlights.

    Pipeline:
    1. Merge ONLY same-event duplicates (title + transcript similarity)
    2. For each highlight:
       a. Apply pre-roll (3–5s)
       b. Apply post-roll (5–8s, budget-aware)
       c. Speech-safe boundaries
       d. Duration enforcement (hard cap 40s target, 45s max)
    3. Resolve overlaps by SHRINKING boundaries (not merging)
    4. Final speech-safe + duration validation

    Args:
        highlights: List of highlight dicts with 'start_time' and 'end_time'.
        transcript: Full transcript dict with 'segments' and 'duration'.
        video_duration: Total video duration. If 0, uses transcript duration.

    Returns:
        Refined list of highlights with adjusted boundaries.
        Always preserves clip count unless clips are true duplicates.
    """
    segments = transcript.get("segments", [])
    if video_duration <= 0:
        video_duration = transcript.get("duration", 0.0)
    if video_duration <= 0 and segments:
        video_duration = segments[-1]["end"]

    if not highlights or not segments:
        return highlights

    input_count = len(highlights)
    print(
        f"[refiner] Refining {input_count} highlights "
        f"(video: {video_duration:.0f}s, segments: {len(segments)})",
        flush=True,
    )

    # Step 1: Merge ONLY true same-event duplicates
    refined = _merge_same_events(highlights, segments)
    if len(refined) < input_count:
        print(
            f"[refiner] Same-event merge: {input_count} → {len(refined)} highlights",
            flush=True,
        )

    # Step 2: Apply boundary refinement to each highlight
    result: List[Dict] = []
    for h in refined:
        original_start = float(h["start_time"])
        original_end = float(h["end_time"])
        original_duration = original_end - original_start

        # 2a. Pre-roll
        new_start = _compute_pre_roll(segments, original_start, video_duration)

        # 2b. Post-roll — budget-aware (respect duration cap)
        elapsed_so_far = original_end - new_start
        remaining_budget = max(0.0, TARGET_DURATION_MAX - elapsed_so_far)
        new_end = _compute_post_roll(
            segments, original_end, video_duration,
            remaining_budget=remaining_budget,
        )

        # 2c. Speech-safe boundaries
        new_start = _ensure_speech_safe_start(segments, new_start)
        new_end = _ensure_speech_safe_end(segments, new_end, video_duration)

        # 2d. Hard duration enforcement
        new_start, new_end = _enforce_duration(
            new_start, new_end, segments, video_duration
        )

        # Final clamp
        new_start = max(0.0, new_start)
        new_end = min(video_duration, new_end)

        # Ensure minimum viable clip
        if new_end - new_start < 5.0:
            new_start = original_start
            new_end = original_end

        h_refined = h.copy()
        h_refined["start_time"] = round(new_start, 2)
        h_refined["end_time"] = round(new_end, 2)
        result.append(h_refined)

    # Step 3: Resolve overlaps by shrinking (NOT merging)
    result = _resolve_overlaps(result, segments)

    # Step 4: Final validation pass
    final: List[Dict] = []
    for h in result:
        start = float(h["start_time"])
        end = float(h["end_time"])

        # Final speech-safe check
        start = _ensure_speech_safe_start(segments, start)
        end = _ensure_speech_safe_end(segments, end, video_duration)

        # Final duration cap (absolute safety net)
        duration = end - start
        if duration > ABSOLUTE_MAX_DURATION:
            end = start + TARGET_DURATION_MAX
            end = _find_sentence_boundary_before(segments, end, max_search=3.0)
            end = max(end, start + ABSOLUTE_MIN_DURATION)

        h["start_time"] = round(max(0.0, start), 2)
        h["end_time"] = round(min(video_duration, end), 2)
        final.append(h)

    # Report
    for h in final:
        duration = float(h["end_time"]) - float(h["start_time"])
        print(
            f"[refiner]   {h.get('title', '?')[:40]:40s} "
            f"{h['start_time']:6.1f}s → {h['end_time']:6.1f}s "
            f"({duration:.0f}s) score={h.get('score', '?')}",
            flush=True,
        )

    if len(final) < input_count:
        print(
            f"[refiner] Note: {input_count} → {len(final)} "
            f"(same-event duplicates merged)",
            flush=True,
        )

    return final
