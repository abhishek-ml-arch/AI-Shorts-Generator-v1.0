"""Clip Planner — determines optimal start/end points with narrative awareness.

Given a peak moment (the most important event), the planner works backwards
and forwards to find the optimal clip boundaries that create a complete story.

Unlike simple timestamp trimming, the planner:
    - Finds a natural opening (sentence start, scene boundary)
    - Ensures the hook lands in the first 3 seconds
    - Includes build-up before the peak
    - Includes reaction/celebration after the peak
    - Finds a clean ending (sentence end, pause, scene boundary)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .emotion_curve import EmotionCurve, EmotionFrame
from .hook_detector import HookCandidate
from .pacing import PacingProfile
from .story_builder import (
    BeatType,
    NarrativeArc,
    StoryBeat,
    StoryPlan,
    ZoomRecommendation,
    ReplayRecommendation,
    FreezeRecommendation,
    OverlayRecommendation,
    SubtitleTiming,
)

logger = logging.getLogger(__name__)


@dataclass
class ClipPlan:
    """A planned clip with narrative structure."""
    story_plan: StoryPlan = field(default_factory=StoryPlan)
    hook: Optional[HookCandidate] = None
    peak_time: float = 0.0
    peak_importance: float = 0.0


def plan_clip(
    peak_time: float,
    hook: HookCandidate,
    emotion_curve: EmotionCurve,
    pacing: PacingProfile,
    video_context: Any,
    content_type: str = "other",
) -> ClipPlan:
    """Plan a single clip around a peak moment.

    Args:
        peak_time: The timestamp of the most important moment.
        hook: The selected hook for this clip.
        emotion_curve: Per-second emotion data.
        pacing: Pacing profile for this content type.
        video_context: Full VideoContext for context.
        content_type: Content type string.

    Returns:
        ClipPlan with full StoryPlan.
    """
    duration = getattr(video_context, "duration", 0.0)

    # --- Determine clip boundaries ---
    # Hook is where we start
    clip_start = hook.timestamp

    # End: after the reaction/celebration dies down
    clip_end = _find_clean_ending(
        peak_time, emotion_curve, pacing, duration
    )

    # Ensure minimum/maximum duration
    planned_duration = clip_end - clip_start
    if planned_duration < pacing.min_duration:
        clip_end = min(duration, clip_start + pacing.min_duration)
    elif planned_duration > pacing.max_duration:
        clip_end = clip_start + pacing.max_duration

    planned_duration = clip_end - clip_start

    # --- Build narrative arc ---
    narrative = _build_narrative_arc(
        clip_start, clip_end, peak_time, hook, emotion_curve, pacing
    )

    # --- Generate enhancements ---
    zooms = _plan_zooms(peak_time, emotion_curve, video_context, pacing)
    replays = _plan_replays(peak_time, pacing, video_context)
    freezes = _plan_freezes(peak_time, pacing, emotion_curve)
    overlays = _plan_overlays(clip_start, clip_end, video_context)
    subtitles = _plan_subtitles(clip_start, clip_end, video_context, narrative)

    # --- Score the plan ---
    narrative_score = _score_narrative(narrative, emotion_curve)
    retention_score = _score_retention(hook, narrative, emotion_curve)
    emotion_score = _score_emotion(clip_start, clip_end, emotion_curve)

    # --- Collect emotions present ---
    emotions = set()
    for frame in emotion_curve.get_range(clip_start, clip_end):
        if frame.emotion != "neutral":
            emotions.add(frame.emotion)

    # --- Peak description ---
    peak_desc = ""
    sports_events = getattr(video_context, "sports_events", [])
    for se in sports_events:
        ts = getattr(se, "timestamp", 0.0)
        if abs(ts - peak_time) < 5.0:
            peak_desc = getattr(se, "description", "")[:60]
            break
    if not peak_desc:
        peak_frame = emotion_curve.get_at(peak_time)
        peak_desc = f"{peak_frame.emotion} peak (energy={peak_frame.energy:.2f})"

    story_plan = StoryPlan(
        start_time=clip_start,
        end_time=clip_end,
        narrative=narrative,
        title=hook.text[:50] if hook.text else peak_desc[:50],
        hook_text=hook.text,
        content_type=content_type,
        zoom_recommendations=zooms,
        replay_recommendations=replays,
        freeze_recommendations=freezes,
        overlay_recommendations=overlays,
        subtitle_timings=subtitles,
        narrative_score=narrative_score,
        viewer_retention_score=retention_score,
        emotion_score=emotion_score,
        peak_moment=peak_desc,
        emotions_present=list(emotions),
    )

    return ClipPlan(
        story_plan=story_plan,
        hook=hook,
        peak_time=peak_time,
        peak_importance=emotion_curve.get_at(peak_time).importance,
    )


# ---------------------------------------------------------------------------
# Narrative arc construction
# ---------------------------------------------------------------------------

def _build_narrative_arc(
    start: float,
    end: float,
    peak_time: float,
    hook: HookCandidate,
    curve: EmotionCurve,
    pacing: PacingProfile,
) -> NarrativeArc:
    """Build narrative beats from start to end around the peak."""
    total = end - start
    beats: List[StoryBeat] = []

    # Hook beat: first few seconds
    hook_end = min(start + pacing.hook_duration, peak_time)
    beats.append(StoryBeat(
        beat_type=BeatType.HOOK,
        start_time=start,
        end_time=hook_end,
        description=hook.description or "Opening hook",
        energy_level=hook.energy_at_hook,
        emotion=curve.get_at(start).emotion,
        text=hook.text,
    ))

    # Context: after hook, before buildup
    context_end = min(hook_end + pacing.context_duration, peak_time - pacing.buildup_duration)
    if context_end > hook_end + 1.0:
        beats.append(StoryBeat(
            beat_type=BeatType.CONTEXT,
            start_time=hook_end,
            end_time=context_end,
            description="Setting context",
            energy_level=curve.get_average_energy(hook_end, context_end),
            emotion=curve.get_at(hook_end).emotion,
        ))
    else:
        context_end = hook_end

    # Build-up: rising tension before peak
    buildup_start = context_end
    buildup_end = peak_time
    if buildup_end > buildup_start + 1.0:
        beats.append(StoryBeat(
            beat_type=BeatType.BUILDUP,
            start_time=buildup_start,
            end_time=buildup_end,
            description="Rising tension",
            energy_level=curve.get_average_energy(buildup_start, buildup_end),
            emotion="tension",
        ))

    # Peak: the main moment
    peak_end = min(peak_time + pacing.peak_duration, end - pacing.ending_duration)
    beats.append(StoryBeat(
        beat_type=BeatType.PEAK,
        start_time=peak_time,
        end_time=peak_end,
        description="Peak moment",
        energy_level=curve.get_peak_in_range(peak_time, peak_end).energy,
        emotion=curve.get_at(peak_time).emotion,
    ))

    # Reaction: aftermath
    reaction_end = min(peak_end + pacing.reaction_duration, end - pacing.ending_duration)
    if reaction_end > peak_end + 1.0:
        beats.append(StoryBeat(
            beat_type=BeatType.REACTION,
            start_time=peak_end,
            end_time=reaction_end,
            description="Reaction / celebration",
            energy_level=curve.get_average_energy(peak_end, reaction_end),
            emotion="celebration" if curve.get_at(peak_end).energy > 0.5 else "calm",
        ))
    else:
        reaction_end = peak_end

    # Ending: clean exit
    if end > reaction_end + 0.5:
        beats.append(StoryBeat(
            beat_type=BeatType.ENDING,
            start_time=reaction_end,
            end_time=end,
            description="Clean ending",
            energy_level=curve.get_average_energy(reaction_end, end),
            emotion="calm",
        ))

    return NarrativeArc(beats=beats, arc_type="standard")


def _find_clean_ending(
    peak_time: float,
    curve: EmotionCurve,
    pacing: PacingProfile,
    duration: float,
) -> float:
    """Find a natural ending point after the peak."""
    # Look for energy drop-off after peak + reaction
    search_start = peak_time + pacing.peak_duration + pacing.reaction_duration
    search_end = min(peak_time + pacing.max_duration, duration)

    # Find where energy drops below 30% of peak
    peak_energy = curve.get_at(peak_time).energy
    threshold = peak_energy * 0.3

    for t in range(int(search_start), int(search_end)):
        frame = curve.get_at(float(t))
        if frame.energy < threshold:
            return float(t) + 1.0

    # Fallback: use ideal duration
    return min(search_start + pacing.ending_duration, duration)


# ---------------------------------------------------------------------------
# Enhancement planning
# ---------------------------------------------------------------------------

def _plan_zooms(
    peak_time: float,
    curve: EmotionCurve,
    ctx: Any,
    pacing: PacingProfile,
) -> List[ZoomRecommendation]:
    """Plan zoom/crop recommendations."""
    zooms: List[ZoomRecommendation] = []

    # Zoom on peak moment
    zooms.append(ZoomRecommendation(
        timestamp=peak_time,
        duration=3.0,
        target="action",
        intensity=1.3,
        reason="Peak moment emphasis",
    ))

    # Zoom on faces during celebration/reaction
    if pacing.allow_freeze_frame:
        reaction_start = peak_time + pacing.peak_duration
        zooms.append(ZoomRecommendation(
            timestamp=reaction_start,
            duration=2.0,
            target="face",
            intensity=1.4,
            reason="Reaction close-up",
        ))

    return zooms


def _plan_replays(
    peak_time: float,
    pacing: PacingProfile,
    ctx: Any,
) -> List[ReplayRecommendation]:
    """Plan replay insertions."""
    if not pacing.allow_slow_motion or pacing.replay_budget <= 0:
        return []

    # Check if sports has a replay event near the peak
    sports_events = getattr(ctx, "sports_events", [])
    has_replay = any(
        getattr(se, "has_replay", False)
        for se in sports_events
        if abs(getattr(se, "timestamp", 0) - peak_time) < 10
    )

    if has_replay:
        return [ReplayRecommendation(
            source_start=peak_time - 1.0,
            source_end=peak_time + 3.0,
            insert_after=peak_time + pacing.peak_duration + 2.0,
            speed=0.5,
            reason="Replay of key moment",
        )]

    return []


def _plan_freezes(
    peak_time: float,
    pacing: PacingProfile,
    curve: EmotionCurve,
) -> List[FreezeRecommendation]:
    """Plan freeze-frame moments."""
    if not pacing.allow_freeze_frame:
        return []

    peak_energy = curve.get_at(peak_time).energy
    if peak_energy > 0.7:
        return [FreezeRecommendation(
            timestamp=peak_time + 0.5,
            duration=0.8,
            reason="Freeze at peak impact",
        )]
    return []


def _plan_overlays(
    start: float, end: float, ctx: Any,
) -> List[OverlayRecommendation]:
    """Plan text overlays (score, captions)."""
    overlays: List[OverlayRecommendation] = []

    # Score overlay if sports
    scoreboard = getattr(ctx, "scoreboard", None)
    if scoreboard and scoreboard.get("score"):
        overlays.append(OverlayRecommendation(
            timestamp=start + 2.0,
            duration=4.0,
            text=f"{scoreboard.get('home_team', '')} {scoreboard['score']} {scoreboard.get('away_team', '')}",
            position="top",
            style="score",
            reason="Match context",
        ))

    return overlays


def _plan_subtitles(
    start: float, end: float, ctx: Any, narrative: NarrativeArc,
) -> List[SubtitleTiming]:
    """Plan subtitle display timing aligned with narrative beats."""
    subtitles: List[SubtitleTiming] = []
    segments = getattr(ctx, "transcript_segments", [])

    for seg in segments:
        seg_start = getattr(seg, "start", 0.0)
        seg_end = getattr(seg, "end", 0.0)
        if seg_start >= start and seg_end <= end:
            text = getattr(seg, "text", "")
            # Emphasize text during peak
            peak = narrative.peak
            is_peak = peak and peak.start_time <= seg_start <= peak.end_time
            subtitles.append(SubtitleTiming(
                start_time=seg_start,
                end_time=seg_end,
                text=text,
                emphasis=is_peak,
            ))

    return subtitles


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_narrative(narrative: NarrativeArc, curve: EmotionCurve) -> float:
    """Score how well-structured the narrative is."""
    score = 0.0
    has_beats = {b.beat_type for b in narrative.beats}

    # Reward having all beats
    if BeatType.HOOK in has_beats:
        score += 0.2
    if BeatType.BUILDUP in has_beats:
        score += 0.2
    if BeatType.PEAK in has_beats:
        score += 0.3
    if BeatType.REACTION in has_beats:
        score += 0.15
    if BeatType.ENDING in has_beats:
        score += 0.15

    # Reward energy arc (rising then falling)
    peak = narrative.peak
    if peak and narrative.beats:
        hook = narrative.hook
        if hook and peak.energy_level > hook.energy_level:
            score += 0.1  # Energy rises from hook to peak

    return min(1.0, score)


def _score_retention(
    hook: HookCandidate,
    narrative: NarrativeArc,
    curve: EmotionCurve,
) -> float:
    """Predict viewer retention score."""
    score = 0.0

    # Strong hook = high retention
    score += hook.strength * 0.4

    # Consistent energy = viewers don't leave
    if narrative.beats:
        start = narrative.beats[0].start_time
        end = narrative.beats[-1].end_time
        avg_energy = curve.get_average_energy(start, end)
        score += avg_energy * 0.3

    # Clear peak = satisfying experience
    peak = narrative.peak
    if peak:
        score += peak.energy_level * 0.3

    return min(1.0, score)


def _score_emotion(start: float, end: float, curve: EmotionCurve) -> float:
    """Score the emotional impact of the clip."""
    frames = curve.get_range(start, end)
    if not frames:
        return 0.0

    # Variety of emotions
    emotions = set(f.emotion for f in frames if f.emotion != "neutral")
    variety_bonus = min(0.2, len(emotions) * 0.05)

    # Peak emotion intensity
    max_energy = max(f.energy for f in frames) if frames else 0.0

    # Average engagement
    avg_composite = sum(f.composite_score for f in frames) / len(frames)

    return min(1.0, max_energy * 0.4 + avg_composite * 0.4 + variety_bonus)
