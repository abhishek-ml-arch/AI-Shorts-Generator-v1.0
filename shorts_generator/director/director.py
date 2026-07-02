"""AI Director — the creative orchestrator.

Turns video understanding into narrative storytelling.
Reads from a fully populated VideoContext and produces
StoryPlans that tell the clipper HOW to edit.

Public API:
    decisions = direct(video_context, num_clips=3)

The Director:
    1. Builds the Emotion Curve (per-second emotional map)
    2. Detects all possible hooks (compelling openings)
    3. Identifies peak moments (narrative climaxes)
    4. Plans clips with full narrative structure
    5. Selects shots and transitions
    6. Scores each plan for quality
    7. Returns ranked DirectorDecisions
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .clip_planner import ClipPlan, plan_clip
from .emotion_curve import EmotionCurve
from .hook_detector import HookCandidate, detect_hooks
from .pacing import PacingProfile, get_pacing_profile
from .shot_selector import ShotRecommendation, select_shots
from .story_builder import StoryPlan
from .transition_planner import Transition, TransitionPlanner

logger = logging.getLogger(__name__)


@dataclass
class DirectorDecision:
    """A complete directorial decision for one Short.

    Contains the StoryPlan plus all supplementary decisions
    the clipper needs to execute the creative vision.
    """
    # --- The plan ---
    story_plan: StoryPlan = field(default_factory=StoryPlan)

    # --- Shot list ---
    shots: List[ShotRecommendation] = field(default_factory=list)

    # --- Transitions ---
    transitions: List[Transition] = field(default_factory=list)

    # --- Scores ---
    narrative_score: float = 0.0
    viewer_retention_score: float = 0.0
    emotion_score: float = 0.0
    overall_score: float = 0.0

    # --- Metadata ---
    rank: int = 0
    content_type: str = ""
    hook_type: str = ""
    peak_description: str = ""

    @property
    def start_time(self) -> float:
        return self.story_plan.start_time

    @property
    def end_time(self) -> float:
        return self.story_plan.end_time

    @property
    def duration(self) -> float:
        return self.story_plan.duration

    def __repr__(self) -> str:
        return (
            f"DirectorDecision(#{self.rank} "
            f"{self.start_time:.0f}-{self.end_time:.0f}s, "
            f"score={self.overall_score:.2f}, "
            f"hook={self.hook_type}, "
            f"'{self.story_plan.title[:25]}')"
        )


def direct(
    video_context: Any,
    num_clips: int = 3,
    content_type: Optional[str] = None,
) -> List[DirectorDecision]:
    """Direct the creation of Short clips from a video.

    This is the single public API for the Director. It reads from
    VideoContext and produces ranked DirectorDecisions.

    Args:
        video_context: A fully populated VideoContext.
        num_clips: Number of clips to plan.
        content_type: Override content type (auto-detected if None).

    Returns:
        List of DirectorDecision sorted by overall score.
    """
    print("\n[director] 🎬 ─────────────────────────────────────────", flush=True)
    print("[director] AI Director", flush=True)
    print("[director] 🎬 ─────────────────────────────────────────", flush=True)

    # --- Resolve content type ---
    ct = content_type or getattr(video_context, "content_type", "other")
    sport = getattr(video_context, "sport", "")
    if sport:
        ct = sport  # Use specific sport if detected
    print(f"[director] Content type: {ct}", flush=True)

    # --- Step 1: Build emotion curve ---
    print("[director] Building emotion curve...", flush=True)
    curve = EmotionCurve.build(video_context)
    peaks = curve.get_peaks(threshold=0.4, min_gap=15.0)
    print(f"[director] Emotion peaks found: {len(peaks)}", flush=True)

    # --- Step 2: Detect hooks ---
    print("[director] Detecting hooks...", flush=True)
    hooks = detect_hooks(video_context, curve, content_type=ct, max_hooks=30)
    print(f"[director] Hook candidates: {len(hooks)}", flush=True)

    # --- Step 3: Get pacing profile ---
    pacing = get_pacing_profile(ct)

    # --- Step 4: Identify peak moments ---
    peak_moments = _identify_peak_moments(video_context, curve, num_clips * 3)
    print(f"[director] Peak moments: {len(peak_moments)}", flush=True)

    # --- Step 5: Plan clips (pair each peak with best hook) ---
    print("[director] Planning clips...", flush=True)
    clip_plans = _plan_all_clips(
        peak_moments, hooks, curve, pacing, video_context, ct
    )

    # --- Step 6: Select shots and transitions ---
    transition_planner = TransitionPlanner(content_type=ct)

    decisions: List[DirectorDecision] = []
    for plan in clip_plans:
        shots = select_shots(plan.story_plan, content_type=ct)
        transitions = transition_planner.plan(plan.story_plan.narrative)

        # Compute overall score
        overall = (
            plan.story_plan.narrative_score * 0.3
            + plan.story_plan.viewer_retention_score * 0.4
            + plan.story_plan.emotion_score * 0.3
        )

        decisions.append(DirectorDecision(
            story_plan=plan.story_plan,
            shots=shots,
            transitions=transitions,
            narrative_score=plan.story_plan.narrative_score,
            viewer_retention_score=plan.story_plan.viewer_retention_score,
            emotion_score=plan.story_plan.emotion_score,
            overall_score=overall,
            content_type=ct,
            hook_type=plan.hook.hook_type if plan.hook else "",
            peak_description=plan.story_plan.peak_moment,
        ))

    # --- Step 7: Rank and select top clips ---
    decisions.sort(key=lambda d: d.overall_score, reverse=True)

    # Remove overlapping clips
    selected = _remove_overlaps(decisions, num_clips)

    # Assign ranks
    for i, dec in enumerate(selected):
        dec.rank = i + 1

    print(f"[director] 🎬 ─────────────────────────────────────────", flush=True)
    print(f"[director] Planned {len(selected)} clips:", flush=True)
    for dec in selected:
        print(
            f"[director]   #{dec.rank} [{dec.start_time:.0f}-{dec.end_time:.0f}s] "
            f"score={dec.overall_score:.2f} "
            f"hook={dec.hook_type} "
            f"— {dec.story_plan.title[:35]}",
            flush=True,
        )
    print(f"[director] 🎬 ─────────────────────────────────────────\n", flush=True)

    return selected


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _identify_peak_moments(
    ctx: Any,
    curve: EmotionCurve,
    max_peaks: int = 10,
) -> List[float]:
    """Identify the most important moments to build clips around."""
    peaks: List[float] = []

    # Source 1: Emotion curve peaks
    energy_peaks = curve.get_peaks(threshold=0.4, min_gap=15.0)
    for p in energy_peaks[:max_peaks]:
        peaks.append(p.time)

    # Source 2: Sports events (high importance)
    sports_events = getattr(ctx, "sports_events", [])
    for se in sports_events:
        imp = getattr(se, "importance", 0.0)
        ts = getattr(se, "timestamp", 0.0)
        if imp > 0.5:
            peaks.append(ts)

    # Source 3: Timeline top events
    timeline = getattr(ctx, "timeline", None)
    if timeline:
        top = timeline.get_top_events(max_peaks, min_importance=0.4)
        for ev in top:
            peaks.append(ev.timestamp)

    # Deduplicate (within 10 seconds)
    peaks.sort()
    deduped: List[float] = []
    for p in peaks:
        if not deduped or (p - deduped[-1]) > 10.0:
            deduped.append(p)

    # Sort by importance
    scored = [(p, curve.get_at(p).composite_score) for p in deduped]
    scored.sort(key=lambda x: x[1], reverse=True)

    return [p for p, _ in scored[:max_peaks]]


def _plan_all_clips(
    peak_moments: List[float],
    hooks: List[HookCandidate],
    curve: EmotionCurve,
    pacing: PacingProfile,
    ctx: Any,
    content_type: str,
) -> List[ClipPlan]:
    """Plan clips for all peak moments with best-matching hooks."""
    plans: List[ClipPlan] = []

    for peak_time in peak_moments:
        # Find the best hook for this peak (before the peak, closest)
        best_hook = _find_best_hook_for_peak(peak_time, hooks, pacing)
        if best_hook is None:
            # Create a default hook at the peak minus build-up
            best_hook = HookCandidate(
                timestamp=max(0.0, peak_time - pacing.buildup_duration - pacing.hook_duration),
                hook_type="action",
                strength=0.4,
                energy_at_hook=curve.get_at(peak_time - 5).energy,
            )

        plan = plan_clip(
            peak_time=peak_time,
            hook=best_hook,
            emotion_curve=curve,
            pacing=pacing,
            video_context=ctx,
            content_type=content_type,
        )
        plans.append(plan)

    return plans


def _find_best_hook_for_peak(
    peak_time: float,
    hooks: List[HookCandidate],
    pacing: PacingProfile,
) -> Optional[HookCandidate]:
    """Find the best hook that precedes a peak moment."""
    # Hook should be before the peak, within acceptable range
    max_before = pacing.max_duration - pacing.peak_duration
    min_before = pacing.hook_duration + pacing.context_duration

    candidates: List[HookCandidate] = []
    for hook in hooks:
        time_before_peak = peak_time - hook.timestamp
        if min_before <= time_before_peak <= max_before:
            candidates.append(hook)

    if not candidates:
        # Relax constraints
        for hook in hooks:
            time_before_peak = peak_time - hook.timestamp
            if 3.0 <= time_before_peak <= pacing.max_duration:
                candidates.append(hook)

    if not candidates:
        return None

    # Pick strongest hook
    return max(candidates, key=lambda h: h.strength)


def _remove_overlaps(
    decisions: List[DirectorDecision],
    max_clips: int,
) -> List[DirectorDecision]:
    """Remove overlapping clips, keeping the highest scored ones."""
    selected: List[DirectorDecision] = []

    for dec in decisions:
        if len(selected) >= max_clips:
            break

        # Check overlap with already selected
        overlaps = False
        for existing in selected:
            if (
                dec.start_time < existing.end_time
                and dec.end_time > existing.start_time
            ):
                overlaps = True
                break

        if not overlaps:
            selected.append(dec)

    return selected
