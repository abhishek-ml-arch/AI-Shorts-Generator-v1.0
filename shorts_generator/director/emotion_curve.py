"""Emotion Curve — per-second emotional mapping of the video.

Every second of video receives four dimensions:
    - energy: overall intensity [0.0, 1.0]
    - emotion: dominant feeling (excitement, tension, humor, shock, calm)
    - importance: narrative weight [0.0, 1.0]
    - curiosity: how much the viewer wants to know what happens next [0.0, 1.0]

Built from all available signals: audio, motion, transcript, events, sports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EmotionFrame:
    """Emotional state at a single second."""
    time: float = 0.0
    energy: float = 0.0
    emotion: str = "neutral"  # excitement, tension, humor, shock, calm, celebration, suspense
    importance: float = 0.0
    curiosity: float = 0.0

    @property
    def composite_score(self) -> float:
        """Weighted composite for ranking."""
        return self.energy * 0.3 + self.importance * 0.4 + self.curiosity * 0.3


class EmotionCurve:
    """Per-second emotional mapping of the entire video.

    Built once from VideoContext, then queried by the Director
    to find peaks, valleys, build-ups, and narrative arcs.
    """

    def __init__(self) -> None:
        self._frames: List[EmotionFrame] = []

    @property
    def frames(self) -> List[EmotionFrame]:
        return self._frames

    def get_at(self, time: float) -> EmotionFrame:
        """Get emotion frame at a specific time (nearest)."""
        if not self._frames:
            return EmotionFrame(time=time)
        idx = int(time)
        if 0 <= idx < len(self._frames):
            return self._frames[idx]
        return self._frames[-1] if self._frames else EmotionFrame(time=time)

    def get_range(self, start: float, end: float) -> List[EmotionFrame]:
        """Get emotion frames in a time range."""
        s = max(0, int(start))
        e = min(len(self._frames), int(end) + 1)
        return self._frames[s:e]

    def get_peak_in_range(self, start: float, end: float) -> EmotionFrame:
        """Get the highest-energy frame in a range."""
        frames = self.get_range(start, end)
        if not frames:
            return EmotionFrame(time=start)
        return max(frames, key=lambda f: f.energy)

    def get_peaks(self, threshold: float = 0.6, min_gap: float = 10.0) -> List[EmotionFrame]:
        """Find all energy peaks above threshold with minimum gap."""
        peaks: List[EmotionFrame] = []
        for f in self._frames:
            if f.energy >= threshold:
                if not peaks or (f.time - peaks[-1].time) >= min_gap:
                    peaks.append(f)
                elif f.energy > peaks[-1].energy:
                    peaks[-1] = f
        return sorted(peaks, key=lambda f: f.energy, reverse=True)

    def get_buildup_before(self, peak_time: float, window: float = 10.0) -> float:
        """Measure energy buildup (slope) before a peak."""
        start = max(0.0, peak_time - window)
        frames = self.get_range(start, peak_time)
        if len(frames) < 3:
            return 0.0
        first_energy = frames[0].energy
        last_energy = frames[-1].energy
        return last_energy - first_energy

    def get_average_energy(self, start: float, end: float) -> float:
        """Average energy in a range."""
        frames = self.get_range(start, end)
        if not frames:
            return 0.0
        return sum(f.energy for f in frames) / len(frames)

    @staticmethod
    def build(video_context: Any) -> EmotionCurve:
        """Build emotion curve from a populated VideoContext.

        Combines audio energy, motion intensity, event importance,
        and transcript emotion cues into a per-second map.
        """
        curve = EmotionCurve()
        duration = int(getattr(video_context, "duration", 0)) + 1
        if duration <= 1:
            return curve

        # Initialize frames
        frames = [EmotionFrame(time=float(t)) for t in range(duration)]

        # --- Layer 1: Audio energy ---
        audio = getattr(video_context, "audio_profile", None)
        if audio and hasattr(audio, "get_energy_at"):
            for f in frames:
                f.energy = min(1.0, audio.get_energy_at(f.time) * 3.0)

        # --- Layer 2: Motion intensity ---
        motion = getattr(video_context, "motion_profile", None)
        if motion and hasattr(motion, "get_motion_at"):
            for f in frames:
                m = motion.get_motion_at(f.time)
                f.energy = min(1.0, f.energy * 0.6 + m * 0.4)

        # --- Layer 3: Event importance ---
        timeline = getattr(video_context, "timeline", None)
        if timeline:
            for f in frames:
                imp = timeline.get_importance_at(f.time, window=2.0)
                f.importance = imp
                # Events boost energy
                f.energy = min(1.0, f.energy + imp * 0.3)

        # --- Layer 4: Sports importance map ---
        importance_map = getattr(video_context, "importance_map", {})
        if importance_map:
            for ts, imp in importance_map.items():
                idx = int(ts)
                if 0 <= idx < len(frames):
                    frames[idx].importance = max(frames[idx].importance, imp)
                    frames[idx].energy = min(1.0, frames[idx].energy + imp * 0.2)

        # --- Layer 5: Emotion classification ---
        _classify_emotions(frames, video_context)

        # --- Layer 6: Curiosity ---
        _compute_curiosity(frames, video_context)

        curve._frames = frames
        return curve


def _classify_emotions(frames: List[EmotionFrame], ctx: Any) -> None:
    """Classify the dominant emotion for each frame."""
    # Use transcript for humor/question cues
    segments = getattr(ctx, "transcript_segments", [])
    for seg in segments:
        start = int(getattr(seg, "start", 0))
        end = int(getattr(seg, "end", start + 1))
        text = getattr(seg, "text", "").lower()

        emotion = "neutral"
        if "?" in text:
            emotion = "curiosity"
        elif any(w in text for w in ["goal", "scores", "incredible", "amazing", "wow"]):
            emotion = "excitement"
        elif any(w in text for w in ["funny", "haha", "laugh", "joke"]):
            emotion = "humor"
        elif any(w in text for w in ["oh no", "disaster", "shock", "unbelievable"]):
            emotion = "shock"
        elif any(w in text for w in ["celebrate", "celebration", "jubilant"]):
            emotion = "celebration"
        elif any(w in text for w in ["tension", "nervous", "crucial", "final"]):
            emotion = "tension"

        if emotion != "neutral":
            for i in range(start, min(end + 1, len(frames))):
                frames[i].emotion = emotion

    # High energy without specific emotion → excitement
    for f in frames:
        if f.emotion == "neutral" and f.energy > 0.6:
            f.emotion = "excitement"
        elif f.emotion == "neutral" and f.energy < 0.2:
            f.emotion = "calm"


def _compute_curiosity(frames: List[EmotionFrame], ctx: Any) -> None:
    """Compute curiosity (anticipation) for each frame.

    Curiosity rises during build-ups and drops after peaks.
    Questions in transcript boost curiosity.
    """
    if not frames:
        return

    # Rising energy → rising curiosity
    for i in range(1, len(frames)):
        energy_slope = frames[i].energy - frames[i - 1].energy
        if energy_slope > 0:
            frames[i].curiosity = min(1.0, frames[i - 1].curiosity + energy_slope * 0.5)
        else:
            # Decay after peak
            frames[i].curiosity = max(0.0, frames[i - 1].curiosity * 0.85)

    # Questions boost curiosity
    segments = getattr(ctx, "transcript_segments", [])
    for seg in segments:
        if "?" in getattr(seg, "text", ""):
            start = int(getattr(seg, "start", 0))
            for i in range(start, min(start + 5, len(frames))):
                frames[i].curiosity = min(1.0, frames[i].curiosity + 0.3)
