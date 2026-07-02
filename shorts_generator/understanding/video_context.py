"""VideoContext — the unified representation of everything known about a video.

Every analysis module contributes its findings here. Downstream consumers
(highlight selection, clipper, metadata) read from this single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .event_timeline import Event, EventTimeline


@dataclass
class Resolution:
    """Video resolution."""
    width: int = 0
    height: int = 0

    @property
    def aspect_ratio(self) -> str:
        if self.width == 0 or self.height == 0:
            return "unknown"
        from math import gcd
        d = gcd(self.width, self.height)
        return f"{self.width // d}:{self.height // d}"

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass
class TranscriptSegment:
    """A single transcript segment."""
    start: float
    end: float
    text: str
    language: str = ""
    confidence: float = 1.0


@dataclass
class OCRResult:
    """A detected on-screen text region."""
    timestamp: float
    end_timestamp: float = 0.0
    text: str = ""
    region: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    confidence: float = 0.0
    category: str = ""  # scoreboard, subtitle, overlay, watermark, etc.


@dataclass
class DetectedObject:
    """An object or entity detected in a frame."""
    timestamp: float
    label: str = ""
    confidence: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    track_id: Optional[int] = None


@dataclass
class Entity:
    """A named entity extracted from transcript or OCR."""
    name: str = ""
    entity_type: str = ""  # person, team, brand, location, etc.
    mentions: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0


@dataclass
class ContentClassification:
    """Content type classification with confidence."""
    content_type: str = "other"
    confidence: float = 0.0
    density: str = "medium"  # low / medium / high
    energy: str = "moderate"  # calm / moderate / high
    speakers: str = "single"  # single / duo / multiple


@dataclass
class VideoContext:
    """Complete understanding of a video.

    Every analysis module writes its results into this structure.
    Consumers read from it without needing to know which module
    produced which piece of information.
    """

    # --- Core metadata ---
    video_path: str = ""
    duration: float = 0.0
    fps: float = 0.0
    resolution: Resolution = field(default_factory=Resolution)

    # --- Transcript ---
    transcript_segments: List[TranscriptSegment] = field(default_factory=list)
    language: str = ""

    # --- Analysis results (raw profiles kept for backward compat) ---
    audio_profile: Optional[Any] = None  # AudioEnergyProfile
    motion_profile: Optional[Any] = None  # MotionProfile
    scene_boundaries: Optional[List[Any]] = None  # List[SceneBoundary]

    # --- Vision / OCR ---
    ocr_results: List[OCRResult] = field(default_factory=list)
    detected_objects: List[DetectedObject] = field(default_factory=list)

    # --- Entities ---
    entities: List[Entity] = field(default_factory=list)

    # --- Event Timeline (central representation) ---
    timeline: EventTimeline = field(default_factory=EventTimeline)

    # --- Content classification ---
    classification: ContentClassification = field(
        default_factory=ContentClassification
    )

    # --- Vision intelligence ---
    vision_summary: str = ""
    visual_tags: Dict[str, Any] = field(default_factory=dict)
    scene_descriptions: List[Dict[str, Any]] = field(default_factory=list)
    keyframes: List[Dict[str, Any]] = field(default_factory=list)
    faces: List[Any] = field(default_factory=list)
    visual_confidence: float = 0.0

    # --- OCR / Broadcast intelligence ---
    ocr_texts: List[Dict[str, Any]] = field(default_factory=list)
    scoreboard: Optional[Dict[str, Any]] = None
    subtitles: List[Dict[str, Any]] = field(default_factory=list)
    logos: List[Dict[str, Any]] = field(default_factory=list)
    watermarks: List[Dict[str, Any]] = field(default_factory=list)
    broadcast_type: str = ""
    clock: str = ""
    score: str = ""
    teams: List[str] = field(default_factory=list)
    competition: str = ""

    # --- Sports intelligence ---
    sports_context: Optional[Any] = None  # SportsContext
    sport: str = ""
    match_timeline: Optional[Any] = None  # MatchTimeline
    sports_events: List[Any] = field(default_factory=list)
    game_state: Optional[Any] = None  # GameState
    importance_map: Dict[float, float] = field(default_factory=dict)

    # --- Semantic understanding ---
    topics: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    summary: str = ""

    # -----------------------------------------------------------------
    # Convenience properties
    # -----------------------------------------------------------------

    @property
    def content_type(self) -> str:
        """Shortcut to classification.content_type."""
        return self.classification.content_type

    @property
    def transcript_text(self) -> str:
        """Full transcript as plain text."""
        return " ".join(seg.text for seg in self.transcript_segments)

    @property
    def scene_count(self) -> int:
        """Number of detected scene boundaries."""
        if self.scene_boundaries is None:
            return 0
        return len(self.scene_boundaries)

    # -----------------------------------------------------------------
    # Conversion helpers (backward compat with existing pipeline)
    # -----------------------------------------------------------------

    def to_transcript_dict(self) -> Dict[str, Any]:
        """Convert transcript segments to the dict format used by the pipeline.

        Returns:
            {"segments": [...], "duration": float, "language": str}
        """
        segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            }
            for seg in self.transcript_segments
        ]
        return {
            "segments": segments,
            "duration": self.duration,
            "language": self.language,
        }

    def to_content_info(self) -> Dict[str, str]:
        """Convert classification to the dict format used by highlights module."""
        return {
            "content_type": self.classification.content_type,
            "density": self.classification.density,
            "energy": self.classification.energy,
            "speakers": self.classification.speakers,
        }

    # -----------------------------------------------------------------
    # Merge helpers
    # -----------------------------------------------------------------

    def add_transcript(self, transcript_dict: Dict[str, Any]) -> None:
        """Import a transcript from the legacy dict format."""
        self.language = transcript_dict.get("language", "")
        self.duration = transcript_dict.get("duration", self.duration)
        for seg in transcript_dict.get("segments", []):
            self.transcript_segments.append(TranscriptSegment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=str(seg.get("text", "")),
            ))

    def add_event(self, event: Event) -> None:
        """Add an event to the timeline (deduplication handled internally)."""
        self.timeline.add_event(event)

    def __repr__(self) -> str:
        return (
            f"VideoContext(path={self.video_path!r}, "
            f"duration={self.duration:.1f}s, "
            f"type={self.content_type}, "
            f"events={len(self.timeline)}, "
            f"segments={len(self.transcript_segments)})"
        )
