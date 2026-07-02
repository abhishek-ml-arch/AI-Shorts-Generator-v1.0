"""Event Timeline — the central temporal representation of a video.

Every important moment becomes an Event on the timeline. Events are the
atoms of understanding: the system reasons about the video in terms of
events, not raw frames or seconds.

Sources of events:
    - Scene detector (scene changes)
    - Audio analyzer (crowd cheers, speech peaks, silence, applause)
    - Motion analyzer (high action, camera pans, explosions)
    - Transcript (questions, laughter cues, emphasis)
    - OCR (scoreboard changes, title cards)
    - Vision (object appearances, people entering/exiting)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterator, List, Optional, Sequence

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    """Canonical event types recognized by the system."""

    # Scene
    SCENE_CHANGE = "scene_change"

    # Audio
    CROWD_CHEER = "crowd_cheer"
    APPLAUSE = "applause"
    SPEECH_PEAK = "speech_peak"
    SILENCE = "silence"
    MUSIC_START = "music_start"
    MUSIC_END = "music_end"
    LAUGH = "laugh"
    EXPLOSION = "explosion"

    # Motion
    HIGH_ACTION = "high_action"
    CAMERA_PAN = "camera_pan"

    # Sports-specific
    GOAL = "goal"
    REPLAY = "replay"

    # Content
    QUESTION = "question"
    PUNCHLINE = "punchline"
    REVEAL = "reveal"

    # Visual
    OBJECT_APPEAR = "object_appear"
    PERSON_ENTER = "person_enter"
    TEXT_OVERLAY = "text_overlay"

    # OCR
    SCOREBOARD_CHANGE = "scoreboard_change"
    TITLE_CARD = "title_card"

    # Generic
    HIGHLIGHT = "highlight"
    OTHER = "other"


@dataclass(order=True)
class Event:
    """A single event on the timeline.

    Events are ordered by timestamp for efficient timeline traversal.
    """

    timestamp: float  # Start time in seconds
    end_timestamp: float = 0.0  # End time (0 = point event)
    event_type: str = "other"  # EventType value or custom string
    confidence: float = 1.0  # Detection confidence [0.0, 1.0]
    importance: float = 0.5  # Relative importance for highlight selection [0.0, 1.0]
    description: str = ""  # Human-readable description
    source: str = ""  # Which module produced this event
    metadata: Dict = field(default_factory=dict, compare=False)

    @property
    def duration(self) -> float:
        """Duration of the event in seconds (0 for point events)."""
        if self.end_timestamp > self.timestamp:
            return self.end_timestamp - self.timestamp
        return 0.0

    @property
    def is_point_event(self) -> bool:
        """Whether this is a point event (no duration)."""
        return self.end_timestamp <= self.timestamp

    def overlaps(self, other: Event, tolerance: float = 0.5) -> bool:
        """Check if this event overlaps with another within tolerance."""
        self_end = self.end_timestamp if self.end_timestamp > self.timestamp else self.timestamp
        other_end = other.end_timestamp if other.end_timestamp > other.timestamp else other.timestamp
        return (
            self.timestamp <= other_end + tolerance
            and self_end + tolerance >= other.timestamp
        )

    def __repr__(self) -> str:
        dur = f"-{self.end_timestamp:.1f}" if self.end_timestamp > self.timestamp else ""
        return (
            f"Event({self.timestamp:.1f}{dur}s, "
            f"{self.event_type}, "
            f"conf={self.confidence:.2f}, "
            f"imp={self.importance:.2f}, "
            f"src={self.source})"
        )


class EventTimeline:
    """Ordered collection of events representing the video's temporal structure.

    Provides efficient queries by time range, type, and importance.
    Handles deduplication of overlapping events from different sources.
    """

    def __init__(self) -> None:
        self._events: List[Event] = []
        self._sorted: bool = True

    def add_event(self, event: Event) -> None:
        """Add an event, skipping near-duplicates."""
        if self._is_duplicate(event):
            return
        self._events.append(event)
        self._sorted = False

    def add_events(self, events: Sequence[Event]) -> None:
        """Add multiple events with deduplication."""
        for event in events:
            self.add_event(event)

    def _is_duplicate(self, event: Event) -> bool:
        """Check if a similar event already exists on the timeline.

        Two events are duplicates if they have the same type, overlap
        temporally, and come from similar sources.
        """
        for existing in self._events:
            if existing.event_type != event.event_type:
                continue
            if existing.overlaps(event, tolerance=1.0):
                # Keep the higher-confidence one
                if event.confidence > existing.confidence:
                    existing.confidence = event.confidence
                    existing.importance = max(existing.importance, event.importance)
                    if event.description and not existing.description:
                        existing.description = event.description
                return True
        return False

    def _ensure_sorted(self) -> None:
        """Sort events by timestamp if needed."""
        if not self._sorted:
            self._events.sort(key=lambda e: e.timestamp)
            self._sorted = True

    # -----------------------------------------------------------------
    # Query API
    # -----------------------------------------------------------------

    def get_events_in_range(
        self,
        start: float,
        end: float,
        event_type: Optional[str] = None,
        min_importance: float = 0.0,
    ) -> List[Event]:
        """Get all events within a time range.

        Args:
            start: Start time in seconds.
            end: End time in seconds.
            event_type: Filter by event type (None = all types).
            min_importance: Minimum importance threshold.

        Returns:
            List of events in the range, sorted by timestamp.
        """
        self._ensure_sorted()
        results: List[Event] = []
        for event in self._events:
            if event.timestamp > end:
                break
            event_end = event.end_timestamp if event.end_timestamp > event.timestamp else event.timestamp
            if event_end < start:
                continue
            if event_type and event.event_type != event_type:
                continue
            if event.importance < min_importance:
                continue
            results.append(event)
        return results

    def get_events_by_type(self, event_type: str) -> List[Event]:
        """Get all events of a specific type."""
        self._ensure_sorted()
        return [e for e in self._events if e.event_type == event_type]

    def get_events_by_source(self, source: str) -> List[Event]:
        """Get all events from a specific analysis source."""
        self._ensure_sorted()
        return [e for e in self._events if e.source == source]

    def get_top_events(
        self,
        n: int = 10,
        min_importance: float = 0.0,
    ) -> List[Event]:
        """Get the N most important events."""
        self._ensure_sorted()
        filtered = [e for e in self._events if e.importance >= min_importance]
        return sorted(filtered, key=lambda e: e.importance, reverse=True)[:n]

    def get_event_density(self, start: float, end: float) -> float:
        """Get event density (events per second) in a range."""
        duration = end - start
        if duration <= 0:
            return 0.0
        events = self.get_events_in_range(start, end)
        return len(events) / duration

    def get_importance_at(self, time: float, window: float = 2.0) -> float:
        """Get the maximum event importance around a given time."""
        events = self.get_events_in_range(time - window, time + window)
        if not events:
            return 0.0
        return max(e.importance for e in events)

    # -----------------------------------------------------------------
    # Iteration
    # -----------------------------------------------------------------

    @property
    def events(self) -> List[Event]:
        """All events sorted by timestamp."""
        self._ensure_sorted()
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        self._ensure_sorted()
        return iter(self._events)

    def __repr__(self) -> str:
        type_counts: Dict[str, int] = {}
        for e in self._events:
            type_counts[e.event_type] = type_counts.get(e.event_type, 0) + 1
        top_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        types_str = ", ".join(f"{t}={c}" for t, c in top_types)
        return f"EventTimeline(total={len(self._events)}, [{types_str}])"
