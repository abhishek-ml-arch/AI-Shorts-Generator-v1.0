"""Sports Context — structured representation of everything known about a match.

This is the sports-specific analog of VideoContext. It stores all game
intelligence: sport type, teams, score, events, players, timeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class SportsEvent:
    """A single sports event with full context.

    This is richer than a generic Event — it carries game-specific
    meaning (player, team, minute, score impact).
    """
    timestamp: float = 0.0
    end_timestamp: float = 0.0
    event_type: str = ""  # goal, shot, save, penalty, foul, etc.
    confidence: float = 0.0
    importance: float = 0.0  # Excitement score [0.0, 1.0]
    team: str = ""
    player: str = ""
    minute: str = ""  # Match minute (e.g., "78'", "90+4'")
    description: str = ""
    source: str = ""  # Which signal detected this
    score_before: str = ""  # Score before this event
    score_after: str = ""  # Score after this event
    has_replay: bool = False
    has_celebration: bool = False
    crowd_intensity: float = 0.0  # [0.0, 1.0]
    commentary_excitement: float = 0.0  # [0.0, 1.0]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        parts = [f"{self.minute}" if self.minute else f"{self.timestamp:.0f}s"]
        parts.append(self.event_type.upper())
        if self.player:
            parts.append(self.player)
        if self.team:
            parts.append(f"({self.team})")
        if self.score_after:
            parts.append(f"→ {self.score_after}")
        return f"SportsEvent({' '.join(parts)}, imp={self.importance:.2f})"


@dataclass
class GameState:
    """The state of the game at a specific point in time."""
    timestamp: float = 0.0
    minute: str = ""
    home_score: int = 0
    away_score: int = 0
    period: str = ""  # 1H, 2H, ET, PK, Q1-Q4, Set1-5, etc.
    is_playing: bool = True
    possession_team: str = ""


@dataclass
class CommentaryContext:
    """Structured context for AI commentary generation.

    NOT natural language — structured data that future systems
    can use to generate commentary.
    """
    event_type: str = ""
    scorer: str = ""
    minute: str = ""
    score_before: str = ""
    score_after: str = ""
    celebration_detected: bool = False
    replay_detected: bool = False
    crowd_loud: bool = False
    camera_zoom: bool = False
    teams: List[str] = field(default_factory=list)


class MatchTimeline:
    """Ordered collection of sports events for a match.

    Provides queries by player, team, event type, and minute.
    """

    def __init__(self) -> None:
        self._events: List[SportsEvent] = []
        self._sorted: bool = True

    def add_event(self, event: SportsEvent) -> None:
        """Add a sports event to the timeline."""
        self._events.append(event)
        self._sorted = False

    def _ensure_sorted(self) -> None:
        if not self._sorted:
            self._events.sort(key=lambda e: e.timestamp)
            self._sorted = True

    # --- Query API ---

    @property
    def events(self) -> List[SportsEvent]:
        """All events sorted by timestamp."""
        self._ensure_sorted()
        return list(self._events)

    def get_by_type(self, event_type: str) -> List[SportsEvent]:
        """Get events of a specific type (e.g., 'goal', 'penalty')."""
        self._ensure_sorted()
        return [e for e in self._events if e.event_type == event_type]

    def get_by_team(self, team: str) -> List[SportsEvent]:
        """Get events for a specific team."""
        self._ensure_sorted()
        team_lower = team.lower()
        return [e for e in self._events if e.team.lower() == team_lower]

    def get_by_player(self, player: str) -> List[SportsEvent]:
        """Get events involving a specific player."""
        self._ensure_sorted()
        player_lower = player.lower()
        return [e for e in self._events if player_lower in e.player.lower()]

    def get_by_minute(self, minute_start: int, minute_end: int) -> List[SportsEvent]:
        """Get events within a minute range."""
        self._ensure_sorted()
        results: List[SportsEvent] = []
        for e in self._events:
            if not e.minute:
                continue
            try:
                # Parse minute from "78'" or "90+4'"
                m = int(e.minute.replace("'", "").split("+")[0])
                if minute_start <= m <= minute_end:
                    results.append(e)
            except (ValueError, IndexError):
                continue
        return results

    def get_in_range(self, start: float, end: float) -> List[SportsEvent]:
        """Get events within a timestamp range."""
        self._ensure_sorted()
        return [e for e in self._events if start <= e.timestamp <= end]

    def get_top_moments(self, n: int = 5) -> List[SportsEvent]:
        """Get the N most important/exciting moments."""
        self._ensure_sorted()
        return sorted(self._events, key=lambda e: e.importance, reverse=True)[:n]

    def get_goals(self) -> List[SportsEvent]:
        """Shortcut: get all goals."""
        return self.get_by_type("goal")

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[SportsEvent]:
        self._ensure_sorted()
        return iter(self._events)

    def __repr__(self) -> str:
        type_counts: Dict[str, int] = {}
        for e in self._events:
            type_counts[e.event_type] = type_counts.get(e.event_type, 0) + 1
        top = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        types_str = ", ".join(f"{t}={c}" for t, c in top)
        return f"MatchTimeline(total={len(self._events)}, [{types_str}])"


@dataclass
class SportsContext:
    """Complete sports understanding of a video.

    Populated by the sport-specific analyzer (football.py, basketball.py, etc.)
    and stored in VideoContext.sports_context.
    """

    # --- Sport identification ---
    sport: str = ""  # football, basketball, cricket, tennis, baseball, volleyball
    sport_confidence: float = 0.0

    # --- Match metadata ---
    league: str = ""
    competition: str = ""
    season: str = ""
    match_stage: str = ""  # group, round_of_16, quarter_final, semi_final, final
    stadium: str = ""
    broadcast_network: str = ""

    # --- Match state ---
    half: str = ""  # 1H, 2H
    period: str = ""  # Generic: Q1-Q4, Set1-5, Innings, etc.
    home_team: str = ""
    away_team: str = ""
    home_score: int = 0
    away_score: int = 0
    clock: str = ""

    # --- Players ---
    players: List[str] = field(default_factory=list)

    # --- Match timeline ---
    match_timeline: MatchTimeline = field(default_factory=MatchTimeline)

    # --- Game states (score progression) ---
    game_states: List[GameState] = field(default_factory=list)

    # --- Importance map (timestamp → importance score) ---
    importance_map: Dict[float, float] = field(default_factory=dict)

    # --- Commentary contexts ---
    commentary_contexts: List[CommentaryContext] = field(default_factory=list)

    # --- Overall match importance ---
    match_importance: float = 0.0  # How exciting is this match overall

    @property
    def score(self) -> str:
        """Current score as string."""
        if self.home_score >= 0 and self.away_score >= 0:
            return f"{self.home_score}-{self.away_score}"
        return ""

    @property
    def teams(self) -> List[str]:
        """Both teams."""
        result = []
        if self.home_team:
            result.append(self.home_team)
        if self.away_team:
            result.append(self.away_team)
        return result

    @property
    def event_count(self) -> int:
        return len(self.match_timeline)

    @property
    def goals(self) -> List[SportsEvent]:
        return self.match_timeline.get_goals()

    def __repr__(self) -> str:
        return (
            f"SportsContext(sport={self.sport!r}, "
            f"{self.home_team} {self.home_score}-{self.away_score} {self.away_team}, "
            f"events={self.event_count})"
        )
