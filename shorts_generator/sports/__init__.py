"""Sports Intelligence Engine.

Teaches the AI to UNDERSTAND SPORTS — not just detect pixels, but reason
about what is happening in the game. Detects goals, fouls, celebrations,
score changes, and builds a complete match timeline.

Pluggable architecture: each sport is a separate analyzer module.
Football is the first specialization; future sports require only adding
one new file.

Public API:
    from shorts_generator.sports import analyze_sports, SportsContext

    result = analyze_sports(video_context)
"""

from .sports_analyzer import analyze_sports, SportsAnalysisResult
from .sports_context import SportsContext, SportsEvent, MatchTimeline, GameState

__all__ = [
    "analyze_sports",
    "SportsAnalysisResult",
    "SportsContext",
    "SportsEvent",
    "MatchTimeline",
    "GameState",
]
