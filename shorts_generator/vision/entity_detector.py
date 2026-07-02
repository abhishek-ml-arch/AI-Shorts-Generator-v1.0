"""Entity Detector — extracts named entities from visual and textual cues.

Combines:
    - OCR text (scoreboard, overlays, logos)
    - Transcript mentions
    - Visual model descriptions

Extracts structured entities:
    - Player names
    - Team names / club names
    - Countries
    - Brands / sponsors
    - Celebrities
    - Organizations
    - Competitions / leagues
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from .keyframe_selector import Keyframe
from .object_detector import FrameObjects

logger = logging.getLogger(__name__)


@dataclass
class VisualEntity:
    """A named entity extracted from visual/textual analysis."""
    name: str = ""
    entity_type: str = ""  # person, team, brand, country, organization, competition
    confidence: float = 0.0
    source: str = ""  # vision, ocr, transcript
    first_seen: float = 0.0  # Timestamp of first appearance
    last_seen: float = 0.0  # Timestamp of last appearance
    occurrences: int = 1
    attributes: Dict[str, str] = field(default_factory=dict)


@dataclass
class EntityExtractionResult:
    """Complete entity extraction result for a video."""
    entities: List[VisualEntity] = field(default_factory=list)
    teams: List[str] = field(default_factory=list)
    people: List[str] = field(default_factory=list)
    brands: List[str] = field(default_factory=list)
    locations: List[str] = field(default_factory=list)
    competitions: List[str] = field(default_factory=list)


# Well-known entities for quick matching (expandable)
KNOWN_FOOTBALL_TEAMS = {
    "real madrid", "barcelona", "manchester united", "manchester city",
    "liverpool", "chelsea", "arsenal", "tottenham", "bayern munich",
    "juventus", "psg", "paris saint-germain", "ac milan", "inter milan",
    "borussia dortmund", "atletico madrid", "napoli", "benfica", "porto",
}

KNOWN_COMPETITIONS = {
    "champions league", "premier league", "la liga", "serie a",
    "bundesliga", "ligue 1", "world cup", "euro", "copa america",
    "fa cup", "carabao cup", "europa league", "conference league",
    "super bowl", "nba", "nfl", "mlb", "ufc", "f1", "formula 1",
}

KNOWN_BRANDS = {
    "nike", "adidas", "puma", "new balance", "reebok",
    "coca-cola", "pepsi", "red bull", "monster",
    "apple", "samsung", "google", "amazon", "microsoft",
    "visa", "mastercard", "emirates", "etihad", "qatar airways",
}

KNOWN_COUNTRIES = {
    "portugal", "brazil", "argentina", "france", "germany",
    "spain", "england", "italy", "netherlands", "belgium",
    "usa", "united states", "japan", "south korea", "australia",
    "mexico", "colombia", "uruguay", "croatia", "morocco",
}


class EntityDetector:
    """Extracts named entities from visual and textual cues.

    Combines multiple signals:
        1. Pattern matching against known entities
        2. Text extracted from frames (OCR)
        3. Vision model descriptions
        4. Transcript analysis

    Usage:
        detector = EntityDetector(vision_fn=my_model)
        result = detector.extract(keyframes, frame_objects, transcript_text)
    """

    def __init__(self, vision_fn: Optional[Callable] = None) -> None:
        self._vision_fn = vision_fn

    def extract(
        self,
        keyframes: Optional[List[Keyframe]] = None,
        frame_objects: Optional[List[FrameObjects]] = None,
        transcript_text: str = "",
        scene_descriptions: Optional[List[str]] = None,
    ) -> EntityExtractionResult:
        """Extract entities from all available sources.

        Args:
            keyframes: Analyzed keyframes.
            frame_objects: Object detection results per frame.
            transcript_text: Full transcript text.
            scene_descriptions: Scene descriptions from vision model.

        Returns:
            EntityExtractionResult with all extracted entities.
        """
        all_entities: Dict[str, VisualEntity] = {}

        # Source 1: Transcript-based entity extraction
        if transcript_text:
            self._extract_from_transcript(transcript_text, all_entities)

        # Source 2: Object detection text
        if frame_objects:
            self._extract_from_objects(frame_objects, all_entities)

        # Source 3: Scene descriptions
        if scene_descriptions:
            combined_desc = " ".join(scene_descriptions)
            self._extract_from_text(combined_desc, "vision", all_entities)

        # Source 4: Vision model entity extraction (if available)
        if self._vision_fn is not None and keyframes:
            self._extract_with_vision(keyframes, all_entities)

        # Build result
        entities = list(all_entities.values())
        entities.sort(key=lambda e: e.occurrences, reverse=True)

        return EntityExtractionResult(
            entities=entities,
            teams=[e.name for e in entities if e.entity_type == "team"],
            people=[e.name for e in entities if e.entity_type == "person"],
            brands=[e.name for e in entities if e.entity_type == "brand"],
            locations=[e.name for e in entities if e.entity_type in ("country", "location")],
            competitions=[e.name for e in entities if e.entity_type == "competition"],
        )

    def _extract_from_transcript(
        self, text: str, entities: Dict[str, VisualEntity]
    ) -> None:
        """Extract entities from transcript text using pattern matching."""
        self._extract_from_text(text, "transcript", entities)

    def _extract_from_text(
        self, text: str, source: str, entities: Dict[str, VisualEntity]
    ) -> None:
        """Extract known entities from any text source."""
        text_lower = text.lower()

        # Match known teams
        for team in KNOWN_FOOTBALL_TEAMS:
            if team in text_lower:
                key = f"team:{team}"
                if key in entities:
                    entities[key].occurrences += 1
                else:
                    entities[key] = VisualEntity(
                        name=team.title(),
                        entity_type="team",
                        confidence=0.85,
                        source=source,
                        occurrences=1,
                    )

        # Match known competitions
        for comp in KNOWN_COMPETITIONS:
            if comp in text_lower:
                key = f"competition:{comp}"
                if key in entities:
                    entities[key].occurrences += 1
                else:
                    entities[key] = VisualEntity(
                        name=comp.title(),
                        entity_type="competition",
                        confidence=0.85,
                        source=source,
                        occurrences=1,
                    )

        # Match known brands
        for brand in KNOWN_BRANDS:
            if brand in text_lower:
                key = f"brand:{brand}"
                if key in entities:
                    entities[key].occurrences += 1
                else:
                    entities[key] = VisualEntity(
                        name=brand.title(),
                        entity_type="brand",
                        confidence=0.8,
                        source=source,
                        occurrences=1,
                    )

        # Match known countries
        for country in KNOWN_COUNTRIES:
            if country in text_lower:
                key = f"country:{country}"
                if key in entities:
                    entities[key].occurrences += 1
                else:
                    entities[key] = VisualEntity(
                        name=country.title(),
                        entity_type="country",
                        confidence=0.8,
                        source=source,
                        occurrences=1,
                    )

        # Extract capitalized names (potential people/organizations)
        # Pattern: Two or more capitalized words in sequence
        name_pattern = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
        for match in name_pattern.finditer(text):
            name = match.group(1)
            # Filter common non-entity phrases
            if name.lower() in {"the game", "let me", "what do", "how to"}:
                continue
            if len(name) < 5:
                continue
            key = f"person:{name.lower()}"
            if key in entities:
                entities[key].occurrences += 1
            else:
                entities[key] = VisualEntity(
                    name=name,
                    entity_type="person",
                    confidence=0.4,
                    source=source,
                    occurrences=1,
                )

    def _extract_from_objects(
        self, frame_objects: List[FrameObjects], entities: Dict[str, VisualEntity]
    ) -> None:
        """Extract entities from object detection results."""
        for fo in frame_objects:
            # Text visible in frames
            for text in fo.text_visible:
                self._extract_from_text(text, "ocr", entities)

            # Look for specific labeled objects
            for obj in fo.objects:
                if obj.category == "text_overlay" and obj.label:
                    self._extract_from_text(obj.label, "ocr", entities)

    def _extract_with_vision(
        self, keyframes: List[Keyframe], entities: Dict[str, VisualEntity]
    ) -> None:
        """Use vision model to extract entities from key frames."""
        import json

        # Sample a few representative keyframes for entity extraction
        sample = keyframes[:5] if len(keyframes) > 5 else keyframes

        prompt = (
            "List all named entities visible in this frame "
            "(team names, player names, brands, logos, competition names). "
            "Respond ONLY with JSON:\n"
            '{"entities": [{"name": "...", "type": "person/team/brand/competition/country"}]}'
        )

        for kf in sample:
            try:
                raw = self._vision_fn(kf.image, prompt)
                text = raw.strip()
                start = text.find("{")
                end = text.rfind("}")
                if start != -1 and end != -1:
                    data = json.loads(text[start:end + 1])
                    for ent in data.get("entities", []):
                        name = ent.get("name", "").strip()
                        etype = ent.get("type", "").strip()
                        if not name:
                            continue
                        key = f"{etype}:{name.lower()}"
                        if key in entities:
                            entities[key].occurrences += 1
                            entities[key].last_seen = kf.timestamp
                        else:
                            entities[key] = VisualEntity(
                                name=name,
                                entity_type=etype,
                                confidence=0.7,
                                source="vision",
                                first_seen=kf.timestamp,
                                last_seen=kf.timestamp,
                                occurrences=1,
                            )
            except Exception as e:
                logger.debug("Vision entity extraction failed for frame: %s", e)
                continue
