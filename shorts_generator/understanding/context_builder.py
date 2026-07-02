"""Context Builder — merges all analysis outputs into a coherent VideoContext.

This is the integration layer. It takes raw outputs from:
    - Scene detector
    - Motion detector
    - Audio detector
    - Transcript
    - OCR (future)

and fuses them into a unified event timeline without duplicates, maintaining
confidence scores and proper attribution.

The builder operates in a streaming fashion: each analyzer is called once,
and its results are immediately merged into the context. No data is decoded
or processed twice.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .event_timeline import Event, EventType
from .video_context import ContentClassification, VideoContext

logger = logging.getLogger(__name__)


class ContextBuilder:
    """Builds a VideoContext by merging analysis results.

    Usage:
        builder = ContextBuilder(video_path, duration, fps, resolution)
        builder.add_transcript(transcript_dict)
        builder.add_scenes(scene_boundaries)
        builder.add_audio(audio_profile)
        builder.add_motion(motion_profile)
        builder.add_classification(content_info)
        context = builder.build()
    """

    def __init__(
        self,
        video_path: str,
        duration: float = 0.0,
        fps: float = 0.0,
        width: int = 0,
        height: int = 0,
    ) -> None:
        from .video_context import Resolution

        self._context = VideoContext(
            video_path=video_path,
            duration=duration,
            fps=fps,
            resolution=Resolution(width=width, height=height),
        )

    # -----------------------------------------------------------------
    # Transcript
    # -----------------------------------------------------------------

    def add_transcript(self, transcript: Dict[str, Any]) -> None:
        """Import transcript and extract speech-derived events.

        Creates events for:
            - Speech peaks (rapid speech, emphasis markers)
            - Questions (potential hooks)
            - Silence gaps (natural boundaries)
        """
        logger.debug("ContextBuilder: adding transcript")
        self._context.add_transcript(transcript)
        self._context.language = transcript.get("language", "")

        segments = transcript.get("segments", [])
        if not segments:
            return

        # Detect questions (useful as clip openers)
        for seg in segments:
            text = seg.get("text", "").strip()
            if "?" in text and len(text) > 10:
                self._context.add_event(Event(
                    timestamp=float(seg["start"]),
                    end_timestamp=float(seg["end"]),
                    event_type=EventType.QUESTION,
                    confidence=0.7,
                    importance=0.4,
                    description=text[:80],
                    source="transcript",
                ))

        # Detect silence gaps (> 2s between segments)
        for i in range(1, len(segments)):
            gap = float(segments[i]["start"]) - float(segments[i - 1]["end"])
            if gap > 2.0:
                self._context.add_event(Event(
                    timestamp=float(segments[i - 1]["end"]),
                    end_timestamp=float(segments[i]["start"]),
                    event_type=EventType.SILENCE,
                    confidence=0.9,
                    importance=0.2,
                    description=f"Silence gap ({gap:.1f}s)",
                    source="transcript",
                ))

        # Detect speech intensity peaks (many words per second)
        window_size = 5  # segments
        for i in range(0, len(segments) - window_size, window_size):
            window = segments[i:i + window_size]
            start = float(window[0]["start"])
            end = float(window[-1]["end"])
            duration = end - start
            if duration <= 0:
                continue
            total_words = sum(len(s.get("text", "").split()) for s in window)
            wps = total_words / duration
            if wps > 4.0:  # Fast speech = excitement
                self._context.add_event(Event(
                    timestamp=start,
                    end_timestamp=end,
                    event_type=EventType.SPEECH_PEAK,
                    confidence=min(1.0, wps / 6.0),
                    importance=min(0.7, wps / 8.0),
                    description=f"Rapid speech ({wps:.1f} wps)",
                    source="transcript",
                ))

    # -----------------------------------------------------------------
    # Scene detection
    # -----------------------------------------------------------------

    def add_scenes(self, scene_boundaries: Optional[List[Any]]) -> None:
        """Import scene boundaries and create scene_change events."""
        if not scene_boundaries:
            return

        logger.debug("ContextBuilder: adding %d scene boundaries", len(scene_boundaries))
        self._context.scene_boundaries = scene_boundaries

        for boundary in scene_boundaries:
            ts = float(boundary.timestamp) if hasattr(boundary, "timestamp") else float(boundary)
            score = float(boundary.score) if hasattr(boundary, "score") else 0.8

            self._context.add_event(Event(
                timestamp=ts,
                event_type=EventType.SCENE_CHANGE,
                confidence=score,
                importance=0.3,
                description="Scene cut",
                source="scene_detector",
            ))

    # -----------------------------------------------------------------
    # Audio analysis
    # -----------------------------------------------------------------

    def add_audio(self, audio_profile: Optional[Any]) -> None:
        """Import audio analysis and extract audio-derived events.

        Creates events for:
            - Crowd cheers (high energy + crowd spectral signature)
            - Applause (sustained crowd noise)
            - Speech peaks (loud speech moments)
            - Silence (extended quiet periods)
        """
        if audio_profile is None:
            return

        logger.debug("ContextBuilder: adding audio profile")
        self._context.audio_profile = audio_profile

        if not hasattr(audio_profile, "frames") or not audio_profile.frames:
            return

        frames = audio_profile.frames
        mean_rms = audio_profile.mean_rms if hasattr(audio_profile, "mean_rms") else 0.1

        # Detect crowd/cheer events (sustained high energy + crowd signature)
        crowd_start: Optional[float] = None
        crowd_frames: int = 0

        for frame in frames:
            is_loud = frame.rms > mean_rms * 2.5
            is_crowd = getattr(frame, "is_crowd", False)

            if is_loud and is_crowd:
                if crowd_start is None:
                    crowd_start = frame.time
                crowd_frames += 1
            else:
                if crowd_start is not None and crowd_frames >= 4:
                    # Sustained crowd noise (>= 2 seconds)
                    self._context.add_event(Event(
                        timestamp=crowd_start,
                        end_timestamp=frame.time,
                        event_type=EventType.CROWD_CHEER,
                        confidence=min(1.0, crowd_frames / 10.0),
                        importance=min(0.9, crowd_frames / 12.0),
                        description="Crowd cheer / applause",
                        source="audio",
                    ))
                crowd_start = None
                crowd_frames = 0

        # Flush trailing crowd event
        if crowd_start is not None and crowd_frames >= 4:
            self._context.add_event(Event(
                timestamp=crowd_start,
                end_timestamp=frames[-1].time,
                event_type=EventType.CROWD_CHEER,
                confidence=min(1.0, crowd_frames / 10.0),
                importance=min(0.9, crowd_frames / 12.0),
                description="Crowd cheer / applause",
                source="audio",
            ))

        # Detect audio energy spikes (sudden loudness increase)
        for i in range(1, len(frames)):
            slope = getattr(frames[i], "slope", 0.0)
            if slope > 0.3 and frames[i].rms > mean_rms * 2.0:
                self._context.add_event(Event(
                    timestamp=frames[i].time,
                    event_type=EventType.SPEECH_PEAK,
                    confidence=min(1.0, slope),
                    importance=min(0.7, slope * 1.5),
                    description=f"Audio spike (slope={slope:.2f})",
                    source="audio",
                ))

        # Detect extended silence
        silence_start: Optional[float] = None
        silence_frames: int = 0
        silence_threshold = mean_rms * 0.1

        for frame in frames:
            if frame.rms < silence_threshold:
                if silence_start is None:
                    silence_start = frame.time
                silence_frames += 1
            else:
                if silence_start is not None and silence_frames >= 6:
                    # >= 3 seconds of silence
                    self._context.add_event(Event(
                        timestamp=silence_start,
                        end_timestamp=frame.time,
                        event_type=EventType.SILENCE,
                        confidence=0.9,
                        importance=0.2,
                        description=f"Extended silence ({silence_frames * 0.5:.1f}s)",
                        source="audio",
                    ))
                silence_start = None
                silence_frames = 0

    # -----------------------------------------------------------------
    # Motion analysis
    # -----------------------------------------------------------------

    def add_motion(self, motion_profile: Optional[Any]) -> None:
        """Import motion analysis and extract motion-derived events.

        Creates events for:
            - High action sequences
            - Camera pans
        """
        if motion_profile is None:
            return

        logger.debug("ContextBuilder: adding motion profile")
        self._context.motion_profile = motion_profile

        if not hasattr(motion_profile, "frames") or not motion_profile.frames:
            return

        frames = motion_profile.frames
        mean_motion = motion_profile.mean_motion if hasattr(motion_profile, "mean_motion") else 0.1

        # Detect high-action sequences
        action_start: Optional[float] = None
        action_frames: int = 0
        high_threshold = max(mean_motion * 2.0, 0.4)

        for frame in frames:
            if frame.intensity > high_threshold:
                if action_start is None:
                    action_start = frame.time
                action_frames += 1
            else:
                if action_start is not None and action_frames >= 3:
                    self._context.add_event(Event(
                        timestamp=action_start,
                        end_timestamp=frame.time,
                        event_type=EventType.HIGH_ACTION,
                        confidence=min(1.0, action_frames / 8.0),
                        importance=min(0.8, action_frames / 10.0),
                        description="High-action sequence",
                        source="motion",
                    ))
                action_start = None
                action_frames = 0

        # Flush trailing action event
        if action_start is not None and action_frames >= 3:
            self._context.add_event(Event(
                timestamp=action_start,
                end_timestamp=frames[-1].time,
                event_type=EventType.HIGH_ACTION,
                confidence=min(1.0, action_frames / 8.0),
                importance=min(0.8, action_frames / 10.0),
                description="High-action sequence",
                source="motion",
            ))

        # Detect camera pans
        pan_start: Optional[float] = None
        pan_frames: int = 0

        for frame in frames:
            if getattr(frame, "is_camera_pan", False):
                if pan_start is None:
                    pan_start = frame.time
                pan_frames += 1
            else:
                if pan_start is not None and pan_frames >= 3:
                    self._context.add_event(Event(
                        timestamp=pan_start,
                        end_timestamp=frame.time,
                        event_type=EventType.CAMERA_PAN,
                        confidence=0.7,
                        importance=0.3,
                        description="Camera pan",
                        source="motion",
                    ))
                pan_start = None
                pan_frames = 0

    # -----------------------------------------------------------------
    # Content classification
    # -----------------------------------------------------------------

    def add_classification(self, content_info: Dict[str, str]) -> None:
        """Set the content classification from classifier output."""
        self._context.classification = ContentClassification(
            content_type=content_info.get("content_type", "other"),
            confidence=float(content_info.get("confidence", 0.0)),
            density=content_info.get("density", "medium"),
            energy=content_info.get("energy", "moderate"),
            speakers=content_info.get("speakers", "single"),
        )

    # -----------------------------------------------------------------
    # OCR (placeholder for future integration)
    # -----------------------------------------------------------------

    def add_ocr(self, ocr_results: Optional[List[Any]]) -> None:
        """Import OCR results and create text-overlay events."""
        if not ocr_results:
            return

        from .video_context import OCRResult

        logger.debug("ContextBuilder: adding %d OCR results", len(ocr_results))

        for result in ocr_results:
            if isinstance(result, OCRResult):
                self._context.ocr_results.append(result)
                self._context.add_event(Event(
                    timestamp=result.timestamp,
                    end_timestamp=result.end_timestamp,
                    event_type=EventType.TEXT_OVERLAY,
                    confidence=result.confidence,
                    importance=0.4 if result.category == "scoreboard" else 0.2,
                    description=result.text[:60],
                    source="ocr",
                ))

    # -----------------------------------------------------------------
    # Sports intelligence
    # -----------------------------------------------------------------

    def add_sports(self, sports_result: Any) -> None:
        """Import sports analysis results.

        Args:
            sports_result: SportsAnalysisResult from shorts_generator.sports
        """
        if sports_result is None:
            return
        if not getattr(sports_result, "is_sports", False):
            return

        logger.debug("ContextBuilder: adding sports results")

        sports_ctx = getattr(sports_result, "sports_context", None)
        if sports_ctx is None:
            return

        self._context.sports_context = sports_ctx
        self._context.sport = getattr(sports_ctx, "sport", "")
        self._context.match_timeline = getattr(sports_ctx, "match_timeline", None)
        self._context.importance_map = getattr(sports_ctx, "importance_map", {})

        # Populate sports events list
        if self._context.match_timeline:
            self._context.sports_events = list(self._context.match_timeline.events)

        # Game state from latest state
        game_states = getattr(sports_ctx, "game_states", [])
        if game_states:
            self._context.game_state = game_states[-1]

        # Add top sports events to the main timeline
        if self._context.match_timeline:
            from .event_timeline import Event
            for se in self._context.match_timeline.events:
                if se.importance >= 0.4:
                    self._context.add_event(Event(
                        timestamp=se.timestamp,
                        end_timestamp=se.end_timestamp,
                        event_type=se.event_type,
                        confidence=se.confidence,
                        importance=se.importance,
                        description=se.description,
                        source="sports",
                        metadata={
                            "team": se.team,
                            "player": se.player,
                            "minute": se.minute,
                            "score_after": se.score_after,
                        },
                    ))

        # Update teams/score if sports has better data
        if sports_ctx.home_team and not self._context.teams:
            self._context.teams = sports_ctx.teams
        if sports_ctx.score and not self._context.score:
            self._context.score = sports_ctx.score
        if sports_ctx.competition and not self._context.competition:
            self._context.competition = sports_ctx.competition

    # -----------------------------------------------------------------
    # OCR analysis
    # -----------------------------------------------------------------

    def add_ocr_analysis(self, ocr_result: Any) -> None:
        """Import OCR analysis results and merge events.

        Args:
            ocr_result: OCRAnalysisResult from shorts_generator.ocr
        """
        if ocr_result is None:
            return

        logger.debug("ContextBuilder: adding OCR results")

        # OCR texts
        if hasattr(ocr_result, "ocr_texts"):
            self._context.ocr_texts = ocr_result.ocr_texts or []

        # Scoreboard
        if hasattr(ocr_result, "scoreboard") and ocr_result.scoreboard:
            self._context.scoreboard = ocr_result.scoreboard
            sb = ocr_result.scoreboard
            self._context.clock = sb.get("clock", "")
            self._context.score = sb.get("score", "")
            home = sb.get("home_team", "")
            away = sb.get("away_team", "")
            if home or away:
                self._context.teams = [t for t in [home, away] if t]
            self._context.competition = sb.get("competition", "")

        # Subtitles
        if hasattr(ocr_result, "subtitles"):
            self._context.subtitles = ocr_result.subtitles or []

        # Logos
        if hasattr(ocr_result, "logos"):
            self._context.logos = ocr_result.logos or []

        # Watermarks
        if hasattr(ocr_result, "watermarks"):
            self._context.watermarks = ocr_result.watermarks or []

        # Broadcast type
        if hasattr(ocr_result, "broadcast_info") and ocr_result.broadcast_info:
            bi = ocr_result.broadcast_info
            if hasattr(bi, "broadcast_type"):
                self._context.broadcast_type = bi.broadcast_type
            if hasattr(bi, "networks") and bi.networks:
                # Add networks as entities
                from .video_context import Entity
                for network in bi.networks:
                    self._context.entities.append(Entity(
                        name=network,
                        entity_type="network",
                        mentions=1,
                    ))

        # OCR results → legacy format
        if hasattr(ocr_result, "ocr_texts"):
            from .video_context import OCRResult
            for text_item in (ocr_result.ocr_texts or []):
                if isinstance(text_item, dict):
                    self._context.ocr_results.append(OCRResult(
                        timestamp=text_item.get("timestamp", 0.0),
                        text=text_item.get("text", ""),
                        confidence=text_item.get("confidence", 0.0),
                        category=text_item.get("region_type", ""),
                    ))

        # OCR events → timeline
        if hasattr(ocr_result, "ocr_events"):
            from .event_timeline import Event
            for ev in (ocr_result.ocr_events or []):
                self._context.add_event(Event(
                    timestamp=ev.get("timestamp", 0.0),
                    end_timestamp=ev.get("end_timestamp", 0.0),
                    event_type=ev.get("event_type", "text_overlay"),
                    confidence=ev.get("confidence", 0.5),
                    importance=ev.get("importance", 0.3),
                    description=ev.get("description", ""),
                    source=ev.get("source", "ocr"),
                    metadata=ev.get("metadata", {}),
                ))

    def add_vision(self, vision_result: Any) -> None:
        """Import vision analysis results and merge events.

        Args:
            vision_result: VisionResult from shorts_generator.vision
        """
        if vision_result is None:
            return

        logger.debug("ContextBuilder: adding vision results")

        # Vision summary
        if hasattr(vision_result, "vision_summary"):
            self._context.vision_summary = vision_result.vision_summary

        # Visual confidence
        if hasattr(vision_result, "visual_confidence"):
            self._context.visual_confidence = vision_result.visual_confidence

        # Visual tags
        if hasattr(vision_result, "visual_tags") and vision_result.visual_tags:
            from dataclasses import asdict
            tags = vision_result.visual_tags
            if hasattr(tags, "__dataclass_fields__"):
                self._context.visual_tags = asdict(tags)
            elif isinstance(tags, dict):
                self._context.visual_tags = tags

        # Scene descriptions
        if hasattr(vision_result, "scene_descriptions"):
            self._context.scene_descriptions = [
                {"timestamp": d.timestamp, "description": d.description, "confidence": d.confidence}
                if hasattr(d, "timestamp") else d
                for d in vision_result.scene_descriptions
            ]

        # Keyframes metadata (without image data)
        if hasattr(vision_result, "keyframe_count"):
            self._context.keyframes = [
                {"timestamp": d.get("timestamp", 0.0) if isinstance(d, dict) else getattr(d, "timestamp", 0.0)}
                for d in (vision_result.scene_descriptions or [])
            ]

        # Faces
        if hasattr(vision_result, "frame_faces"):
            self._context.faces = vision_result.frame_faces or []

        # Entities from vision
        if hasattr(vision_result, "entities") and vision_result.entities:
            ent_result = vision_result.entities
            if hasattr(ent_result, "entities"):
                from .video_context import Entity
                for ve in ent_result.entities:
                    self._context.entities.append(Entity(
                        name=getattr(ve, "name", ""),
                        entity_type=getattr(ve, "entity_type", ""),
                        mentions=getattr(ve, "occurrences", 1),
                        first_seen=getattr(ve, "first_seen", 0.0),
                        last_seen=getattr(ve, "last_seen", 0.0),
                    ))

        # Detected objects from vision
        if hasattr(vision_result, "frame_objects"):
            from .video_context import DetectedObject
            for fo in (vision_result.frame_objects or []):
                if hasattr(fo, "objects"):
                    for obj in fo.objects:
                        self._context.detected_objects.append(DetectedObject(
                            timestamp=getattr(obj, "timestamp", getattr(fo, "timestamp", 0.0)),
                            label=getattr(obj, "label", ""),
                            confidence=getattr(obj, "confidence", 0.0),
                        ))

        # Vision events → timeline
        if hasattr(vision_result, "vision_events"):
            from .event_timeline import Event
            for ev in (vision_result.vision_events or []):
                self._context.add_event(Event(
                    timestamp=ev.get("timestamp", 0.0),
                    end_timestamp=ev.get("end_timestamp", 0.0),
                    event_type=ev.get("event_type", "other"),
                    confidence=ev.get("confidence", 0.5),
                    importance=ev.get("importance", 0.3),
                    description=ev.get("description", ""),
                    source=ev.get("source", "vision"),
                ))

    # -----------------------------------------------------------------
    # Build
    # -----------------------------------------------------------------

    def build(self) -> VideoContext:
        """Finalize and return the VideoContext.

        Performs final cross-signal correlation to boost importance
        of events that are confirmed by multiple sources.
        """
        self._cross_correlate_events()
        logger.info(
            "VideoContext built: %d events, %d segments, type=%s",
            len(self._context.timeline),
            len(self._context.transcript_segments),
            self._context.content_type,
        )
        return self._context

    def _cross_correlate_events(self) -> None:
        """Boost importance of events confirmed by multiple signals.

        If a crowd cheer overlaps with high action AND a scene change,
        it's almost certainly a key moment — boost its importance.
        """
        events = self._context.timeline.events
        if len(events) < 2:
            return

        for i, event in enumerate(events):
            # Find overlapping events from different sources
            overlapping_sources = set()
            for other in events:
                if other is event:
                    continue
                if event.overlaps(other, tolerance=2.0):
                    overlapping_sources.add(other.source)

            # Boost importance for multi-source confirmation
            if len(overlapping_sources) >= 2:
                boost = min(0.3, len(overlapping_sources) * 0.1)
                event.importance = min(1.0, event.importance + boost)
