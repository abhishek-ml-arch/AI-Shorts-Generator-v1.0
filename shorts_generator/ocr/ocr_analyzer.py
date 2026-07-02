"""OCR Analyzer — the orchestrator for all text extraction and understanding.

Public API:
    result = analyze_ocr(video_path, config=OCRConfig(...))

Orchestrates:
    1. Frame sampling (reuses vision sampler)
    2. Text detection (EasyOCR / PaddleOCR / Tesseract)
    3. Text tracking (avoid redundant OCR)
    4. Scoreboard extraction
    5. Subtitle detection
    6. Watermark/logo detection
    7. Event generation (score changes, new captions)
    8. Caching

Integrates with the Understanding Engine via VideoContext.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OCRConfig:
    """Configuration for the OCR analyzer."""
    # Backend selection
    backend: str = "easyocr"  # easyocr, paddleocr, tesseract
    languages: List[str] = field(default_factory=lambda: ["en"])

    # Sampling
    target_fps: float = 0.5  # How often to sample for OCR
    max_frames: int = 60  # Max frames to OCR
    downscale_width: int = 960  # Higher res than vision for text clarity

    # Detection thresholds
    confidence_threshold: float = 0.3
    min_text_length: int = 2

    # Features
    scoreboard_detection: bool = True
    subtitle_detection: bool = True
    watermark_detection: bool = True
    text_tracking: bool = True

    # Performance
    use_gpu: bool = True
    batch_size: int = 4

    # Cache
    cache_enabled: bool = True
    cache_dir: str = ""

    @staticmethod
    def from_env() -> OCRConfig:
        """Create config from environment variables."""
        langs = os.getenv("OCR_LANGUAGES", "en").strip()
        return OCRConfig(
            backend=os.getenv("OCR_BACKEND", "easyocr").strip().lower(),
            languages=langs.split(","),
            target_fps=float(os.getenv("OCR_TARGET_FPS", "0.5")),
            max_frames=int(os.getenv("OCR_MAX_FRAMES", "60")),
            downscale_width=int(os.getenv("OCR_DOWNSCALE_WIDTH", "960")),
            confidence_threshold=float(os.getenv("OCR_CONFIDENCE", "0.3")),
            scoreboard_detection=os.getenv("OCR_SCOREBOARD", "true").lower() == "true",
            subtitle_detection=os.getenv("OCR_SUBTITLES", "true").lower() == "true",
            watermark_detection=os.getenv("OCR_WATERMARKS", "true").lower() == "true",
            text_tracking=os.getenv("OCR_TRACKING", "true").lower() == "true",
            use_gpu=os.getenv("OCR_USE_GPU", "true").lower() == "true",
            batch_size=int(os.getenv("OCR_BATCH_SIZE", "4")),
            cache_enabled=os.getenv("OCR_CACHE", "true").lower() == "true",
            cache_dir=os.getenv("OCR_CACHE_DIR", ""),
        )


@dataclass
class BroadcastInfo:
    """Structured broadcast information extracted from OCR."""
    broadcast_type: str = ""  # sports, news, entertainment, unknown
    clock: str = ""
    score: str = ""
    home_team: str = ""
    away_team: str = ""
    competition: str = ""
    networks: List[str] = field(default_factory=list)
    watermarks: List[str] = field(default_factory=list)


@dataclass
class OCRAnalysisResult:
    """Complete OCR analysis result for a video."""
    # All detected text (deduplicated)
    ocr_texts: List[Dict[str, Any]] = field(default_factory=list)

    # Structured extractions
    scoreboard: Optional[Dict[str, Any]] = None
    subtitles: List[Dict[str, Any]] = field(default_factory=list)
    lower_thirds: List[Dict[str, Any]] = field(default_factory=list)
    logos: List[Dict[str, Any]] = field(default_factory=list)
    watermarks: List[Dict[str, Any]] = field(default_factory=list)

    # Broadcast info
    broadcast_info: BroadcastInfo = field(default_factory=BroadcastInfo)

    # Events for timeline integration
    ocr_events: List[Dict[str, Any]] = field(default_factory=list)

    # Stats
    frame_count: int = 0
    text_region_count: int = 0
    analysis_time_seconds: float = 0.0
    cached: bool = False


# ---------------------------------------------------------------------------
# Frame sampling for OCR
# ---------------------------------------------------------------------------

def _sample_frames_for_ocr(
    video_path: str,
    config: OCRConfig,
    duration: float = 0.0,
    scene_boundaries: Optional[List[Any]] = None,
) -> List[Tuple[float, np.ndarray]]:
    """Sample frames for OCR analysis.

    Uses a higher resolution than vision sampling since text clarity matters.
    Prioritizes frames at scene boundaries (new overlays often appear).

    Returns list of (timestamp, image) tuples.
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Cannot open video for OCR: %s", video_path)
        return []

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_duration = duration or (total_frames / src_fps if src_fps > 0 else 0.0)

    if vid_duration <= 0:
        cap.release()
        return []

    # Compute sample timestamps
    timestamps: List[float] = []

    # Uniform sampling
    interval = 1.0 / config.target_fps
    t = 0.0
    while t < vid_duration:
        timestamps.append(t)
        t += interval

    # Add scene boundary frames (text often changes at cuts)
    if scene_boundaries:
        for boundary in scene_boundaries:
            ts = float(boundary.timestamp) if hasattr(boundary, "timestamp") else float(boundary)
            # Frame just after the cut
            after = ts + 0.3
            if 0 <= after < vid_duration:
                timestamps.append(after)

    # Deduplicate and sort
    timestamps = sorted(set(timestamps))

    # Limit
    if len(timestamps) > config.max_frames:
        step = len(timestamps) / config.max_frames
        timestamps = [timestamps[int(i * step)] for i in range(config.max_frames)]

    # Extract frames
    frames: List[Tuple[float, np.ndarray]] = []
    downscale = config.downscale_width

    for ts in timestamps:
        frame_idx = int(ts * src_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Downscale (but keep higher than vision for text clarity)
        h, w = frame.shape[:2]
        if w > downscale:
            scale = downscale / w
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        frames.append((ts, frame))

    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Text tracking (avoid redundant OCR)
# ---------------------------------------------------------------------------

class TextTracker:
    """Tracks text across frames to avoid redundant OCR.

    If a frame looks visually similar to the previous one in the
    text regions, skip OCR and reuse the previous detection.
    """

    def __init__(self, similarity_threshold: float = 0.92) -> None:
        self._threshold = similarity_threshold
        self._prev_regions_hash: Optional[str] = None
        self._prev_detection: Optional[Any] = None

    def should_ocr(self, image: np.ndarray) -> bool:
        """Check if this frame needs OCR or can reuse previous."""
        current_hash = self._compute_text_region_hash(image)
        if self._prev_regions_hash is None:
            self._prev_regions_hash = current_hash
            return True

        # Compare hashes
        if current_hash == self._prev_regions_hash:
            return False

        self._prev_regions_hash = current_hash
        return True

    def get_cached_detection(self, timestamp: float) -> Optional[Any]:
        """Get the cached detection with updated timestamp."""
        if self._prev_detection is None:
            return None
        from .text_detector import TextDetection
        # Create a copy with new timestamp
        return TextDetection(
            timestamp=timestamp,
            regions=self._prev_detection.regions,
            full_text=self._prev_detection.full_text,
            has_scoreboard=self._prev_detection.has_scoreboard,
            has_subtitle=self._prev_detection.has_subtitle,
            has_lower_third=self._prev_detection.has_lower_third,
            has_watermark=self._prev_detection.has_watermark,
        )

    def update(self, detection: Any) -> None:
        """Update the tracker with new detection."""
        self._prev_detection = detection

    @staticmethod
    def _compute_text_region_hash(image: np.ndarray) -> str:
        """Compute a quick hash of text-likely regions.

        Focuses on top 15% and bottom 25% of frame where text lives.
        """
        import cv2
        import hashlib

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Sample top and bottom strips
        top_strip = gray[:int(h * 0.15), :]
        bottom_strip = gray[int(h * 0.75):, :]

        # Resize to tiny for fast hashing
        top_small = cv2.resize(top_strip, (32, 8))
        bottom_small = cv2.resize(bottom_strip, (32, 8))

        combined = np.concatenate([top_small.flatten(), bottom_small.flatten()])
        # Quantize to reduce noise sensitivity
        quantized = (combined // 16).astype(np.uint8)

        return hashlib.md5(quantized.tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# OCR event detection
# ---------------------------------------------------------------------------

def _detect_ocr_events(
    detections: List[Any],
    scoreboards: List[Optional[Any]],
) -> List[Dict[str, Any]]:
    """Generate timeline events from OCR analysis.

    Detects:
        - Score changes
        - Clock advances (minute markers)
        - New player captions
        - Replay graphics
        - VAR graphics
        - Breaking news banners
    """
    from .scoreboard_detector import ScoreboardDetector

    events: List[Dict[str, Any]] = []
    sb_detector = ScoreboardDetector()
    prev_scoreboard: Optional[Any] = None

    for i, sb in enumerate(scoreboards):
        if sb is None:
            continue

        # Score change detection
        if prev_scoreboard is not None:
            if sb_detector.detect_score_change(prev_scoreboard, sb):
                events.append({
                    "timestamp": sb.timestamp,
                    "event_type": "scoreboard_change",
                    "confidence": sb.confidence,
                    "importance": 0.9,
                    "description": f"Score change: {sb.score} ({sb.home_team} vs {sb.away_team})",
                    "source": "ocr",
                    "metadata": {"score": sb.score, "clock": sb.clock},
                })

        # Clock milestone detection (every 15 minutes in football)
        if sb.clock_seconds > 0 and prev_scoreboard and prev_scoreboard.clock_seconds > 0:
            prev_min = int(prev_scoreboard.clock_seconds / 60)
            curr_min = int(sb.clock_seconds / 60)
            # Detect halftime / fulltime boundaries
            if prev_min < 45 <= curr_min:
                events.append({
                    "timestamp": sb.timestamp,
                    "event_type": "text_overlay",
                    "confidence": 0.7,
                    "importance": 0.5,
                    "description": "Half-time",
                    "source": "ocr",
                })
            elif prev_min < 90 <= curr_min:
                events.append({
                    "timestamp": sb.timestamp,
                    "event_type": "text_overlay",
                    "confidence": 0.7,
                    "importance": 0.5,
                    "description": "Full-time",
                    "source": "ocr",
                })

        prev_scoreboard = sb

    # Detect new text overlays (lower thirds, captions)
    prev_text_set: set = set()
    for det in detections:
        if not hasattr(det, "regions"):
            continue
        for region in det.regions:
            if region.region_type == "lower_third" and region.text:
                text_key = region.text.strip().lower()
                if text_key not in prev_text_set and len(region.text) > 5:
                    events.append({
                        "timestamp": det.timestamp,
                        "event_type": "text_overlay",
                        "confidence": region.confidence,
                        "importance": 0.4,
                        "description": f"Caption: {region.text[:50]}",
                        "source": "ocr",
                    })
                    prev_text_set.add(text_key)

    return events


# ---------------------------------------------------------------------------
# Broadcast type detection
# ---------------------------------------------------------------------------

def _detect_broadcast_type(
    scoreboards: List[Optional[Any]],
    watermark_result: Dict[str, List[Any]],
    detections: List[Any],
) -> BroadcastInfo:
    """Determine the broadcast type from OCR evidence."""
    info = BroadcastInfo()

    # If we have scoreboards with scores, it's sports
    valid_scoreboards = [sb for sb in scoreboards if sb is not None and sb.confidence > 0.3]
    if valid_scoreboards:
        info.broadcast_type = "sports"
        # Use the highest-confidence scoreboard
        best = max(valid_scoreboards, key=lambda s: s.confidence)
        info.clock = best.clock
        info.score = best.score
        info.home_team = best.home_team
        info.away_team = best.away_team
        info.competition = best.competition

    # Networks from watermarks/logos
    logos = watermark_result.get("logos", [])
    for logo in logos:
        if hasattr(logo, "category") and logo.category == "network":
            info.networks.append(logo.name)

    watermarks = watermark_result.get("watermarks", [])
    for wm in watermarks:
        if hasattr(wm, "text"):
            info.watermarks.append(wm.text)

    # News detection from banners
    if not info.broadcast_type:
        for det in detections:
            if hasattr(det, "regions"):
                for region in det.regions:
                    text_lower = region.text.lower() if region.text else ""
                    if "breaking" in text_lower or "news" in text_lower:
                        info.broadcast_type = "news"
                        break

    if not info.broadcast_type:
        info.broadcast_type = "unknown"

    return info


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def analyze_ocr(
    video_path: str,
    config: Optional[OCRConfig] = None,
    duration: float = 0.0,
    scene_boundaries: Optional[List[Any]] = None,
) -> OCRAnalysisResult:
    """Analyze all visible text in a video.

    This is the single public API for the OCR package.
    It orchestrates text detection, scoreboard extraction, subtitle
    detection, watermark detection, and event generation.

    Args:
        video_path: Path to the video file.
        config: OCR configuration. Uses env vars if None.
        duration: Video duration (avoids re-probing).
        scene_boundaries: Pre-computed scene boundaries (reused).

    Returns:
        OCRAnalysisResult with all text intelligence.
    """
    import time as time_mod

    config = config or OCRConfig.from_env()
    start_time = time_mod.time()

    print("\n[ocr] ─────────────────────────────────────────────", flush=True)
    print("[ocr] OCR & Broadcast Intelligence", flush=True)
    print(f"[ocr] Backend: {config.backend}", flush=True)
    print("[ocr] ─────────────────────────────────────────────", flush=True)

    # --- Check cache ---
    from .ocr_cache import OCRCache

    cache: Optional[OCRCache] = None
    config_hash = ""
    if config.cache_enabled:
        cache_dir = config.cache_dir or "output/.ocr_cache"
        cache = OCRCache(cache_dir=cache_dir)
        config_hash = OCRCache.compute_config_hash({
            "backend": config.backend,
            "languages": config.languages,
            "target_fps": config.target_fps,
            "max_frames": config.max_frames,
        })
        cached = cache.get(video_path, config_hash)
        if cached:
            elapsed = time_mod.time() - start_time
            result = _deserialize_result(cached)
            result.cached = True
            result.analysis_time_seconds = elapsed
            return result

    # --- Step 1: Frame sampling ---
    print("[ocr] Sampling frames...", flush=True)
    frames = _sample_frames_for_ocr(
        video_path, config, duration=duration, scene_boundaries=scene_boundaries
    )

    if not frames:
        print("[ocr] No frames extracted — skipping OCR", flush=True)
        return OCRAnalysisResult(analysis_time_seconds=time_mod.time() - start_time)

    print(f"[ocr] Sampled {len(frames)} frames for OCR", flush=True)

    # --- Step 2: Text detection ---
    print("[ocr] Detecting text...", flush=True)
    from .text_detector import TextDetector

    detector = TextDetector(
        backend=config.backend,
        languages=config.languages,
        use_gpu=config.use_gpu,
        confidence_threshold=config.confidence_threshold,
    )

    # Apply text tracking to skip similar frames
    tracker = TextTracker() if config.text_tracking else None
    detections: List[Any] = []
    skipped = 0

    for ts, image in frames:
        if tracker and not tracker.should_ocr(image):
            # Reuse previous detection
            cached_det = tracker.get_cached_detection(ts)
            if cached_det:
                detections.append(cached_det)
                skipped += 1
                continue

        detection = detector.detect(image, timestamp=ts)
        detections.append(detection)
        if tracker:
            tracker.update(detection)

    ocr_count = len(frames) - skipped
    print(f"[ocr] OCR'd {ocr_count} frames (skipped {skipped} via tracking)", flush=True)

    # --- Step 3: Scoreboard detection ---
    scoreboards: List[Optional[Any]] = []
    if config.scoreboard_detection:
        print("[ocr] Extracting scoreboards...", flush=True)
        from .scoreboard_detector import ScoreboardDetector
        sb_detector = ScoreboardDetector()
        scoreboards = sb_detector.extract_batch(detections)
        valid_sb = [s for s in scoreboards if s is not None]
        if valid_sb:
            print(f"[ocr] Found {len(valid_sb)} scoreboard frames", flush=True)

    # --- Step 4: Subtitle detection ---
    subtitle_result: Dict[str, List[Any]] = {"subtitles": [], "lower_thirds": [], "news_banners": []}
    if config.subtitle_detection:
        print("[ocr] Detecting subtitles...", flush=True)
        from .subtitle_detector import SubtitleDetector
        sub_detector = SubtitleDetector()
        subtitle_result = sub_detector.extract_all(detections)
        if subtitle_result["subtitles"]:
            print(f"[ocr] Found {len(subtitle_result['subtitles'])} subtitle segments", flush=True)
        if subtitle_result["lower_thirds"]:
            print(f"[ocr] Found {len(subtitle_result['lower_thirds'])} lower thirds", flush=True)

    # --- Step 5: Watermark/logo detection ---
    watermark_result: Dict[str, List[Any]] = {"watermarks": [], "logos": []}
    if config.watermark_detection:
        print("[ocr] Detecting watermarks/logos...", flush=True)
        from .watermark_detector import WatermarkDetector
        wm_detector = WatermarkDetector()
        watermark_result = wm_detector.analyze(detections)
        if watermark_result["watermarks"]:
            print(f"[ocr] Found {len(watermark_result['watermarks'])} watermarks", flush=True)
        if watermark_result["logos"]:
            print(f"[ocr] Found {len(watermark_result['logos'])} logos", flush=True)

    # --- Step 6: Event detection ---
    print("[ocr] Detecting OCR events...", flush=True)
    ocr_events = _detect_ocr_events(detections, scoreboards)

    # --- Step 7: Broadcast type ---
    broadcast_info = _detect_broadcast_type(scoreboards, watermark_result, detections)

    # --- Build result ---
    # Collect all unique text
    all_texts: List[Dict[str, Any]] = []
    seen_texts: set = set()
    for det in detections:
        if not hasattr(det, "regions"):
            continue
        for region in det.regions:
            if not region.text or region.text in seen_texts:
                continue
            seen_texts.add(region.text)
            all_texts.append({
                "text": region.text,
                "timestamp": det.timestamp,
                "position": region.position,
                "region_type": region.region_type,
                "confidence": region.confidence,
            })

    total_regions = sum(len(d.regions) for d in detections if hasattr(d, "regions"))

    # Best scoreboard
    best_scoreboard = None
    valid_sbs = [s for s in scoreboards if s is not None and s.confidence > 0.3]
    if valid_sbs:
        best = max(valid_sbs, key=lambda s: s.confidence)
        best_scoreboard = {
            "clock": best.clock,
            "score": best.score,
            "home_team": best.home_team,
            "away_team": best.away_team,
            "competition": best.competition,
            "period": best.period,
            "confidence": best.confidence,
        }

    elapsed = time_mod.time() - start_time

    result = OCRAnalysisResult(
        ocr_texts=all_texts,
        scoreboard=best_scoreboard,
        subtitles=[
            {"text": s.text, "start": s.start_time, "end": s.end_time, "speaker": s.speaker}
            for s in subtitle_result.get("subtitles", [])
            if hasattr(s, "text")
        ],
        lower_thirds=[
            {"text": lt.text, "timestamp": lt.timestamp, "person_name": lt.person_name, "title": lt.title}
            for lt in subtitle_result.get("lower_thirds", [])
            if hasattr(lt, "text")
        ],
        logos=[
            {"name": l.name, "category": l.category, "confidence": l.confidence}
            for l in watermark_result.get("logos", [])
            if hasattr(l, "name")
        ],
        watermarks=[
            {"text": w.text, "position": w.position, "persistence": w.persistence, "category": w.category}
            for w in watermark_result.get("watermarks", [])
            if hasattr(w, "text")
        ],
        broadcast_info=broadcast_info,
        ocr_events=ocr_events,
        frame_count=len(frames),
        text_region_count=total_regions,
        analysis_time_seconds=elapsed,
        cached=False,
    )

    # --- Save to cache ---
    if cache:
        serialized = _serialize_result(result)
        cache.put(
            video_path, config_hash, serialized,
            frame_count=len(frames),
            text_region_count=total_regions,
            has_scoreboard=best_scoreboard is not None,
            duration=duration,
        )

    print(f"[ocr] ─────────────────────────────────────────────", flush=True)
    print(
        f"[ocr] Complete: {len(all_texts)} texts, "
        f"{len(ocr_events)} events, {elapsed:.1f}s",
        flush=True,
    )
    if broadcast_info.broadcast_type != "unknown":
        print(f"[ocr] Broadcast: {broadcast_info.broadcast_type}", flush=True)
    if best_scoreboard:
        print(
            f"[ocr] Scoreboard: {best_scoreboard.get('home_team', '?')} "
            f"{best_scoreboard.get('score', '?')} "
            f"{best_scoreboard.get('away_team', '?')} "
            f"({best_scoreboard.get('clock', '')})",
            flush=True,
        )
    print(f"[ocr] ─────────────────────────────────────────────\n", flush=True)

    return result


# ---------------------------------------------------------------------------
# Serialization helpers (for cache)
# ---------------------------------------------------------------------------

def _serialize_result(result: OCRAnalysisResult) -> Dict[str, Any]:
    """Serialize OCRAnalysisResult for caching."""
    from dataclasses import asdict

    return {
        "ocr_texts": result.ocr_texts,
        "scoreboard": result.scoreboard,
        "subtitles": result.subtitles,
        "lower_thirds": result.lower_thirds,
        "logos": result.logos,
        "watermarks": result.watermarks,
        "broadcast_info": asdict(result.broadcast_info),
        "ocr_events": result.ocr_events,
        "frame_count": result.frame_count,
        "text_region_count": result.text_region_count,
        "analysis_time_seconds": result.analysis_time_seconds,
    }


def _deserialize_result(data: Dict[str, Any]) -> OCRAnalysisResult:
    """Deserialize cached dict back to OCRAnalysisResult."""
    bi_data = data.get("broadcast_info", {})
    broadcast_info = BroadcastInfo(
        broadcast_type=bi_data.get("broadcast_type", "unknown"),
        clock=bi_data.get("clock", ""),
        score=bi_data.get("score", ""),
        home_team=bi_data.get("home_team", ""),
        away_team=bi_data.get("away_team", ""),
        competition=bi_data.get("competition", ""),
        networks=bi_data.get("networks", []),
        watermarks=bi_data.get("watermarks", []),
    )

    return OCRAnalysisResult(
        ocr_texts=data.get("ocr_texts", []),
        scoreboard=data.get("scoreboard"),
        subtitles=data.get("subtitles", []),
        lower_thirds=data.get("lower_thirds", []),
        logos=data.get("logos", []),
        watermarks=data.get("watermarks", []),
        broadcast_info=broadcast_info,
        ocr_events=data.get("ocr_events", []),
        frame_count=data.get("frame_count", 0),
        text_region_count=data.get("text_region_count", 0),
        analysis_time_seconds=data.get("analysis_time_seconds", 0.0),
        cached=True,
    )
