"""Vision Analyzer — the orchestrator for all visual understanding.

Public API:
    results = analyze_vision(video_path, config=VisionConfig(...))

Orchestrates:
    1. Frame sampling (intelligent extraction)
    2. Keyframe selection (most informative frames)
    3. Scene classification (environment, crowd, lighting)
    4. Object detection (people, equipment, actions)
    5. Face detection (faces, expressions, close-ups)
    6. Entity extraction (names, teams, brands)
    7. Scene description generation
    8. Event generation (visual events for timeline)
    9. Caching (never analyze the same video twice)

Integrates with the Understanding Engine via VideoContext.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vision model registry
# ---------------------------------------------------------------------------

SUPPORTED_MODELS = [
    "florence-2",
    "qwen2.5-vl",
    "minicpm-v",
    "gemini-vision",
    "openai-vision",
    "none",  # Heuristic-only mode
]


@dataclass
class VisionConfig:
    """Configuration for the vision analyzer."""
    # Model selection
    model: str = "none"  # One of SUPPORTED_MODELS
    model_path: str = ""  # Path for local models
    api_key: str = ""  # API key for cloud models
    api_base_url: str = ""  # Optional custom endpoint

    # Sampling
    target_fps: float = 0.5
    max_keyframes: int = 30
    min_keyframes: int = 5
    downscale_width: int = 640

    # Detection
    face_detection: bool = True
    object_detection: bool = True
    scene_classification: bool = True
    entity_extraction: bool = True
    generate_descriptions: bool = True

    # Performance
    batch_size: int = 4
    num_workers: int = 2
    use_gpu: bool = True

    # Cache
    cache_enabled: bool = True
    cache_dir: str = ""
    save_thumbnails: bool = False

    @staticmethod
    def from_env() -> VisionConfig:
        """Create config from environment variables."""
        return VisionConfig(
            model=os.getenv("VISION_MODEL", "none").strip().lower(),
            model_path=os.getenv("VISION_MODEL_PATH", "").strip(),
            api_key=os.getenv("VISION_API_KEY", "").strip(),
            api_base_url=os.getenv("VISION_API_BASE_URL", "").strip(),
            target_fps=float(os.getenv("VISION_TARGET_FPS", "0.5")),
            max_keyframes=int(os.getenv("VISION_MAX_KEYFRAMES", "30")),
            downscale_width=int(os.getenv("VISION_DOWNSCALE_WIDTH", "640")),
            face_detection=os.getenv("VISION_FACE_DETECTION", "true").lower() == "true",
            object_detection=os.getenv("VISION_OBJECT_DETECTION", "true").lower() == "true",
            scene_classification=os.getenv("VISION_SCENE_CLASSIFICATION", "true").lower() == "true",
            entity_extraction=os.getenv("VISION_ENTITY_EXTRACTION", "true").lower() == "true",
            generate_descriptions=os.getenv("VISION_DESCRIPTIONS", "true").lower() == "true",
            batch_size=int(os.getenv("VISION_BATCH_SIZE", "4")),
            num_workers=int(os.getenv("VISION_NUM_WORKERS", "2")),
            use_gpu=os.getenv("VISION_USE_GPU", "true").lower() == "true",
            cache_enabled=os.getenv("VISION_CACHE", "true").lower() == "true",
            cache_dir=os.getenv("VISION_CACHE_DIR", ""),
            save_thumbnails=os.getenv("VISION_SAVE_THUMBNAILS", "false").lower() == "true",
        )


@dataclass
class SceneDescription:
    """A concise description of what's happening in a keyframe."""
    timestamp: float = 0.0
    description: str = ""
    confidence: float = 0.0


@dataclass
class VisualTags:
    """Structured visual tags for a video."""
    objects: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    colors: List[str] = field(default_factory=list)
    locations: List[str] = field(default_factory=list)
    mood: str = "neutral"
    camera_types: List[str] = field(default_factory=list)
    weather: str = ""
    lighting: str = "natural"
    motion_level: str = "medium"


@dataclass
class VisionResult:
    """Complete vision analysis result for a video."""
    # Summary
    vision_summary: str = ""
    visual_confidence: float = 0.0

    # Tags and descriptions
    visual_tags: VisualTags = field(default_factory=VisualTags)
    scene_descriptions: List[SceneDescription] = field(default_factory=list)

    # Raw results from sub-analyzers
    keyframe_count: int = 0
    scene_classifications: List[Any] = field(default_factory=list)
    frame_objects: List[Any] = field(default_factory=list)
    frame_faces: List[Any] = field(default_factory=list)
    entities: Any = None  # EntityExtractionResult

    # Events for timeline integration
    vision_events: List[Dict[str, Any]] = field(default_factory=list)

    # Performance
    analysis_time_seconds: float = 0.0
    cached: bool = False


# ---------------------------------------------------------------------------
# Vision model loader
# ---------------------------------------------------------------------------

def _load_vision_model(config: VisionConfig) -> Optional[Callable]:
    """Load the configured vision model.

    Returns a callable with signature:
        (image: np.ndarray, prompt: str) -> str

    Returns None if model is "none" or loading fails.
    """
    model_name = config.model.lower()

    if model_name == "none" or not model_name:
        return None

    if model_name == "openai-vision":
        return _create_openai_vision_fn(config)
    elif model_name == "gemini-vision":
        return _create_gemini_vision_fn(config)
    elif model_name in ("florence-2", "qwen2.5-vl", "minicpm-v"):
        return _create_local_vision_fn(config)

    logger.warning("Unknown vision model: %s — falling back to heuristics", model_name)
    return None


def _create_openai_vision_fn(config: VisionConfig) -> Optional[Callable]:
    """Create an OpenAI Vision API callable."""
    api_key = config.api_key or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        logger.warning("No API key for OpenAI Vision — skipping")
        return None

    base_url = config.api_base_url or os.getenv("OPENAI_BASE_URL", "") or None

    def call_openai_vision(image: np.ndarray, prompt: str) -> str:
        import base64
        import cv2
        from openai import OpenAI

        # Encode image as base64 JPEG
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64_image = base64.b64encode(buffer).decode("utf-8")

        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "low",
                        },
                    },
                ],
            }],
            max_tokens=500,
        )
        return response.choices[0].message.content or ""

    return call_openai_vision


def _create_gemini_vision_fn(config: VisionConfig) -> Optional[Callable]:
    """Create a Gemini Vision API callable."""
    api_key = config.api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.warning("No API key for Gemini Vision — skipping")
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def call_gemini_vision(image: np.ndarray, prompt: str) -> str:
        import cv2
        import google.generativeai as genai
        from PIL import Image as PILImage

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)

        # Convert BGR numpy to PIL Image
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = PILImage.fromarray(rgb)

        response = model.generate_content([prompt, pil_image])
        return response.text or ""

    return call_gemini_vision


def _create_local_vision_fn(config: VisionConfig) -> Optional[Callable]:
    """Create a local vision model callable (Florence-2, Qwen2.5-VL, MiniCPM-V).

    These models require transformers + torch. Returns None if not available.
    """
    model_name = config.model.lower()

    try:
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM
    except ImportError:
        logger.warning(
            "transformers/torch not available for local vision model %s",
            model_name,
        )
        return None

    # Model ID mapping
    model_ids = {
        "florence-2": "microsoft/Florence-2-base",
        "qwen2.5-vl": "Qwen/Qwen2.5-VL-3B-Instruct",
        "minicpm-v": "openbmb/MiniCPM-V-2_6",
    }

    model_id = config.model_path or model_ids.get(model_name, "")
    if not model_id:
        logger.warning("No model ID for %s", model_name)
        return None

    logger.info("Loading local vision model: %s", model_id)

    try:
        device = "cuda" if config.use_gpu and torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)

        def call_local_vision(image: np.ndarray, prompt: str) -> str:
            import cv2
            from PIL import Image as PILImage

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(rgb)

            inputs = processor(text=prompt, images=pil_image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=300)

            result = processor.decode(outputs[0], skip_special_tokens=True)
            return result

        return call_local_vision

    except Exception as e:
        logger.warning("Failed to load local vision model %s: %s", model_id, e)
        return None


# ---------------------------------------------------------------------------
# Scene description generation
# ---------------------------------------------------------------------------

def _generate_scene_descriptions(
    keyframes: List[Any],
    scene_classifications: List[Any],
    frame_objects: List[Any],
    frame_faces: List[Any],
    vision_fn: Optional[Callable],
) -> List[SceneDescription]:
    """Generate concise scene descriptions for keyframes.

    If a vision model is available, uses it for rich descriptions.
    Otherwise, builds descriptions from heuristic analysis results.
    """
    descriptions: List[SceneDescription] = []

    for i, kf in enumerate(keyframes):
        sc = scene_classifications[i] if i < len(scene_classifications) else None
        fo = frame_objects[i] if i < len(frame_objects) else None
        ff = frame_faces[i] if i < len(frame_faces) else None

        if vision_fn is not None:
            desc = _describe_with_vision(kf, vision_fn)
            if desc:
                descriptions.append(desc)
                continue

        # Heuristic description
        desc = _describe_heuristic(kf, sc, fo, ff)
        descriptions.append(desc)

    return descriptions


def _describe_with_vision(keyframe: Any, vision_fn: Callable) -> Optional[SceneDescription]:
    """Use vision model to generate a concise frame description."""
    prompt = (
        "Describe what is happening in this video frame in ONE concise sentence. "
        "Include: who/what is visible, what action is happening, and the setting. "
        "Example: 'A football player wearing a red jersey celebrates after "
        "scoring in a packed stadium.' Respond with ONLY the description."
    )

    try:
        raw = vision_fn(keyframe.image, prompt)
        desc = raw.strip().strip('"').strip("'")
        # Clean up — ensure it's one sentence
        if "." in desc:
            desc = desc.split(".")[0] + "."
        if len(desc) < 10:
            return None
        return SceneDescription(
            timestamp=keyframe.timestamp,
            description=desc,
            confidence=0.8,
        )
    except Exception as e:
        logger.debug("Vision description failed: %s", e)
        return None


def _describe_heuristic(
    keyframe: Any, sc: Any, fo: Any, ff: Any,
) -> SceneDescription:
    """Build a description from heuristic analysis results."""
    parts: List[str] = []

    # Environment
    if sc and hasattr(sc, "environment") and sc.environment != "unknown":
        parts.append(f"A {sc.environment} scene")
    else:
        parts.append("A scene")

    # People/crowd
    if ff and hasattr(ff, "face_count"):
        if ff.face_count > 5:
            parts.append("with a crowd of people")
        elif ff.face_count > 1:
            parts.append(f"with {ff.face_count} people visible")
        elif ff.face_count == 1:
            if ff.is_close_up:
                parts.append("showing a close-up of a person")
            else:
                parts.append("with one person visible")

    # Objects/actions
    if fo and hasattr(fo, "actions") and fo.actions:
        action = fo.actions[0]
        parts.append(f"— {action}")

    # Lighting/mood
    if sc and hasattr(sc, "lighting") and sc.lighting not in ("natural", ""):
        parts.append(f"in {sc.lighting} lighting")

    description = " ".join(parts) + "."

    return SceneDescription(
        timestamp=keyframe.timestamp,
        description=description,
        confidence=0.4,
    )


# ---------------------------------------------------------------------------
# Visual event detection
# ---------------------------------------------------------------------------

def _detect_vision_events(
    keyframes: List[Any],
    scene_classifications: List[Any],
    frame_objects: List[Any],
    frame_faces: List[Any],
) -> List[Dict[str, Any]]:
    """Generate timeline events from visual analysis.

    Detects:
        - Crowd appearances
        - Celebrations (multiple people + energetic mood)
        - Close-ups (face fills frame)
        - Scoreboard visibility
        - Replay indicators
        - Logo appearances
        - Ball visible (sports)
        - Player celebrating
    """
    events: List[Dict[str, Any]] = []

    prev_crowd = False
    crowd_start: Optional[float] = None

    for i, kf in enumerate(keyframes):
        sc = scene_classifications[i] if i < len(scene_classifications) else None
        fo = frame_objects[i] if i < len(frame_objects) else None
        ff = frame_faces[i] if i < len(frame_faces) else None
        ts = kf.timestamp

        # Crowd detection event
        is_crowd = (sc and hasattr(sc, "crowd_present") and sc.crowd_present)
        if is_crowd and not prev_crowd:
            crowd_start = ts
        elif not is_crowd and prev_crowd and crowd_start is not None:
            events.append({
                "timestamp": crowd_start,
                "end_timestamp": ts,
                "event_type": "crowd_cheer",
                "confidence": 0.6,
                "importance": 0.5,
                "description": "Crowd visible",
                "source": "vision",
            })
            crowd_start = None
        prev_crowd = is_crowd

        # Close-up detection
        if ff and hasattr(ff, "is_close_up") and ff.is_close_up:
            events.append({
                "timestamp": ts,
                "event_type": "person_enter",
                "confidence": 0.7,
                "importance": 0.4,
                "description": "Close-up shot",
                "source": "vision",
            })

        # Celebration detection (people + energetic mood)
        if (
            sc and hasattr(sc, "mood") and sc.mood == "celebratory"
            or (fo and hasattr(fo, "actions") and "celebrating" in fo.actions)
        ):
            events.append({
                "timestamp": ts,
                "event_type": "highlight",
                "confidence": 0.7,
                "importance": 0.7,
                "description": "Celebration detected",
                "source": "vision",
            })

        # Replay detection
        if sc and hasattr(sc, "is_replay") and sc.is_replay:
            events.append({
                "timestamp": ts,
                "event_type": "replay",
                "confidence": 0.6,
                "importance": 0.3,
                "description": "Replay",
                "source": "vision",
            })

        # Scoreboard/text overlay
        if fo and hasattr(fo, "objects"):
            for obj in fo.objects:
                if obj.category == "text_overlay" and obj.confidence > 0.5:
                    events.append({
                        "timestamp": ts,
                        "event_type": "scoreboard_change",
                        "confidence": obj.confidence,
                        "importance": 0.4,
                        "description": f"Text overlay: {obj.label}",
                        "source": "vision",
                    })
                    break

        # Ball/sports equipment visible
        if fo and hasattr(fo, "objects"):
            for obj in fo.objects:
                if obj.category == "sports_equipment" and obj.confidence > 0.4:
                    events.append({
                        "timestamp": ts,
                        "event_type": "object_appear",
                        "confidence": obj.confidence,
                        "importance": 0.3,
                        "description": f"{obj.label} visible",
                        "source": "vision",
                    })
                    break

    # Flush trailing crowd
    if prev_crowd and crowd_start is not None and keyframes:
        events.append({
            "timestamp": crowd_start,
            "end_timestamp": keyframes[-1].timestamp,
            "event_type": "crowd_cheer",
            "confidence": 0.6,
            "importance": 0.5,
            "description": "Crowd visible",
            "source": "vision",
        })

    return events


# ---------------------------------------------------------------------------
# Visual tags aggregation
# ---------------------------------------------------------------------------

def _aggregate_visual_tags(
    scene_classifications: List[Any],
    frame_objects: List[Any],
    scene_descriptions: List[SceneDescription],
) -> VisualTags:
    """Aggregate visual information across all keyframes into tags."""
    all_objects: List[str] = []
    all_actions: List[str] = []
    all_colors: List[str] = []
    all_locations: List[str] = []
    all_camera_types: List[str] = []
    moods: List[str] = []
    lightings: List[str] = []
    weathers: List[str] = []
    motion_levels: List[str] = []

    for sc in scene_classifications:
        if not sc or not hasattr(sc, "environment"):
            continue
        if sc.environment != "unknown":
            all_locations.append(sc.environment)
        if sc.camera_angle != "unknown":
            all_camera_types.append(sc.camera_angle)
        if sc.mood != "neutral":
            moods.append(sc.mood)
        if sc.lighting:
            lightings.append(sc.lighting)
        if sc.weather:
            weathers.append(sc.weather)
        if sc.motion_level:
            motion_levels.append(sc.motion_level)
        all_objects.extend(sc.visual_tags)

    for fo in frame_objects:
        if not fo or not hasattr(fo, "objects"):
            continue
        for obj in fo.objects:
            all_objects.append(obj.label)
        all_actions.extend(fo.actions)
        all_colors.extend(fo.dominant_colors)

    # Deduplicate and rank by frequency
    def top_n(items: List[str], n: int = 10) -> List[str]:
        if not items:
            return []
        counts: Dict[str, int] = {}
        for item in items:
            if item:
                counts[item] = counts.get(item, 0) + 1
        sorted_items = sorted(counts.keys(), key=lambda x: counts[x], reverse=True)
        return sorted_items[:n]

    def most_common(items: List[str]) -> str:
        if not items:
            return ""
        counts: Dict[str, int] = {}
        for item in items:
            if item:
                counts[item] = counts.get(item, 0) + 1
        return max(counts.keys(), key=lambda x: counts[x]) if counts else ""

    return VisualTags(
        objects=top_n(all_objects, 15),
        actions=top_n(all_actions, 10),
        colors=top_n(all_colors, 6),
        locations=top_n(all_locations, 5),
        mood=most_common(moods) or "neutral",
        camera_types=top_n(all_camera_types, 5),
        weather=most_common(weathers) or "",
        lighting=most_common(lightings) or "natural",
        motion_level=most_common(motion_levels) or "medium",
    )


# ---------------------------------------------------------------------------
# Vision summary generation
# ---------------------------------------------------------------------------

def _generate_vision_summary(
    scene_descriptions: List[SceneDescription],
    visual_tags: VisualTags,
    entities: Any,
) -> str:
    """Generate a concise vision summary of the video."""
    parts: List[str] = []

    # Environment
    if visual_tags.locations:
        parts.append(f"Setting: {', '.join(visual_tags.locations[:3])}")

    # Key objects
    if visual_tags.objects:
        parts.append(f"Visible: {', '.join(visual_tags.objects[:5])}")

    # Actions
    if visual_tags.actions:
        parts.append(f"Actions: {', '.join(visual_tags.actions[:3])}")

    # Entities
    if entities and hasattr(entities, "teams") and entities.teams:
        parts.append(f"Teams: {', '.join(entities.teams[:3])}")
    if entities and hasattr(entities, "people") and entities.people:
        parts.append(f"People: {', '.join(entities.people[:3])}")

    # Mood
    if visual_tags.mood and visual_tags.mood != "neutral":
        parts.append(f"Mood: {visual_tags.mood}")

    return ". ".join(parts) + "." if parts else ""


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def analyze_vision(
    video_path: str,
    config: Optional[VisionConfig] = None,
    duration: float = 0.0,
    fps: float = 0.0,
    scene_boundaries: Optional[List[Any]] = None,
    motion_profile: Optional[Any] = None,
    transcript_text: str = "",
) -> VisionResult:
    """Analyze visual content of a video.

    This is the single public API for the vision package.
    It orchestrates all visual analysis and returns a complete result.

    The caller (understanding engine's analyzer.py) passes pre-computed
    data to avoid redundant decoding.

    Args:
        video_path: Path to the video file.
        config: Vision analysis configuration. Uses env vars if None.
        duration: Video duration (avoids re-probing).
        fps: Video FPS (avoids re-probing).
        scene_boundaries: Pre-computed scene boundaries (reused).
        motion_profile: Pre-computed motion profile (reused).
        transcript_text: Transcript text for entity extraction.

    Returns:
        VisionResult with all visual understanding data.
    """
    import time as time_mod

    config = config or VisionConfig.from_env()
    start_time = time_mod.time()

    print("\n[vision] ───────────────────────────────────────────", flush=True)
    print("[vision] Vision Intelligence Engine", flush=True)
    print(f"[vision] Model: {config.model}", flush=True)
    print("[vision] ───────────────────────────────────────────", flush=True)

    # --- Check cache ---
    from .vision_cache import VisionCache

    cache: Optional[VisionCache] = None
    if config.cache_enabled:
        cache_dir = config.cache_dir or "output/.vision_cache"
        cache = VisionCache(cache_dir=cache_dir)
        config_hash = VisionCache.compute_config_hash({
            "model": config.model,
            "max_keyframes": config.max_keyframes,
            "target_fps": config.target_fps,
        })
        cached = cache.get(video_path, config_hash)
        if cached:
            elapsed = time_mod.time() - start_time
            result = _deserialize_result(cached)
            result.cached = True
            result.analysis_time_seconds = elapsed
            return result

    # --- Load vision model ---
    vision_fn: Optional[Callable] = None
    if config.model != "none":
        print(f"[vision] Loading model: {config.model}...", flush=True)
        vision_fn = _load_vision_model(config)
        if vision_fn:
            print(f"[vision] Model loaded successfully", flush=True)
        else:
            print(f"[vision] Model not available — using heuristics", flush=True)

    # --- Step 1: Frame sampling ---
    print("[vision] Sampling frames...", flush=True)
    from .frame_sampler import FrameSampler, SamplerConfig

    sampler_config = SamplerConfig(
        target_fps=config.target_fps,
        max_frames=config.max_keyframes * 3,
        min_frames=config.min_keyframes,
        downscale_width=config.downscale_width,
    )
    sampler = FrameSampler(sampler_config)
    sampled_frames = sampler.sample(
        video_path,
        duration=duration,
        fps=fps,
        scene_boundaries=scene_boundaries,
        motion_profile=motion_profile,
    )

    if not sampled_frames:
        print("[vision] No frames extracted — skipping vision analysis", flush=True)
        return VisionResult(analysis_time_seconds=time_mod.time() - start_time)

    # --- Step 2: Keyframe selection ---
    print("[vision] Selecting keyframes...", flush=True)
    from .keyframe_selector import KeyframeSelector, KeyframeSelectorConfig

    selector_config = KeyframeSelectorConfig(
        max_keyframes=config.max_keyframes,
        min_keyframes=config.min_keyframes,
    )
    selector = KeyframeSelector(selector_config)
    keyframes = selector.select(sampled_frames)

    if not keyframes:
        print("[vision] No keyframes selected", flush=True)
        return VisionResult(analysis_time_seconds=time_mod.time() - start_time)

    print(f"[vision] Analyzing {len(keyframes)} keyframes...", flush=True)

    # --- Step 3: Scene classification ---
    scene_classifications: List[Any] = []
    if config.scene_classification:
        print("[vision] Classifying scenes...", flush=True)
        from .scene_classifier import SceneClassifier
        classifier = SceneClassifier(vision_fn=vision_fn)
        scene_classifications = classifier.classify_batch(keyframes)

    # --- Step 4: Object detection ---
    frame_objects: List[Any] = []
    if config.object_detection:
        print("[vision] Detecting objects...", flush=True)
        from .object_detector import ObjectDetector
        detector = ObjectDetector(vision_fn=vision_fn)
        frame_objects = detector.detect_batch(keyframes)

    # --- Step 5: Face detection ---
    frame_faces: List[Any] = []
    if config.face_detection:
        print("[vision] Detecting faces...", flush=True)
        from .face_detector import FaceDetector
        face_det = FaceDetector(vision_fn=vision_fn)
        frame_faces = face_det.detect_batch(keyframes)

    # --- Step 6: Scene descriptions ---
    scene_descriptions: List[SceneDescription] = []
    if config.generate_descriptions:
        print("[vision] Generating descriptions...", flush=True)
        scene_descriptions = _generate_scene_descriptions(
            keyframes, scene_classifications, frame_objects, frame_faces, vision_fn
        )

    # --- Step 7: Entity extraction ---
    entity_result = None
    if config.entity_extraction:
        print("[vision] Extracting entities...", flush=True)
        from .entity_detector import EntityDetector
        entity_det = EntityDetector(vision_fn=vision_fn)
        entity_result = entity_det.extract(
            keyframes=keyframes,
            frame_objects=frame_objects,
            transcript_text=transcript_text,
            scene_descriptions=[d.description for d in scene_descriptions],
        )

    # --- Step 8: Event detection ---
    print("[vision] Detecting visual events...", flush=True)
    vision_events = _detect_vision_events(
        keyframes, scene_classifications, frame_objects, frame_faces
    )

    # --- Step 9: Aggregate tags ---
    visual_tags = _aggregate_visual_tags(
        scene_classifications, frame_objects, scene_descriptions
    )

    # --- Step 10: Generate summary ---
    vision_summary = _generate_vision_summary(
        scene_descriptions, visual_tags, entity_result
    )

    # --- Compute confidence ---
    total_conf = 0.0
    conf_count = 0
    for sc in scene_classifications:
        if hasattr(sc, "environment_confidence"):
            total_conf += sc.environment_confidence
            conf_count += 1
    visual_confidence = total_conf / conf_count if conf_count > 0 else 0.3

    elapsed = time_mod.time() - start_time

    result = VisionResult(
        vision_summary=vision_summary,
        visual_confidence=visual_confidence,
        visual_tags=visual_tags,
        scene_descriptions=scene_descriptions,
        keyframe_count=len(keyframes),
        scene_classifications=scene_classifications,
        frame_objects=frame_objects,
        frame_faces=frame_faces,
        entities=entity_result,
        vision_events=vision_events,
        analysis_time_seconds=elapsed,
        cached=False,
    )

    # --- Save to cache ---
    if cache:
        serialized = _serialize_result(result)
        cache.put(
            video_path, config_hash, serialized,
            keyframe_count=len(keyframes),
            event_count=len(vision_events),
            content_type=visual_tags.mood,
            duration=duration,
        )

        # Save thumbnails if enabled
        if config.save_thumbnails:
            for kf in keyframes:
                cache.save_thumbnail(video_path, kf.timestamp, kf.image)

    print(f"[vision] ───────────────────────────────────────────", flush=True)
    print(
        f"[vision] Complete: {len(keyframes)} keyframes, "
        f"{len(vision_events)} events, {elapsed:.1f}s",
        flush=True,
    )
    print(f"[vision] Summary: {vision_summary[:80]}", flush=True)
    print(f"[vision] ───────────────────────────────────────────\n", flush=True)

    return result


# ---------------------------------------------------------------------------
# Serialization helpers (for cache)
# ---------------------------------------------------------------------------

def _serialize_result(result: VisionResult) -> Dict[str, Any]:
    """Serialize VisionResult to a JSON-compatible dict (for caching)."""
    from dataclasses import asdict

    data: Dict[str, Any] = {
        "vision_summary": result.vision_summary,
        "visual_confidence": result.visual_confidence,
        "keyframe_count": result.keyframe_count,
        "analysis_time_seconds": result.analysis_time_seconds,
        "vision_events": result.vision_events,
    }

    # Visual tags
    data["visual_tags"] = asdict(result.visual_tags)

    # Scene descriptions
    data["scene_descriptions"] = [
        {"timestamp": d.timestamp, "description": d.description, "confidence": d.confidence}
        for d in result.scene_descriptions
    ]

    # Entities
    if result.entities and hasattr(result.entities, "entities"):
        data["entities"] = {
            "teams": result.entities.teams,
            "people": result.entities.people,
            "brands": result.entities.brands,
            "locations": result.entities.locations,
            "competitions": result.entities.competitions,
        }

    return data


def _deserialize_result(data: Dict[str, Any]) -> VisionResult:
    """Deserialize a cached dict back to VisionResult."""
    from .entity_detector import EntityExtractionResult

    # Visual tags
    tags_data = data.get("visual_tags", {})
    visual_tags = VisualTags(
        objects=tags_data.get("objects", []),
        actions=tags_data.get("actions", []),
        colors=tags_data.get("colors", []),
        locations=tags_data.get("locations", []),
        mood=tags_data.get("mood", "neutral"),
        camera_types=tags_data.get("camera_types", []),
        weather=tags_data.get("weather", ""),
        lighting=tags_data.get("lighting", "natural"),
        motion_level=tags_data.get("motion_level", "medium"),
    )

    # Scene descriptions
    scene_descriptions = [
        SceneDescription(
            timestamp=d.get("timestamp", 0.0),
            description=d.get("description", ""),
            confidence=d.get("confidence", 0.0),
        )
        for d in data.get("scene_descriptions", [])
    ]

    # Entities
    entities_data = data.get("entities")
    entities = None
    if entities_data:
        entities = EntityExtractionResult(
            teams=entities_data.get("teams", []),
            people=entities_data.get("people", []),
            brands=entities_data.get("brands", []),
            locations=entities_data.get("locations", []),
            competitions=entities_data.get("competitions", []),
        )

    return VisionResult(
        vision_summary=data.get("vision_summary", ""),
        visual_confidence=data.get("visual_confidence", 0.0),
        visual_tags=visual_tags,
        scene_descriptions=scene_descriptions,
        keyframe_count=data.get("keyframe_count", 0),
        entities=entities,
        vision_events=data.get("vision_events", []),
        analysis_time_seconds=data.get("analysis_time_seconds", 0.0),
        cached=True,
    )
