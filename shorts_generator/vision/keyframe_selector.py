"""Keyframe Selector — picks the most informative frames from a sample set.

Instead of analyzing every sampled frame (expensive), the selector ranks
frames by visual informativeness and selects only the best ones for
full vision model analysis.

Selection criteria:
    - Scene changes (first frame of new scene)
    - Motion peaks (action moments)
    - Visual diversity (avoid redundant similar frames)
    - Object presence changes
    - Face appearances
    - Text/overlay appearances
    - Camera angle changes
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .frame_sampler import SampledFrame

logger = logging.getLogger(__name__)


@dataclass
class Keyframe:
    """A selected keyframe deemed most informative for vision analysis."""
    timestamp: float
    frame_index: int
    image: np.ndarray
    score: float = 0.0  # Selection score [0.0, 1.0]
    reason: str = ""  # Why this frame was selected
    is_scene_start: bool = False
    has_faces: bool = False
    has_text: bool = False
    has_motion: bool = False
    visual_hash: str = ""  # Perceptual hash for dedup

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


@dataclass
class KeyframeSelectorConfig:
    """Configuration for keyframe selection."""
    max_keyframes: int = 30  # Max keyframes to select
    min_keyframes: int = 5  # Minimum keyframes
    diversity_threshold: float = 0.15  # Min visual difference between keyframes
    face_bonus: float = 0.2  # Score bonus for frames with faces
    text_bonus: float = 0.15  # Score bonus for frames with text
    motion_bonus: float = 0.1  # Score bonus for high-motion frames


class KeyframeSelector:
    """Selects the most informative frames for full vision analysis.

    Uses lightweight heuristics (histogram comparison, edge detection)
    to rank frames before sending them to expensive vision models.

    Usage:
        selector = KeyframeSelector(config)
        keyframes = selector.select(sampled_frames)
    """

    def __init__(self, config: Optional[KeyframeSelectorConfig] = None) -> None:
        self._config = config or KeyframeSelectorConfig()

    @property
    def config(self) -> KeyframeSelectorConfig:
        return self._config

    def select(self, frames: List[SampledFrame]) -> List[Keyframe]:
        """Select the most informative keyframes from sampled frames.

        Args:
            frames: List of SampledFrame objects from the FrameSampler.

        Returns:
            List of Keyframe objects sorted by timestamp.
        """
        if not frames:
            return []

        # Score each frame
        scored = self._score_frames(frames)

        # Select diverse subset
        selected = self._select_diverse(scored)

        # Ensure minimum
        if len(selected) < self._config.min_keyframes and len(scored) > len(selected):
            # Fill with highest scoring remaining frames
            remaining = [f for f in scored if f not in selected]
            remaining.sort(key=lambda x: x.score, reverse=True)
            needed = self._config.min_keyframes - len(selected)
            selected.extend(remaining[:needed])

        # Sort by timestamp
        selected.sort(key=lambda x: x.timestamp)

        print(
            f"[vision/keyframes] Selected {len(selected)} keyframes "
            f"from {len(frames)} candidates",
            flush=True,
        )

        return selected

    def _score_frames(self, frames: List[SampledFrame]) -> List[Keyframe]:
        """Score each frame based on informativeness heuristics."""
        import cv2

        keyframes: List[Keyframe] = []
        prev_hist: Optional[np.ndarray] = None

        for i, frame in enumerate(frames):
            score = frame.importance
            reasons: List[str] = []

            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)

            # Compute color histogram for diversity measurement
            hist = cv2.calcHist(
                [frame.image], [0, 1, 2], None,
                [8, 8, 8], [0, 256, 0, 256, 0, 256]
            )
            hist = cv2.normalize(hist, hist).flatten()

            # Scene change detection (histogram difference from previous)
            is_scene_start = False
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.5:
                    score += 0.3
                    is_scene_start = True
                    reasons.append("scene_change")
                elif diff > 0.3:
                    score += 0.1
                    reasons.append("visual_shift")

            # Edge density (text/detail indicator)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = float(np.count_nonzero(edges)) / edges.size
            has_text = edge_density > 0.15
            if has_text:
                score += self._config.text_bonus
                reasons.append("high_detail")

            # Face detection (lightweight cascade)
            has_faces = self._detect_faces_fast(gray)
            if has_faces:
                score += self._config.face_bonus
                reasons.append("faces")

            # Motion (from sampler strategy)
            has_motion = frame.strategy in ("motion_peak", "highlight")
            if has_motion:
                score += self._config.motion_bonus
                reasons.append("motion")

            # Visual complexity (std of pixel values)
            complexity = float(np.std(gray)) / 128.0
            score += complexity * 0.1

            # Compute perceptual hash for dedup
            visual_hash = self._compute_phash(gray)

            keyframes.append(Keyframe(
                timestamp=frame.timestamp,
                frame_index=frame.frame_index,
                image=frame.image,
                score=min(1.0, score),
                reason=",".join(reasons) if reasons else "baseline",
                is_scene_start=is_scene_start,
                has_faces=has_faces,
                has_text=has_text,
                has_motion=has_motion,
                visual_hash=visual_hash,
            ))

            prev_hist = hist

        return keyframes

    def _select_diverse(self, keyframes: List[Keyframe]) -> List[Keyframe]:
        """Select a diverse subset avoiding visually redundant frames."""
        if not keyframes:
            return []

        # Sort by score descending
        sorted_kf = sorted(keyframes, key=lambda x: x.score, reverse=True)
        selected: List[Keyframe] = []
        selected_hashes: List[str] = []

        for kf in sorted_kf:
            if len(selected) >= self._config.max_keyframes:
                break

            # Check diversity against already selected
            if self._is_too_similar(kf, selected_hashes):
                continue

            selected.append(kf)
            selected_hashes.append(kf.visual_hash)

        return selected

    def _is_too_similar(self, kf: Keyframe, existing_hashes: List[str]) -> bool:
        """Check if a keyframe is too similar to already selected ones."""
        if not existing_hashes:
            return False

        for existing_hash in existing_hashes:
            distance = self._hamming_distance(kf.visual_hash, existing_hash)
            # phash is 64 bits, normalize distance
            similarity = 1.0 - (distance / 64.0)
            if similarity > (1.0 - self._config.diversity_threshold):
                return True

        return False

    @staticmethod
    def _detect_faces_fast(gray: np.ndarray) -> bool:
        """Lightweight face detection using Haar cascade.

        Returns True if at least one face is found. This is a quick
        pre-filter — full face detection happens in face_detector.py.
        """
        import cv2

        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=3, minSize=(30, 30)
            )
            return len(faces) > 0
        except Exception:
            return False

    @staticmethod
    def _compute_phash(gray: np.ndarray) -> str:
        """Compute a perceptual hash for frame deduplication.

        Uses a simple DCT-based approach (8x8 block).
        """
        import cv2

        # Resize to 32x32
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        # Apply DCT
        dct = np.float32(resized)
        dct_result = cv2.dct(dct)
        # Use top-left 8x8 block
        low_freq = dct_result[:8, :8]
        # Median threshold
        median = np.median(low_freq)
        bits = (low_freq > median).flatten()
        # Convert to hex string
        hash_int = 0
        for bit in bits:
            hash_int = (hash_int << 1) | int(bit)
        return f"{hash_int:016x}"

    @staticmethod
    def _hamming_distance(hash1: str, hash2: str) -> int:
        """Compute Hamming distance between two hex hash strings."""
        try:
            val1 = int(hash1, 16)
            val2 = int(hash2, 16)
            xor = val1 ^ val2
            return bin(xor).count("1")
        except (ValueError, TypeError):
            return 64  # Max distance if hashes are invalid
