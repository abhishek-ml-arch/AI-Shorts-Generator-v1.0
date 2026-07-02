"""Vision Cache — avoids redundant expensive vision analysis.

Caches all vision analysis results so that:
    - The same video is never analyzed twice
    - Results persist across runs (SQLite + JSON)
    - Thumbnail previews are stored for debugging
    - Cache invalidation uses file hash + config hash

Storage:
    - SQLite database for metadata and lookups
    - JSON files for full analysis results
    - JPEG thumbnails for keyframe previews
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = ".vision_cache"


class VisionCache:
    """Persistent cache for vision analysis results.

    Structure:
        cache_dir/
            vision_cache.db          (SQLite index)
            results/
                {video_hash}.json    (full analysis results)
            thumbnails/
                {video_hash}_{ts}.jpg  (keyframe thumbnails)

    Usage:
        cache = VisionCache(cache_dir="output/.vision_cache")
        cached = cache.get(video_path, config_hash)
        if cached:
            return cached
        # ... run analysis ...
        cache.put(video_path, config_hash, results)
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self._cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self._results_dir = self._cache_dir / "results"
        self._thumbnails_dir = self._cache_dir / "thumbnails"
        self._db_path = self._cache_dir / "vision_cache.db"
        self._conn: Optional[sqlite3.Connection] = None

        self._ensure_dirs()
        self._init_db()

    def _ensure_dirs(self) -> None:
        """Create cache directories if they don't exist."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._results_dir.mkdir(exist_ok=True)
        self._thumbnails_dir.mkdir(exist_ok=True)

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        try:
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    video_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    duration REAL DEFAULT 0,
                    keyframe_count INTEGER DEFAULT 0,
                    event_count INTEGER DEFAULT 0,
                    content_type TEXT DEFAULT '',
                    PRIMARY KEY (video_hash, config_hash)
                )
            """)
            self._conn.commit()
        except Exception as e:
            logger.warning("Vision cache DB init failed: %s", e)
            self._conn = None

    def get(
        self, video_path: str, config_hash: str = ""
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached vision analysis results.

        Args:
            video_path: Path to the video file.
            config_hash: Hash of the analysis configuration.

        Returns:
            Cached results dict, or None if not found/expired.
        """
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return None

        result_path = self._results_dir / f"{video_hash}.json"
        if not result_path.exists():
            return None

        # Check DB entry exists with matching config
        if self._conn is not None:
            try:
                cursor = self._conn.execute(
                    "SELECT created_at FROM cache_entries "
                    "WHERE video_hash = ? AND config_hash = ?",
                    (video_hash, config_hash),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
            except Exception:
                pass

        # Load results
        try:
            with open(result_path, "r") as f:
                data = json.load(f)
            logger.info("Vision cache HIT for %s", video_path)
            print(f"[vision/cache] Cache HIT: {video_path}", flush=True)
            return data
        except Exception as e:
            logger.warning("Cache read failed: %s", e)
            return None

    def put(
        self,
        video_path: str,
        config_hash: str,
        results: Dict[str, Any],
        keyframe_count: int = 0,
        event_count: int = 0,
        content_type: str = "",
        duration: float = 0.0,
    ) -> None:
        """Store vision analysis results in cache.

        Args:
            video_path: Path to the video file.
            config_hash: Hash of the analysis configuration.
            results: Full analysis results to cache.
            keyframe_count: Number of keyframes analyzed.
            event_count: Number of events detected.
            content_type: Detected content type.
            duration: Video duration.
        """
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return

        # Write results JSON
        result_path = self._results_dir / f"{video_hash}.json"
        try:
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
        except Exception as e:
            logger.warning("Cache write failed: %s", e)
            return

        # Update DB
        if self._conn is not None:
            try:
                self._conn.execute(
                    """INSERT OR REPLACE INTO cache_entries
                    (video_hash, config_hash, video_path, created_at,
                     duration, keyframe_count, event_count, content_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        video_hash, config_hash, video_path,
                        time.time(), duration, keyframe_count,
                        event_count, content_type,
                    ),
                )
                self._conn.commit()
            except Exception as e:
                logger.warning("Cache DB update failed: %s", e)

        logger.info("Vision cache PUT for %s (%d keyframes)", video_path, keyframe_count)
        print(f"[vision/cache] Cached: {video_path} ({keyframe_count} keyframes)", flush=True)

    def save_thumbnail(
        self,
        video_path: str,
        timestamp: float,
        image: Any,
    ) -> Optional[str]:
        """Save a keyframe thumbnail for debugging.

        Args:
            video_path: Path to source video.
            timestamp: Timestamp of the keyframe.
            image: numpy array (BGR format).

        Returns:
            Path to saved thumbnail, or None on failure.
        """
        try:
            import cv2

            video_hash = self._compute_video_hash(video_path)
            if not video_hash:
                return None

            filename = f"{video_hash}_{timestamp:.1f}.jpg"
            thumb_path = self._thumbnails_dir / filename

            # Resize to thumbnail
            h, w = image.shape[:2]
            scale = 160 / w if w > 160 else 1.0
            if scale < 1.0:
                thumb = cv2.resize(image, None, fx=scale, fy=scale)
            else:
                thumb = image

            cv2.imwrite(str(thumb_path), thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
            return str(thumb_path)
        except Exception:
            return None

    def invalidate(self, video_path: str) -> None:
        """Invalidate cache for a specific video.

        Args:
            video_path: Path to the video file.
        """
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return

        # Remove results file
        result_path = self._results_dir / f"{video_hash}.json"
        if result_path.exists():
            result_path.unlink()

        # Remove DB entry
        if self._conn is not None:
            try:
                self._conn.execute(
                    "DELETE FROM cache_entries WHERE video_hash = ?",
                    (video_hash,),
                )
                self._conn.commit()
            except Exception:
                pass

        # Remove thumbnails
        for thumb in self._thumbnails_dir.glob(f"{video_hash}_*"):
            thumb.unlink(missing_ok=True)

        logger.info("Cache invalidated for %s", video_path)

    def clear(self) -> None:
        """Clear entire cache."""
        import shutil

        if self._conn is not None:
            try:
                self._conn.execute("DELETE FROM cache_entries")
                self._conn.commit()
            except Exception:
                pass

        # Remove all result files
        for f in self._results_dir.glob("*.json"):
            f.unlink(missing_ok=True)
        for f in self._thumbnails_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)

        logger.info("Vision cache cleared")

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dict with entry_count, total_size_mb, oldest_entry, etc.
        """
        entry_count = 0
        total_size = 0

        for f in self._results_dir.glob("*.json"):
            entry_count += 1
            total_size += f.stat().st_size

        return {
            "entry_count": entry_count,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self._cache_dir),
            "thumbnail_count": len(list(self._thumbnails_dir.glob("*.jpg"))),
        }

    @staticmethod
    def _compute_video_hash(video_path: str) -> Optional[str]:
        """Compute a hash for video identification.

        Uses file path + file size + first 64KB for fast hashing.
        Full content hashing would be too slow for large videos.
        """
        path = Path(video_path)
        if not path.exists():
            return None

        try:
            stat = path.stat()
            hasher = hashlib.sha256()
            hasher.update(str(stat.st_size).encode())
            hasher.update(path.name.encode())

            # Read first 64KB for content fingerprint
            with open(path, "rb") as f:
                hasher.update(f.read(65536))

            return hasher.hexdigest()[:16]
        except Exception:
            return None

    @staticmethod
    def compute_config_hash(config: Dict[str, Any]) -> str:
        """Compute hash of analysis configuration for cache key.

        Args:
            config: Configuration dict.

        Returns:
            Short hash string.
        """
        config_str = json.dumps(config, sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __del__(self) -> None:
        self.close()
