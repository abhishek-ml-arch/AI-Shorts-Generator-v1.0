"""OCR Cache — avoids redundant expensive OCR operations.

Caches OCR results so that:
    - Only changed frames are re-OCR'd
    - Results persist across runs (SQLite + JSON)
    - Video hash + config hash form the cache key
    - Text tracking reduces OCR calls to minimum

Storage:
    - SQLite database for metadata and lookups
    - JSON files for full OCR results
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = ".ocr_cache"


class OCRCache:
    """Persistent cache for OCR analysis results.

    Structure:
        cache_dir/
            ocr_cache.db         (SQLite index)
            results/
                {video_hash}.json  (full OCR results)

    Usage:
        cache = OCRCache(cache_dir="output/.ocr_cache")
        cached = cache.get(video_path, config_hash)
        if cached:
            return cached
        # ... run OCR ...
        cache.put(video_path, config_hash, results)
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self._cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self._results_dir = self._cache_dir / "results"
        self._db_path = self._cache_dir / "ocr_cache.db"
        self._conn: Optional[sqlite3.Connection] = None

        self._ensure_dirs()
        self._init_db()

    def _ensure_dirs(self) -> None:
        """Create cache directories."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._results_dir.mkdir(exist_ok=True)

    def _init_db(self) -> None:
        """Initialize SQLite database."""
        try:
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS ocr_entries (
                    video_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    duration REAL DEFAULT 0,
                    frame_count INTEGER DEFAULT 0,
                    text_region_count INTEGER DEFAULT 0,
                    has_scoreboard INTEGER DEFAULT 0,
                    PRIMARY KEY (video_hash, config_hash)
                )
            """)
            self._conn.commit()
        except Exception as e:
            logger.warning("OCR cache DB init failed: %s", e)
            self._conn = None

    def get(self, video_path: str, config_hash: str = "") -> Optional[Dict[str, Any]]:
        """Retrieve cached OCR results.

        Args:
            video_path: Path to the video file.
            config_hash: Hash of the OCR configuration.

        Returns:
            Cached results dict, or None if not found.
        """
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return None

        result_path = self._results_dir / f"{video_hash}.json"
        if not result_path.exists():
            return None

        # Verify DB entry
        if self._conn is not None:
            try:
                cursor = self._conn.execute(
                    "SELECT created_at FROM ocr_entries "
                    "WHERE video_hash = ? AND config_hash = ?",
                    (video_hash, config_hash),
                )
                if cursor.fetchone() is None:
                    return None
            except Exception:
                pass

        try:
            with open(result_path, "r") as f:
                data = json.load(f)
            print(f"[ocr/cache] Cache HIT: {video_path}", flush=True)
            return data
        except Exception as e:
            logger.warning("OCR cache read failed: %s", e)
            return None

    def put(
        self,
        video_path: str,
        config_hash: str,
        results: Dict[str, Any],
        frame_count: int = 0,
        text_region_count: int = 0,
        has_scoreboard: bool = False,
        duration: float = 0.0,
    ) -> None:
        """Store OCR results in cache.

        Args:
            video_path: Path to the video file.
            config_hash: Hash of the OCR configuration.
            results: Full OCR results to cache.
            frame_count: Number of frames OCR'd.
            text_region_count: Total text regions found.
            has_scoreboard: Whether a scoreboard was detected.
            duration: Video duration.
        """
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return

        result_path = self._results_dir / f"{video_hash}.json"
        try:
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
        except Exception as e:
            logger.warning("OCR cache write failed: %s", e)
            return

        if self._conn is not None:
            try:
                self._conn.execute(
                    """INSERT OR REPLACE INTO ocr_entries
                    (video_hash, config_hash, video_path, created_at,
                     duration, frame_count, text_region_count, has_scoreboard)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        video_hash, config_hash, video_path,
                        time.time(), duration, frame_count,
                        text_region_count, int(has_scoreboard),
                    ),
                )
                self._conn.commit()
            except Exception as e:
                logger.warning("OCR cache DB update failed: %s", e)

        print(f"[ocr/cache] Cached: {video_path} ({frame_count} frames)", flush=True)

    def invalidate(self, video_path: str) -> None:
        """Invalidate cache for a specific video."""
        video_hash = self._compute_video_hash(video_path)
        if not video_hash:
            return

        result_path = self._results_dir / f"{video_hash}.json"
        if result_path.exists():
            result_path.unlink()

        if self._conn is not None:
            try:
                self._conn.execute(
                    "DELETE FROM ocr_entries WHERE video_hash = ?",
                    (video_hash,),
                )
                self._conn.commit()
            except Exception:
                pass

    def clear(self) -> None:
        """Clear entire cache."""
        if self._conn is not None:
            try:
                self._conn.execute("DELETE FROM ocr_entries")
                self._conn.commit()
            except Exception:
                pass
        for f in self._results_dir.glob("*.json"):
            f.unlink(missing_ok=True)

    @staticmethod
    def _compute_video_hash(video_path: str) -> Optional[str]:
        """Compute a hash for video identification."""
        path = Path(video_path)
        if not path.exists():
            return None
        try:
            stat = path.stat()
            hasher = hashlib.sha256()
            hasher.update(str(stat.st_size).encode())
            hasher.update(path.name.encode())
            with open(path, "rb") as f:
                hasher.update(f.read(65536))
            return hasher.hexdigest()[:16]
        except Exception:
            return None

    @staticmethod
    def compute_config_hash(config: Dict[str, Any]) -> str:
        """Compute hash of OCR configuration."""
        config_str = json.dumps(config, sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __del__(self) -> None:
        self.close()
