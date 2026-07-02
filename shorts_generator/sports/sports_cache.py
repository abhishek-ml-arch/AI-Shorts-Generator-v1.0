"""Sports Cache — caches sports analysis results.

Since sports analysis reasons purely from existing outputs (no frame
decoding), it's fast. But caching still helps for repeated queries
on the same video.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class SportsCache:
    """Persistent cache for sports analysis results.

    Usage:
        cache = SportsCache()
        cached = cache.get(video_path)
        if cached:
            return cached
        # ... run analysis ...
        cache.put(video_path, results)
    """

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self._cache_dir = Path(cache_dir or "output/.sports_cache")
        self._results_dir = self._cache_dir / "results"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._results_dir.mkdir(exist_ok=True)

    def get(self, video_path: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached sports analysis."""
        video_hash = self._hash(video_path)
        if not video_hash:
            return None
        result_path = self._results_dir / f"{video_hash}.json"
        if not result_path.exists():
            return None
        try:
            with open(result_path, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def put(self, video_path: str, results: Dict[str, Any]) -> None:
        """Store sports analysis results."""
        video_hash = self._hash(video_path)
        if not video_hash:
            return
        result_path = self._results_dir / f"{video_hash}.json"
        try:
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
        except Exception as e:
            logger.warning("Sports cache write failed: %s", e)

    def clear(self) -> None:
        """Clear entire cache."""
        for f in self._results_dir.glob("*.json"):
            f.unlink(missing_ok=True)

    @staticmethod
    def _hash(video_path: str) -> Optional[str]:
        path = Path(video_path)
        if not path.exists():
            return None
        try:
            hasher = hashlib.sha256()
            hasher.update(str(path.stat().st_size).encode())
            hasher.update(path.name.encode())
            return hasher.hexdigest()[:16]
        except Exception:
            return None
