"""Local YouTube download via yt-dlp.

Downloads at maximum available quality (bestvideo+bestaudio) with no
resolution cap. Caches downloads by video ID to avoid redundant fetches.
Supports local file paths and file:// URLs unchanged.

Architecture:
  - Always prefer maximum quality (no resolution limit)
  - Merge with FFmpeg (bestvideo+bestaudio → mp4)
  - Cache downloads by video ID or URL hash
  - Support local files (bare paths, file:// URLs) without modification
"""

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

from ..config import LOCAL_OUTPUT_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _import_ytdlp():
    """Lazy-import yt-dlp so the rest of the package works without it installed."""
    try:
        import yt_dlp  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "yt-dlp is required for --mode local. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e
    return yt_dlp


def _extract_youtube_video_id(source: str) -> Optional[str]:
    """Best-effort extraction of a YouTube video ID from a URL.

    Handles:
      - youtube.com/watch?v=ID
      - youtu.be/ID
      - youtube.com/shorts/ID
      - youtube.com/embed/ID
      - youtube.com/live/ID
    """
    parsed = urlparse(source)
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]

    if host in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.lstrip("/").split("/", 1)[0]
        return video_id or None

    if "youtube.com" in host:
        if parsed.path.startswith("/watch"):
            qs = parse_qs(parsed.query)
            video_id = qs.get("v", [""])[0]
            return video_id or None
        match = re.search(r"/(?:shorts|embed|live)/([^/?#&]+)", parsed.path)
        if match:
            return match.group(1)

    return None


def _resolve_local_path(source: str) -> Optional[str]:
    """Return a local filesystem path if the input already points at one.

    Handles:
      - file:// URLs
      - Bare absolute/relative paths
      - Paths starting with ~ or .

    Returns None if the source is a remote URL (http/https).
    Raises RuntimeError if source looks local but doesn't exist.
    """
    parsed = urlparse(source)

    # file:// scheme
    if parsed.scheme == "file":
        raw_path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raw_path = f"//{parsed.netloc}{raw_path}"
        candidate = Path(raw_path).expanduser()
        if candidate.exists() and candidate.is_file():
            return str(candidate.resolve())
        raise RuntimeError(f"Local file URL does not exist: {source}")

    # http/https URLs are not local
    if parsed.scheme in ("http", "https"):
        return None

    # Bare paths or relative paths
    candidate = Path(source).expanduser()
    if candidate.exists() and candidate.is_file():
        return str(candidate.resolve())

    # If it looks like a path but doesn't exist, raise
    if any(sep in source for sep in (os.sep, "/")) or source.startswith("~") or source.startswith("."):
        raise RuntimeError(f"Local file path does not exist: {source}")

    return None


def _url_hash(url: str) -> str:
    """Produce a short hash for non-YouTube URLs to use as cache key."""
    return hashlib.sha256(url.encode()).hexdigest()[:12]


def _find_cached(out_dir: str, stem: str) -> Optional[str]:
    """Return a cached download path if we already have this video.

    Checks common container extensions. Ignores .part files (incomplete).
    """
    for ext in (".mp4", ".mkv", ".webm", ".mov"):
        candidate = os.path.join(out_dir, f"source_{stem}{ext}")
        if os.path.exists(candidate):
            file_size = os.path.getsize(candidate)
            if file_size > 0:
                return candidate
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _progress_hook(d: dict) -> None:
    """yt-dlp progress hook — prints download progress safely via print().

    This is called by yt-dlp during download. It uses print() which is safe
    regardless of whether stdout is a real TTY, a pipe, or intercepted by
    the web UI's PrintInterceptor.
    """
    status = d.get("status", "")
    if status == "downloading":
        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        downloaded = d.get("downloaded_bytes", 0)
        if total > 0:
            pct = downloaded / total * 100
            speed = d.get("speed")
            speed_str = f" @ {speed / 1024 / 1024:.1f} MB/s" if speed else ""
            print(f"[download] {pct:.0f}%{speed_str}", flush=True)
    elif status == "finished":
        filename = d.get("filename", "")
        print(f"[download] finished: {os.path.basename(filename)}", flush=True)


def download_youtube_local(
    video_url: str,
    fmt: str = "1080",
    out_dir: Optional[str] = None,
) -> str:
    """Download a remote URL at maximum quality or return a local file path unchanged.

    Args:
        video_url: YouTube URL, other supported URL, file:// URL, or local path.
        fmt: Ignored. Kept for backward compatibility. Downloads always at max quality.
        out_dir: Output directory for downloads. Defaults to LOCAL_OUTPUT_DIR.

    Returns:
        Absolute path to the downloaded or local media file.

    Raises:
        RuntimeError: If download fails or output file is not found.
        FileNotFoundError: If a local file reference doesn't exist.
    """
    # Check if it's a local file first
    local_path = _resolve_local_path(video_url)
    if local_path:
        logger.info("Using local file: %s", local_path)
        return local_path

    yt_dlp = _import_ytdlp()
    out_dir = out_dir or LOCAL_OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Determine cache key
    video_id = _extract_youtube_video_id(video_url)
    cache_key = video_id or _url_hash(video_url)

    # Check cache
    cached = _find_cached(out_dir, cache_key)
    if cached:
        file_size_mb = os.path.getsize(cached) / (1024 * 1024)
        logger.info("Reusing cached download: %s (%.1f MB)", cached, file_size_mb)
        print(f"[download] cached: {cached} ({file_size_mb:.1f} MB)", flush=True)
        return cached

    logger.info("Downloading %s → %s/", video_url, out_dir)
    print(f"[download] fetching {video_url} at maximum quality...", flush=True)

    # Always request maximum quality — no resolution limit
    # Priority order:
    #   1. Best mp4 video + best m4a audio (avoids remux)
    #   2. Best video (any) + best audio (any) — FFmpeg will merge
    #   3. Best single file with both streams
    format_selector = (
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
        "bestvideo+bestaudio/"
        "best[ext=mp4]/"
        "best"
    )

    output_template = os.path.join(out_dir, f"source_{cache_key}.%(ext)s")

    ydl_opts: dict = {
        "format": format_selector,
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "postprocessor_args": {
            # High-quality merge: copy video, transcode audio to AAC 192k
            "merger": ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"],
        },
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "prefer_ffmpeg": True,
        # Retry on transient network errors
        "retries": 5,
        "fragment_retries": 5,
        # Progress via hook (safe — doesn't touch stdout/stderr streams)
        "progress_hooks": [_progress_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
        if info is None:
            raise RuntimeError(f"yt-dlp returned no info for: {video_url}")

        path = ydl.prepare_filename(info)

        # merge_output_format may change the extension after merge
        if not os.path.exists(path):
            stem, _ = os.path.splitext(path)
            for ext in (".mp4", ".mkv", ".webm", ".mov"):
                if os.path.exists(stem + ext):
                    path = stem + ext
                    break

    if not os.path.exists(path):
        raise RuntimeError(f"Download completed but output file not found: {path}")

    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info("Download complete: %s (%.1f MB)", path, file_size_mb)
    print(f"[download] complete: {path} ({file_size_mb:.1f} MB)", flush=True)

    # Log video quality info
    vcodec = info.get("vcodec", "unknown")
    acodec = info.get("acodec", "unknown")
    width = info.get("width", "?")
    height = info.get("height", "?")
    fps = info.get("fps", "?")
    print(f"[download] quality: {width}x{height} @ {fps}fps, video={vcodec}, audio={acodec}", flush=True)

    return path
