"""Settings persistence for the Web UI."""

import json
import os
from pathlib import Path
from typing import Dict

CONFIG_DIR = Path.home() / ".config" / "ai-shorts"
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULTS: Dict = {
    "num_clips": 3,
    "aspect_ratio": "9:16",
    "whisper_model": "base",
    "device": "auto",
    "style": "balanced",
    "output_dir": "output",
    "last_url": "",
}


def load_settings() -> Dict:
    """Load settings from disk, falling back to defaults."""
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text())
            merged = {**DEFAULTS, **data}
            return merged
        except (json.JSONDecodeError, OSError):
            pass
    return DEFAULTS.copy()


def save_settings(data: Dict) -> None:
    """Persist settings to ~/.config/ai-shorts/config.json."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    current = load_settings()
    current.update(data)
    CONFIG_FILE.write_text(json.dumps(current, indent=2))
