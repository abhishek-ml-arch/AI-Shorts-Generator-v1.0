"""Audio energy analysis for intelligent highlight scoring.

Extracts per-second audio features from a video file using FFmpeg:
  - RMS energy (overall volume)
  - Peak energy (loudness spikes)
  - Energy slope (rate of change — excitement buildup)
  - Spectral centroid approximation (crowd noise vs speech)

These signals help distinguish high-energy moments (goals, reactions,
celebrations) from low-energy segments (silence, filler).
"""

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Analysis window size
WINDOW_SECONDS: float = 1.0
HOP_SECONDS: float = 0.5  # 50% overlap for smooth curves


@dataclass
class AudioFrame:
    """Audio energy measurement for a single time window."""
    time: float       # Center time of the window
    rms: float        # Root mean square energy [0.0, 1.0]
    peak: float       # Peak amplitude [0.0, 1.0]
    slope: float      # Energy rate of change (positive = getting louder)
    is_speech: bool   # Whether this window likely contains speech
    is_music: bool    # Whether this window likely contains music
    is_crowd: bool    # Whether this window likely contains crowd noise


@dataclass
class AudioEnergyProfile:
    """Complete audio energy analysis of a video."""
    frames: List[AudioFrame] = field(default_factory=list)
    duration: float = 0.0
    mean_rms: float = 0.0
    peak_rms: float = 0.0
    silence_ratio: float = 0.0  # Fraction of time that is silent

    def get_energy_at(self, time: float) -> float:
        """Get interpolated RMS energy at a specific time."""
        if not self.frames:
            return 0.0
        # Find nearest frame
        for frame in self.frames:
            if frame.time >= time:
                return frame.rms
        return self.frames[-1].rms if self.frames else 0.0

    def get_energy_in_range(self, start: float, end: float) -> float:
        """Get average RMS energy in a time range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return sum(f.rms for f in relevant) / len(relevant)

    def get_peak_in_range(self, start: float, end: float) -> float:
        """Get maximum RMS energy in a time range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return max(f.rms for f in relevant)

    def get_crowd_intensity(self, start: float, end: float) -> float:
        """Get ratio of frames with crowd noise in a range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return sum(1 for f in relevant if f.is_crowd) / len(relevant)

    def get_energy_slope_in_range(self, start: float, end: float) -> float:
        """Get average energy slope (excitement buildup) in a range."""
        if not self.frames:
            return 0.0
        relevant = [f for f in self.frames if start <= f.time <= end]
        if not relevant:
            return 0.0
        return sum(f.slope for f in relevant) / len(relevant)


def _extract_audio_raw(video_path: str) -> Optional[np.ndarray]:
    """Extract raw audio samples from video using FFmpeg.

    Returns mono float32 numpy array at 16kHz, or None on failure.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", video_path,
        "-vn",  # No video
        "-ac", "1",  # Mono
        "-ar", "16000",  # 16kHz sample rate
        "-f", "f32le",  # Raw 32-bit float little-endian
        "-",  # Output to stdout
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, timeout=120,
        )
        if result.returncode != 0:
            logger.warning("FFmpeg audio extraction failed")
            return None

        samples = np.frombuffer(result.stdout, dtype=np.float32)
        if len(samples) == 0:
            return None
        return samples
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
        logger.warning("Audio extraction failed: %s", e)
        return None


def _compute_spectral_features(
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> Tuple[float, bool, bool, bool]:
    """Compute basic spectral features for a window of audio.

    Returns (spectral_centroid_norm, is_speech, is_music, is_crowd).

    Heuristics:
    - Speech: moderate energy, centroid in 300-3000 Hz range
    - Music: sustained energy, broad spectrum
    - Crowd: high energy, high-frequency content, broadband noise
    """
    if len(samples) < 256:
        return 0.0, False, False, False

    # Simple FFT-based spectral centroid
    fft = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)

    # Avoid division by zero
    total_energy = np.sum(fft)
    if total_energy < 1e-10:
        return 0.0, False, False, False

    centroid = np.sum(freqs * fft) / total_energy
    centroid_norm = min(1.0, centroid / 4000.0)  # Normalize to [0, 1]

    rms = float(np.sqrt(np.mean(samples ** 2)))

    # Heuristic classification
    is_speech = 0.05 < rms < 0.4 and 200 < centroid < 3500
    is_music = rms > 0.02 and centroid > 500 and centroid < 6000

    # Crowd noise: high energy + high centroid + broad spectrum
    spectral_std = float(np.sqrt(
        np.sum(fft * (freqs - centroid) ** 2) / total_energy
    ))
    is_crowd = rms > 0.15 and centroid > 1500 and spectral_std > 1500

    return centroid_norm, is_speech, is_music, is_crowd


def analyze_audio_energy(video_path: str) -> AudioEnergyProfile:
    """Analyze audio energy profile of a video.

    Extracts per-second RMS, peak, slope, and spectral features.
    Returns an AudioEnergyProfile with per-frame measurements.

    Args:
        video_path: Path to the video file.

    Returns:
        AudioEnergyProfile with energy measurements.
    """
    print("[audio] Analyzing audio energy...", flush=True)

    samples = _extract_audio_raw(video_path)
    if samples is None or len(samples) == 0:
        logger.warning("No audio data extracted — returning empty profile")
        return AudioEnergyProfile()

    sample_rate = 16000
    duration = len(samples) / sample_rate
    window_samples = int(WINDOW_SECONDS * sample_rate)
    hop_samples = int(HOP_SECONDS * sample_rate)

    frames: List[AudioFrame] = []
    prev_rms = 0.0

    pos = 0
    while pos + window_samples <= len(samples):
        window = samples[pos:pos + window_samples]
        time = (pos + window_samples / 2) / sample_rate

        # RMS energy
        rms = float(np.sqrt(np.mean(window ** 2)))
        # Peak
        peak = float(np.max(np.abs(window)))
        # Slope (rate of change from previous window)
        slope = (rms - prev_rms) / HOP_SECONDS

        # Spectral features
        _, is_speech, is_music, is_crowd = _compute_spectral_features(
            window, sample_rate
        )

        frames.append(AudioFrame(
            time=time,
            rms=rms,
            peak=peak,
            slope=slope,
            is_speech=is_speech,
            is_music=is_music,
            is_crowd=is_crowd,
        ))

        prev_rms = rms
        pos += hop_samples

    # Compute summary stats
    if frames:
        rms_values = [f.rms for f in frames]
        mean_rms = float(np.mean(rms_values))
        peak_rms = float(np.max(rms_values))
        silence_threshold = mean_rms * 0.1
        silence_ratio = sum(1 for f in frames if f.rms < silence_threshold) / len(frames)
    else:
        mean_rms = 0.0
        peak_rms = 0.0
        silence_ratio = 1.0

    profile = AudioEnergyProfile(
        frames=frames,
        duration=duration,
        mean_rms=mean_rms,
        peak_rms=peak_rms,
        silence_ratio=silence_ratio,
    )

    print(
        f"[audio] Analyzed {duration:.0f}s: "
        f"mean_rms={mean_rms:.3f} peak={peak_rms:.3f} "
        f"silence={silence_ratio:.0%} frames={len(frames)}",
        flush=True,
    )

    return profile
