# AI YouTube Shorts Generator v1.0

**Production-quality offline AI Shorts generator.** Drop in any YouTube URL or local video file, get back professional-quality vertical shorts with face-tracked reframing — comparable to Opus Clip, Vidyo.ai, Klap, and Captions AI.

Everything runs locally except the LLM call (OpenRouter / OpenAI / Gemini).

## Features

- **Multi-modal analysis**: Scene detection + audio energy + motion estimation inform highlight selection
- **Content-aware editing**: 11 specialized editing prompts (sports, podcast, interview, tutorial, comedy, gaming, travel, cooking, news, motivation, other)
- **Weighted multi-signal scoring**: LLM confidence × audio energy × motion × scene quality × speech intensity × duration × context × ending quality
- **Intelligent boundary refinement**: Pre-roll, post-roll, celebration/replay detection, speech-safe cuts, overlap merging
- **Professional reframing**: 4-pass face-tracked crop with MediaPipe + smoothed camera path + FFmpeg render
- **GPU acceleration**: Automatic NVENC detection — h264_nvenc if available, libx264 fallback
- **Maximum quality**: CRF 17, 10M bitrate, Lanczos scaling, AAC 192k, 1080×1920 output from 4K sources
- **No resolution cap**: Downloads at maximum available quality via yt-dlp
- **Caching**: Downloads and transcriptions are cached to avoid redundant work

## Requirements

- Python 3.11+
- FFmpeg (with ffprobe) on PATH
- An LLM API key (OpenRouter recommended — supports free models)
- For GPU encoding: NVIDIA GPU with NVENC support (optional, CPU works fine)
- For GPU Whisper: CUDA + torch (optional, CPU int8 works fine)

## Installation

```bash
git clone https://github.com/SamurAIGPT/AI-Youtube-Shorts-Generator.git
cd AI-Youtube-Shorts-Generator

python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

pip install -r requirements-local.txt
```

## Configuration

Create a `.env` file (or copy `.env.example`):

```bash
# LLM provider (openai-compatible endpoint)
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=your_openrouter_key_here
OPENAI_MODEL=openai/gpt-4o-mini

# Whisper (local transcription)
LOCAL_WHISPER_MODEL=base       # tiny/base/small/medium/large-v3
LOCAL_WHISPER_DEVICE=auto      # auto/cpu/cuda

# Output
LOCAL_OUTPUT_DIR=output
```

### OpenRouter Setup (recommended)

1. Get a free API key at https://openrouter.ai
2. Set `OPENAI_BASE_URL=https://openrouter.ai/api/v1`
3. Set `OPENAI_API_KEY=sk-or-v1-...`
4. Choose a model: `openai/gpt-4o-mini` (cheap) or `openai/gpt-4o` (best)

### GPU Setup (optional)

For NVENC video encoding:
- Install NVIDIA drivers (510+)
- FFmpeg must be compiled with `--enable-nvenc` (default on most distributions)
- Detection is automatic — no configuration needed

For CUDA Whisper:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
Set `LOCAL_WHISPER_DEVICE=cuda` or leave as `auto`.

## Usage

### From a YouTube URL

```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --mode local
```

### From a local file

```bash
python main.py "/path/to/video.mp4" --mode local
```

### With options

```bash
python main.py "https://youtu.be/VIDEO_ID" \
    --mode local \
    --num-clips 5 \
    --aspect-ratio 9:16 \
    --language en \
    --output-json result.json
```

### Python API

```python
from shorts_generator import generate_shorts

result = generate_shorts(
    "https://www.youtube.com/watch?v=VIDEO_ID",
    num_clips=3,
    aspect_ratio="9:16",
    mode="local",
)

for short in result["shorts"]:
    print(f"{short['score']} — {short['title']}")
    print(f"  {short['clip_url']}")
```

### CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `local` | `local` (offline) or `api` (MuAPI cloud) |
| `--num-clips` | `3` | Number of shorts to generate |
| `--aspect-ratio` | `9:16` | Output aspect ratio |
| `--language` | auto | Force Whisper language (e.g., `en`) |
| `--format` | `720` | Ignored in local mode (always max quality) |
| `--output-json` | — | Write full result JSON to file |

## Architecture

```
Video
 │
 ├─→ Download (yt-dlp, max quality, cached)
 │
 ├─→ Transcription (faster-whisper, GPU/CPU, cached as .srt)
 │
 ├─→ Multi-modal Analysis
 │     ├─ Scene Detection (PySceneDetect / FFmpeg fallback)
 │     ├─ Audio Energy (RMS, peaks, crowd, speech, music)
 │     └─ Motion Estimation (frame diff, camera pan detection)
 │
 ├─→ Content Classification (LLM → 11 categories)
 │
 ├─→ LLM Highlight Selection (specialized per-genre prompt)
 │
 ├─→ Multi-signal Weighted Scoring (8 signals × genre weights)
 │
 ├─→ Highlight Refiner
 │     ├─ Pre-roll (3–5s)
 │     ├─ Post-roll (5–8s)
 │     ├─ Celebration detection
 │     ├─ Replay detection
 │     ├─ Speech-safe cuts
 │     ├─ Overlap merging
 │     └─ Duration enforcement (25–45s)
 │
 └─→ Clipper (4-pass)
       ├─ Pass 1: Face detection (MediaPipe / Haar fallback)
       ├─ Pass 2: Camera smoothing (MA + bidirectional EMA + velocity limit)
       ├─ Pass 3: Crop coordinate generation
       └─ Pass 4: FFmpeg render (NVENC / libx264)
```

## Project Structure

```
├── main.py                          CLI entry point
├── requirements.txt                 Core deps (API mode)
├── requirements-local.txt           All deps for local mode
├── .env.example                     Configuration template
└── shorts_generator/
    ├── __init__.py                  Public API (generate_shorts)
    ├── config.py                    Environment/settings
    ├── pipeline.py                  Orchestrator (local + API modes)
    ├── highlights.py                LLM highlight generation
    ├── highlight_refiner.py         Boundary refinement
    ├── content_classifier.py        Genre detection + specialized prompts
    ├── scoring.py                   Multi-signal weighted scoring
    ├── muapi.py                     MuAPI client (API mode only)
    ├── clipper.py                   MuAPI autocrop (API mode)
    ├── downloader.py                MuAPI download (API mode)
    ├── transcriber.py               MuAPI whisper (API mode)
    ├── analysis/
    │   ├── __init__.py
    │   ├── scene_detect.py          Scene boundary detection
    │   ├── audio_energy.py          Audio RMS/spectral analysis
    │   └── motion.py                Frame-diff motion estimation
    └── local/
        ├── __init__.py
        ├── downloader.py            yt-dlp (max quality, cached)
        ├── transcriber.py           faster-whisper (GPU/CPU)
        ├── llm.py                   OpenAI/Gemini/OpenRouter client
        └── clipper.py               Face-tracked FFmpeg render
```

## Output Quality

| Parameter | Value |
|-----------|-------|
| Resolution | 1080×1920 (from 4K+ source) |
| Codec | H.264 High profile |
| Bitrate | CRF 17, 10M target, 12M max |
| Audio | AAC 192k stereo |
| FPS | Preserved from source |
| Scaling | Lanczos (no upscale) |
| GPU | h264_nvenc p7 (if available) |
| CPU | libx264 slow preset |

## Troubleshooting

### "Whisper produced no segments"
The video has no detectable speech. Try `--language en` to force English detection.

### FFmpeg not found
Install FFmpeg: `sudo pacman -S ffmpeg` / `brew install ffmpeg` / `apt install ffmpeg`

### NVENC not working
- Check `ffmpeg -encoders | grep nvenc`
- Ensure NVIDIA drivers are installed (510+)
- The tool falls back to libx264 automatically — GPU is optional

### Poor highlight quality
- Use a better LLM model (e.g., `gpt-4o` via OpenRouter)
- Ensure the video has clear speech (Whisper accuracy matters)
- Check that the `LOCAL_WHISPER_MODEL` is appropriate (`small` or `medium` for better accuracy)

### Long processing time
- Motion analysis processes the full video at 4fps — expected for long videos
- Use `LOCAL_WHISPER_MODEL=base` for faster transcription (at slight accuracy cost)
- GPU Whisper (`cuda`) is 5–10× faster than CPU

## Performance

Typical processing time for a 10-minute 1080p video (on a modern CPU + NVENC GPU):

| Stage | Time |
|-------|------|
| Download | 10–30s (cached on repeat) |
| Transcription (base, CPU) | 30–60s |
| Audio analysis | 2–3s |
| Motion analysis | 5–10s |
| Scene detection | 3–5s |
| LLM calls (2 calls) | 5–15s |
| Scoring + refinement | <1s |
| Clip rendering (per clip) | 3–8s (GPU) / 15–30s (CPU) |

## Known Limitations

1. **LLM is remote**: Highlight selection requires an internet-connected LLM (OpenRouter/OpenAI/Gemini). All other processing is fully local.
2. **Whisper accuracy**: Highlight quality depends heavily on transcript quality. Videos with heavy background music or multiple overlapping speakers may produce poor segments.
3. **Face detection model**: Requires a one-time download of the MediaPipe model (~200KB) on first run.
4. **No subtitle burn-in**: Generated shorts don't include captions/subtitles. This could be added as a post-processing step.

## License

MIT License.
