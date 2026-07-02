"""FastAPI application for the AI Shorts Generator Web UI."""

import asyncio
import logging
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import load_settings, save_settings
from .jobs import Job, JobManager

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="AI Shorts Generator", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

job_manager = JobManager()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render the home page."""
    settings = load_settings()
    return templates.TemplateResponse(request, "index.html", {
        "settings": settings,
    })


@app.get("/api/settings")
async def get_settings():
    """Return current settings."""
    return load_settings()


@app.post("/api/settings")
async def update_settings(request: Request):
    """Save settings."""
    data = await request.json()
    save_settings(data)
    return {"ok": True}


@app.post("/api/generate")
async def generate(
    request: Request,
    video_file: Optional[UploadFile] = File(None),
    youtube_url: str = Form(""),
    num_clips: int = Form(3),
    aspect_ratio: str = Form("9:16"),
    whisper_model: str = Form("base"),
    device: str = Form("auto"),
    style: str = Form("balanced"),
    output_dir: str = Form("output"),
):
    """Start a generation job."""
    # Determine source
    source_path: Optional[str] = None

    if video_file and video_file.filename:
        # Save uploaded file to temp location
        suffix = Path(video_file.filename).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=output_dir)
        content = await video_file.read()
        tmp.write(content)
        tmp.close()
        source_path = tmp.name
    elif youtube_url.strip():
        source_path = youtube_url.strip()
    else:
        return JSONResponse({"error": "No video file or URL provided."}, status_code=400)

    # Save settings
    settings = {
        "num_clips": num_clips,
        "aspect_ratio": aspect_ratio,
        "whisper_model": whisper_model,
        "device": device,
        "style": style,
        "output_dir": output_dir,
        "last_url": youtube_url.strip(),
    }
    save_settings(settings)

    # Create job
    job = job_manager.create_job(
        source=source_path,
        num_clips=num_clips,
        aspect_ratio=aspect_ratio,
        whisper_model=whisper_model,
        device=device,
        style=style,
        output_dir=output_dir,
    )

    # Start job in background
    asyncio.get_event_loop().run_in_executor(None, job_manager.run_job, job.id)

    return {"job_id": job.id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Get job status and logs."""
    job = job_manager.get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return job.to_dict()


@app.get("/api/jobs/{job_id}/logs")
async def get_job_logs(job_id: str, since: int = 0):
    """Get job logs since a given index."""
    job = job_manager.get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return {"logs": job.logs[since:], "total": len(job.logs)}


@app.get("/api/serve/{job_id}/{filename}")
async def serve_clip(job_id: str, filename: str):
    """Serve a generated clip file."""
    job = job_manager.get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    # Find the file in results
    for clip in job.results:
        clip_path = clip.get("clip_url", "")
        if clip_path and Path(clip_path).name == filename:
            if os.path.exists(clip_path):
                return FileResponse(clip_path, media_type="video/mp4")

    return JSONResponse({"error": "File not found"}, status_code=404)


@app.post("/api/open-folder")
async def open_folder(request: Request):
    """Open a folder in the system file manager."""
    data = await request.json()
    folder = data.get("path", "output")
    folder = os.path.abspath(folder)
    if os.path.isdir(folder):
        subprocess.Popen(["xdg-open", folder])
        return {"ok": True}
    return JSONResponse({"error": "Folder not found"}, status_code=404)


@app.get("/results/{job_id}", response_class=HTMLResponse)
async def results_page(request: Request, job_id: str):
    """Render the results page."""
    job = job_manager.get_job(job_id)
    if not job:
        return templates.TemplateResponse(request, "error.html", {
            "message": "Job not found",
        })
    return templates.TemplateResponse(request, "results.html", {
        "job": job.to_dict(),
        "job_id": job_id,
    })
