"""Job management for background pipeline execution.

Runs each job as a subprocess to provide complete isolation:
- sys.stdout/sys.stderr are never monkey-patched
- yt-dlp, FFmpeg, and all native code get real file descriptors
- Multiple simultaneous jobs are naturally thread-safe
- Output is captured line-by-line from the subprocess pipe
"""

import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Path to the worker script that runs inside the subprocess
_WORKER_SCRIPT = Path(__file__).parent / "_worker.py"


@dataclass
class Job:
    """Represents a single generation job."""
    id: str
    source: str
    num_clips: int
    aspect_ratio: str
    whisper_model: str
    device: str
    style: str
    output_dir: str
    status: str = "pending"  # pending, running, completed, failed
    step: str = ""
    progress: float = 0.0
    logs: List[str] = field(default_factory=list)
    results: List[Dict] = field(default_factory=list)
    metadata: List[Dict] = field(default_factory=list)
    content_info: Dict = field(default_factory=dict)
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0

    def log(self, message: str) -> None:
        """Add a log entry (thread-safe via GIL for list.append)."""
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {message}")
        self._detect_step(message)

    def _detect_step(self, line: str) -> None:
        """Update step/progress based on pipeline log output."""
        lower = line.lower()
        if "[download]" in lower and "%" in lower:
            self.step = "Downloading"
            self.progress = 0.1
        elif "[download]" in lower:
            self.step = "Downloading"
            self.progress = 0.1
        elif "[transcribe" in lower:
            self.step = "Transcribing"
            self.progress = 0.25
        elif "[audio]" in lower or "[motion]" in lower or "[scenes]" in lower:
            self.step = "Analyzing"
            self.progress = 0.4
        elif "[highlights]" in lower:
            self.step = "Selecting Highlights"
            self.progress = 0.55
        elif "[scoring]" in lower:
            self.step = "Scoring"
            self.progress = 0.65
        elif "[refiner]" in lower:
            self.step = "Refining"
            self.progress = 0.7
        elif "[clipper]" in lower and "pass 1" in lower:
            self.step = "Rendering (face detection)"
            self.progress = 0.75
        elif "[clipper]" in lower and "pass 4" in lower:
            self.step = "Rendering (encoding)"
            self.progress = 0.85
        elif "[clipper]" in lower and "done" in lower:
            self.progress = min(0.95, self.progress + 0.05)

    def to_dict(self) -> Dict:
        """Serialize for API response."""
        elapsed = 0.0
        if self.started_at > 0:
            end = self.finished_at if self.finished_at > 0 else time.time()
            elapsed = end - self.started_at
        return {
            "id": self.id,
            "status": self.status,
            "step": self.step,
            "progress": self.progress,
            "logs": self.logs,
            "results": self.results,
            "metadata": self.metadata,
            "content_info": self.content_info,
            "error": self.error,
            "elapsed": round(elapsed, 1),
            "source": self.source,
        }


class JobManager:
    """Manages generation jobs.

    Each job runs as an isolated subprocess. Output is captured via pipes.
    No global state is modified — fully thread-safe for concurrent jobs.
    """

    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create_job(self, **kwargs) -> Job:
        """Create a new job."""
        job_id = uuid.uuid4().hex[:8]
        job = Job(id=job_id, **kwargs)
        with self._lock:
            self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        """Get a job by ID."""
        return self._jobs.get(job_id)

    def run_job(self, job_id: str) -> None:
        """Execute a job in a subprocess.

        The subprocess runs _worker.py which calls generate_shorts() and
        prints structured output. This method reads that output line-by-line
        and updates the Job object.

        This approach:
        - Never patches sys.stdout or builtins
        - Gives yt-dlp/FFmpeg real file descriptors
        - Is thread-safe (each job is an independent process)
        - Supports multiple simultaneous jobs
        """
        job = self.get_job(job_id)
        if not job:
            return

        job.status = "running"
        job.started_at = time.time()
        job.step = "Starting"
        job.log("Pipeline started")

        # Build environment for the subprocess — preserve all CUDA-related vars
        env = os.environ.copy()
        env["LOCAL_WHISPER_MODEL"] = job.whisper_model
        env["LOCAL_WHISPER_DEVICE"] = job.device
        env["LOCAL_OUTPUT_DIR"] = os.path.abspath(job.output_dir)
        # Ensure CUDA paths are inherited (critical for ctranslate2/torch)
        for key in ("LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME",
                    "NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if key in os.environ:
                env[key] = os.environ[key]

        # Add cuda-compat dir to LD_LIBRARY_PATH (CUDA 12↔13 symlinks)
        cuda_compat = str(Path(__file__).parent.parent / ".venv" / "lib" / "cuda-compat")
        # Create symlinks if they don't exist (first run without run.sh)
        cublas_13 = "/opt/cuda/targets/x86_64-linux/lib/libcublas.so.13"
        if os.path.isfile(cublas_13) and not os.path.isdir(cuda_compat):
            try:
                os.makedirs(cuda_compat, exist_ok=True)
                link12 = os.path.join(cuda_compat, "libcublas.so.12")
                linklt12 = os.path.join(cuda_compat, "libcublasLt.so.12")
                if not os.path.exists(link12):
                    os.symlink(cublas_13, link12)
                cublaslt_13 = "/opt/cuda/targets/x86_64-linux/lib/libcublasLt.so.13"
                if not os.path.exists(linklt12) and os.path.isfile(cublaslt_13):
                    os.symlink(cublaslt_13, linklt12)
            except OSError:
                pass
        if os.path.isdir(cuda_compat):
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{cuda_compat}:{existing}" if existing else cuda_compat

        os.makedirs(job.output_dir, exist_ok=True)

        # Build worker arguments as JSON
        worker_args = json.dumps({
            "source": job.source,
            "num_clips": job.num_clips,
            "aspect_ratio": job.aspect_ratio,
        })

        # Find the Python interpreter from the current venv
        python_exe = sys.executable

        # Project root (parent of webui/)
        project_root = str(Path(__file__).parent.parent)

        try:
            proc = subprocess.Popen(
                [python_exe, str(_WORKER_SCRIPT), worker_args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,  # Line-buffered
                cwd=project_root,
                env=env,
            )

            # Read output line-by-line (non-blocking per line, blocks on readline)
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip("\n\r")
                if not line:
                    continue

                # Check for structured result line
                if line.startswith("__RESULT__:"):
                    result_json = line[len("__RESULT__:"):]
                    try:
                        result_data = json.loads(result_json)
                        job.results = result_data.get("shorts", [])
                        job.metadata = result_data.get("metadata", [])
                        job.content_info = result_data.get("content_info", {})
                    except json.JSONDecodeError:
                        job.log(f"Failed to parse result: {result_json[:100]}")
                elif line.startswith("__ERROR__:"):
                    job.error = line[len("__ERROR__:"):]
                else:
                    job.log(line)

            proc.stdout.close()
            returncode = proc.wait(timeout=10)

            if returncode == 0 and not job.error:
                job.status = "completed"
                job.step = "Done"
                job.progress = 1.0
                job.log(f"Completed: {len(job.results)} clips generated")
            else:
                job.status = "failed"
                job.step = "Failed"
                if not job.error:
                    job.error = f"Process exited with code {returncode}"
                job.log(f"ERROR: {job.error}")

        except Exception as e:
            job.status = "failed"
            job.step = "Failed"
            job.error = str(e)
            job.log(f"ERROR: {e}")
            logger.error("Job %s failed: %s", job_id, e, exc_info=True)

        finally:
            job.finished_at = time.time()
