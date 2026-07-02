#!/usr/bin/env python3
"""Subprocess worker for pipeline execution.

This script is spawned by JobManager.run_job() as an independent process.
It receives job parameters as a JSON argument, runs the pipeline, and
communicates results back via structured stdout lines.

Protocol:
  - Regular lines: pipeline progress/log output (captured by parent)
  - __RESULT__:{json}: final result (parsed by parent)
  - __ERROR__:{message}: error message (parsed by parent)

Because this runs in its own process:
  - sys.stdout is a real file descriptor (pipe to parent)
  - yt-dlp, FFmpeg, and all native code work normally
  - No monkey-patching of any kind is needed
"""

import json
import os
import sys

# Ensure the project root is on sys.path so shorts_generator is importable
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _ensure_cuda_compat() -> None:
    """Ensure CUDA compatibility symlinks exist and LD_LIBRARY_PATH includes them.

    CTranslate2 (used by faster-whisper) may be compiled against CUDA 12
    while the system provides CUDA 13. This creates libcublas.so.12 symlinks
    pointing to the system's libcublas.so.13 if needed.
    """
    compat_dir = os.path.join(_PROJECT_ROOT, ".venv", "lib", "cuda-compat")

    # Create symlinks if they don't exist yet
    cublas_13 = "/opt/cuda/targets/x86_64-linux/lib/libcublas.so.13"
    cublaslt_13 = "/opt/cuda/targets/x86_64-linux/lib/libcublasLt.so.13"

    if os.path.isfile(cublas_13):
        os.makedirs(compat_dir, exist_ok=True)
        link12 = os.path.join(compat_dir, "libcublas.so.12")
        linklt12 = os.path.join(compat_dir, "libcublasLt.so.12")
        if not os.path.exists(link12):
            try:
                os.symlink(cublas_13, link12)
            except OSError:
                pass
        if not os.path.exists(linklt12):
            try:
                os.symlink(cublaslt_13, linklt12)
            except OSError:
                pass

    # Add to LD_LIBRARY_PATH if not already present
    if os.path.isdir(compat_dir):
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        if compat_dir not in ld_path:
            os.environ["LD_LIBRARY_PATH"] = f"{compat_dir}:{ld_path}" if ld_path else compat_dir


def main() -> int:
    if len(sys.argv) < 2:
        print("__ERROR__:No arguments provided", flush=True)
        return 1

    try:
        args = json.loads(sys.argv[1])
    except json.JSONDecodeError as e:
        print(f"__ERROR__:Invalid JSON argument: {e}", flush=True)
        return 1

    source = args.get("source", "")
    num_clips = args.get("num_clips", 3)
    aspect_ratio = args.get("aspect_ratio", "9:16")

    if not source:
        print("__ERROR__:No source video provided", flush=True)
        return 1

    # Ensure CUDA compat before importing anything that loads native libs
    _ensure_cuda_compat()

    try:
        from shorts_generator import generate_shorts

        result = generate_shorts(
            youtube_url=source,
            num_clips=num_clips,
            aspect_ratio=aspect_ratio,
            mode="local",
        )

        # Send result as structured line — include shorts + metadata + diagnostics
        output = {
            "shorts": result.get("shorts", []),
            "metadata": result.get("metadata", []),
            "content_info": result.get("content_info", {}),
        }
        print(f"__RESULT__:{json.dumps(output, default=str)}", flush=True)
        return 0

    except Exception as e:
        print(f"__ERROR__:{e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
