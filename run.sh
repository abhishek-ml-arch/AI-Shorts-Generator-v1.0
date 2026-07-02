#!/bin/bash
# AI Shorts Generator — Launch Script
# Double-click or run: ./run.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT=8000
VENV_DIR=".venv"

echo "╔══════════════════════════════════════╗"
echo "║    AI Shorts Generator — Web UI      ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found. Install Python 3.11+."
    exit 1
fi

# Create venv if missing
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# CUDA compatibility: CTranslate2 may need libcublas.so.12 symlinks
CUDA_COMPAT_DIR="$VENV_DIR/lib/cuda-compat"
if [ ! -d "$CUDA_COMPAT_DIR" ] && [ -f "/opt/cuda/targets/x86_64-linux/lib/libcublas.so.13" ]; then
    echo "Setting up CUDA compatibility symlinks..."
    mkdir -p "$CUDA_COMPAT_DIR"
    ln -sf /opt/cuda/targets/x86_64-linux/lib/libcublas.so.13 "$CUDA_COMPAT_DIR/libcublas.so.12"
    ln -sf /opt/cuda/targets/x86_64-linux/lib/libcublasLt.so.13 "$CUDA_COMPAT_DIR/libcublasLt.so.12"
fi
if [ -d "$CUDA_COMPAT_DIR" ]; then
    export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Install dependencies if needed
if ! python -c "import fastapi" &>/dev/null 2>&1; then
    echo "Installing dependencies..."
    pip install -r requirements-local.txt fastapi uvicorn[standard] python-multipart jinja2 --quiet
fi

# Ensure fastapi + uvicorn are installed
if ! python -c "import uvicorn" &>/dev/null 2>&1; then
    pip install uvicorn[standard] --quiet
fi

# Check .env exists
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        echo "NOTE: No .env file found. Copy .env.example and add your API key."
        echo "      cp .env.example .env"
        echo ""
    fi
fi

echo "Starting server on http://127.0.0.1:$PORT"
echo "Press Ctrl+C to stop."
echo ""

# Open browser after short delay
(sleep 1.5 && xdg-open "http://127.0.0.1:$PORT" 2>/dev/null || true) &

# Start server
exec python -m uvicorn webui.app:app --host 127.0.0.1 --port $PORT --log-level warning
