#!/bin/bash
# AI Shorts Generator — Stop Script
# Kills the running uvicorn server.

PORT=8000

PID=$(lsof -ti :$PORT 2>/dev/null)

if [ -n "$PID" ]; then
    echo "Stopping AI Shorts Generator (PID: $PID)..."
    kill $PID 2>/dev/null
    sleep 1
    # Force kill if still running
    if kill -0 $PID 2>/dev/null; then
        kill -9 $PID 2>/dev/null
    fi
    echo "Stopped."
else
    echo "No server running on port $PORT."
fi
