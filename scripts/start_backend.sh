#!/bin/bash

set -e

# ============================================================
# Backend Startup Script
# ============================================================

echo "Starting Modelwright backend..."

# ------------------------------------------------------------
# Resolve project root
# ------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"

echo "Project root : $PROJECT_ROOT"
echo "Backend dir  : $BACKEND_DIR"

# ------------------------------------------------------------
# Validate backend directory
# ------------------------------------------------------------

if [ ! -d "$BACKEND_DIR" ]; then
    echo "ERROR: Backend directory not found:"
    echo "$BACKEND_DIR"
    exit 1
fi

cd "$PROJECT_ROOT"

# ------------------------------------------------------------
# Check uv
# ------------------------------------------------------------

if ! command -v uv &> /dev/null; then
    echo "ERROR: uv is not installed."
    echo "Install uv first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "uv version: $(uv --version)"

# ------------------------------------------------------------
# Environment variables
# ------------------------------------------------------------

# Port of the API. Another one lets the server run beside a program that already uses 8000 (Doc Explainer does).
MW_PORT="${MW_PORT:-8000}"
if ! [[ "$MW_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( MW_PORT > 65535 )); then
    echo "ERROR: MW_PORT must be a port number from 1 to 65535, got '$MW_PORT'."
    exit 1
fi

# PyTorch build: cpu (default) or cu (CUDA), the extras in backend/pyproject.toml.
TORCH_EXTRA="${TORCH_EXTRA:-cpu}"
# Always installed: GCS and Azure Blob support (artifact store, storage connections) and the plugins most people want
# (`common` in backend/pyproject.toml; PLUGIN_EXTRA=plugin-hubs, for example, installs another set). `uv run` adds what
# is missing and leaves other plugins you installed in place.
EXTRAS=(--extra "$TORCH_EXTRA" --extra cloud-storage --extra "${PLUGIN_EXTRA:-common}")
export ENVIRONMENT=development
export DEBUG=true

# Python path
export PYTHONPATH="$BACKEND_DIR${PYTHONPATH:+:$PYTHONPATH}"

# ------------------------------------------------------------
# Create required directories
# ------------------------------------------------------------

echo "Creating required directories..."

mkdir -p \
    "$PROJECT_ROOT/var" \
    "$PROJECT_ROOT/var/logs"

# ------------------------------------------------------------
# Check backend Python environment
# ------------------------------------------------------------

if [ ! -d "$BACKEND_DIR/.venv" ]; then
    echo "Backend virtual environment not found."
    echo "Creating backend environment with uv..."

    cd "$BACKEND_DIR"
    uv sync "${EXTRAS[@]}"
else
    echo "Backend virtual environment found."
fi

# ------------------------------------------------------------
# Start backend
# ------------------------------------------------------------

cd "$BACKEND_DIR"

echo ""
echo "Starting FastAPI backend..."
echo "API      : http://localhost:$MW_PORT"
echo "Swagger  : http://localhost:$MW_PORT/docs"
echo "ReDoc    : http://localhost:$MW_PORT/redoc"
echo ""
echo "Press Ctrl+C to stop"
echo ""

# As a module: the .venv/bin/uvicorn launcher holds an absolute path and breaks when the project folder is renamed.
uv run "${EXTRAS[@]}" python -m uvicorn backend.main:app \
    --reload \
    --host 0.0.0.0 \
    --port "$MW_PORT" \
    --log-level info