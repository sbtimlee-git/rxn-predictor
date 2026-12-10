#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

echo "=== RxnPredictor Ubuntu Setup & Launcher ==="

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

if ! .venv/bin/python -c "import rxn_predictor, fastapi, torch, transformers" 2>/dev/null; then
  echo "[2/3] Installing dependencies (RDKit, DRFP, XGBoost, CPU PyTorch, Transformers, FastAPI)..."
  .venv/bin/pip install --upgrade pip setuptools wheel
  .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
  .venv/bin/pip install transformers sentencepiece safetensors fastapi uvicorn python-multipart openpyxl
  .venv/bin/pip install --no-build-isolation -e .
else
  echo "[2/3] Dependencies already installed."
fi

echo "[3/3] Starting Reaction Outcome Predictor Web UI..."
echo "      Local browser:   http://localhost:${PORT}"
echo "      LAN / Server IP: http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT}"
echo "      Press Ctrl+C to stop."
exec .venv/bin/uvicorn rxn_predictor.api.app:app --host "${HOST}" --port "${PORT}"
