#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
pip install -r requirements-render.txt
python scripts/download_onnx_model.py
