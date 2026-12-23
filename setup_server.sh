#!/usr/bin/env bash
# Run once on the server, inside this folder:  bash setup_server.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=$(command -v python3.11 || command -v python3.12 || command -v python3.10 || command -v python3)
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is needed"'
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible: the LLM stages cannot run here."; exit 1; }
# public labels (CC BY 4.0, Zenodo 10.5281/zenodo.14184621), used only as held-out targets
for f in ASR_20241119.csv ASR_internal_20241119.csv; do
  [ -s "data/external/$f" ] || curl -fL --retry 3 -o "data/external/$f" "https://zenodo.org/api/records/14184621/files/$f/content" || { rm -f "data/external/$f"; echo "WARNING: $f not downloaded; that target will be skipped"; }
done
PYTHONPATH=src python -m pytest -q tests
echo "Setup finished. Next: bash run_all.sh"
