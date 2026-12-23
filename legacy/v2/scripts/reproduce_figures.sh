#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python3 scripts/generate_figures.py --config config.yaml
