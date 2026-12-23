#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python3 scripts/generate_tables.py --config config.yaml
