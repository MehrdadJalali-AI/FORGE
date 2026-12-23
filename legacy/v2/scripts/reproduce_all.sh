#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python3 scripts/run_full_experiment.py --config config.yaml --run-matbert --skip-neo4j
PYTHONPATH=src python3 scripts/build_query_benchmark_v2.py
PYTHONPATH=src python3 scripts/run_retrieval_benchmark.py --config config.yaml --tasks outputs/benchmarks/forge_query_benchmark_v2.json --model minilm
PYTHONPATH=src python3 scripts/run_benchmark_v2_analysis.py
PYTHONPATH=src python3 scripts/run_faithfulness_stress_test.py
PYTHONPATH=src python3 scripts/generate_figures.py --config config.yaml
PYTHONPATH=src python3 scripts/generate_tables.py --config config.yaml

cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
