
<p align="center">
  <img src="../../FORGE3.jpg" alt="FORGE conceptual art" width="900">
</p>
# FORGE: Frugal GraphRAG for Auditable Metal-Organic Framework Hypothesis Prioritization

FORGE denotes a Frugal, evidence-Oriented, Retrieval-augmented Graph framework with Evidence checking for auditable MOF hypothesis prioritization.
## Repository Structure

- `manuscript/`: LaTeX source, figures, tables, and compiled PDF artifacts
- `src/forge/`: reusable Python package for data, retrieval, graph, ranking, reasoning, and evaluation
- `scripts/`: executable entry points for full runs, benchmarks, figures/tables, and Neo4j subgraph export
- `data/`: raw/interim/processed/external input datasets
- `outputs/`: generated data, figures, tables, reports, logs, and Neo4j export artifacts
- `neo4j/`: cypher/import/export resources and usage notes
- `docs/`: workflow and reproducibility documentation
- `tests/`: sanity checks for data integrity, constraints, faithfulness, and Q&A artifacts

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

or:

```bash
conda env create -f environment.yml
conda activate mof-graphrag
```

## Run Full Experiment

```bash
PYTHONPATH=src python3 scripts/run_full_experiment.py --config config.yaml --skip-neo4j
```

Optional MatBERT run:

```bash
PYTHONPATH=src python3 scripts/run_full_experiment.py --config config.yaml --run-matbert --skip-neo4j
```

## Expanded Benchmark and Stress Test

```bash
PYTHONPATH=src python3 scripts/build_query_benchmark_v2.py
PYTHONPATH=src python3 scripts/run_retrieval_benchmark.py --config config.yaml --tasks outputs/benchmarks/forge_query_benchmark_v2.json --model minilm
PYTHONPATH=src python3 scripts/run_benchmark_v2_analysis.py
PYTHONPATH=src python3 scripts/run_faithfulness_stress_test.py
PYTHONPATH=scripts:src python3 scripts/generate_nature_artifacts.py
```

Main manuscript reporting uses benchmark-v2 (34 descriptor-relevance tasks) as the primary benchmark configuration.

## Regenerate Figures and Tables

```bash
PYTHONPATH=src python3 scripts/generate_figures.py --config config.yaml
PYTHONPATH=src python3 scripts/generate_tables.py --config config.yaml
```

## Compile Manuscript

```bash
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

## One-Command Reproducibility

```bash
bash scripts/reproduce_all.sh
```

## Validation Scope

This repository supports descriptor-relevance retrieval and faithfulness evaluation. It does not include external adsorption, synthesis, DFT, or GCMC validation data.
