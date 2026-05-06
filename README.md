# FORGE: Frugal GraphRAG for Auditable Metal-Organic Framework Hypothesis Prioritization
<p align="center">
  <img src="FORGE.jpg" alt="FORGE: Frugal GraphRAG for Auditable MOF Hypothesis Prioritization" width="600" height="600">
</p>
FORGE is a reproducible GraphRAG pipeline for descriptor-aware, provenance-grounded MOF hypothesis prioritization.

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

## Regenerate Figures and Tables

```bash
PYTHONPATH=src python3 scripts/generate_figures.py --config config.yaml
PYTHONPATH=src python3 scripts/generate_tables.py --config config.yaml
```

## Compile Manuscript

```bash
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Validation Scope

This repository supports descriptor-relevance retrieval and faithfulness evaluation. It does not include external adsorption, synthesis, DFT, or GCMC validation data.
