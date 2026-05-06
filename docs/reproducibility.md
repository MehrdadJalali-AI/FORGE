# Reproducibility Guide

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternative:

```bash
conda env create -f environment.yml
conda activate mof-graphrag
```

## Expected Inputs

- Required: `data/raw/2019-ASR.csv`
- Optional: `data/external/external_validation.csv` (external validation extension)
- Benchmark task definitions: `benchmark_tasks.yaml`

## Run Full Pipeline

```bash
PYTHONPATH=src python3 scripts/run_full_experiment.py --config config.yaml --skip-neo4j
```

## Generated Outputs

- `outputs/data/`: enriched dataset and curation reports
- `outputs/embeddings/`: model embeddings and configs
- `outputs/graph/`: sparse graph artifacts and graph statistics
- `outputs/benchmarks/`: retrieval benchmark scores and rankings
- `outputs/tables/`, `outputs/figures/`: publication artifacts
- `outputs/reports/`: experiment manifests, audits, and summaries

## Limitations and Validation Scope

FORGE results in this repository are limited to descriptor-relevance retrieval and evidence-faithfulness checks. They are not external adsorption, synthesis, DFT, or GCMC validation claims.
