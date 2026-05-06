import argparse
import json
import subprocess
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forge.utils.common import load_yaml, now_iso


def run(cmd):
    env = dict(**__import__("os").environ)
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, check=True, env=env)


def snippet_report(cfg):
    rdir = Path(cfg['paths']['reports_dir'])
    lines = ['# Manuscript Results Snippets', '']
    eq = Path('outputs/data/enrichment_quality_report.json')
    if eq.exists():
        rep = json.loads(eq.read_text(encoding='utf-8'))
        lines += ['## A. Dataset curation', f"Total rows: {rep['total_rows']}", f"Row loss: {rep['row_loss']}"]
    gs = Path(cfg['paths']['graph_dir']) / 'minilm' / 'graph_stats.json'
    if gs.exists():
        g = json.loads(gs.read_text(encoding='utf-8'))
        lines += ['', '## B. Sparse graph construction', f"Backend: {g.get('backend')} (approximate kNN)", f"Density: {g.get('density'):.6f}", f"Mean degree: {g.get('mean_degree'):.3f}", f"Connected components: {g.get('connected_components')}"]
    ms = Path(cfg['paths']['benchmark_dir']) / 'metrics_summary.csv'
    if ms.exists():
        m = pd.read_csv(ms)
        if len(m):
            best = m.sort_values('nDCG@10', ascending=False).iloc[0]
            lines += ['', '## C. Retrieval benchmark', 'Descriptor-relevance benchmarks (programmatic) were used.', f"Best method by nDCG@10: {best['method_name']} ({best['nDCG@10']:.3f})."]
        la = m[m['method_name'].str.contains('lambda', na=False)]
        if len(la):
            top = la.sort_values('nDCG@10', ascending=False).iloc[0]
            lines += ['', '## D. Lambda ablation', f"Best lambda setting: {top['method_name']} (nDCG@10={top['nDCG@10']:.3f})."]
        emb = m[m['method_name'].str.contains('matbert|minilm', na=False)]
        if len(emb):
            lines += ['', '## E. Embedding comparison', emb[['method_name', 'nDCG@10']].head(6).to_markdown(index=False)]
    lf = Path('outputs/reports/llm_faithfulness_summary.md')
    if lf.exists():
        lines += ['', '## F. LLM faithfulness', lf.read_text(encoding='utf-8')]
    if Path('data/external/external_validation.csv').exists():
        lines += ['', '## G. External validation', Path('outputs/reports/external_validation_summary.md').read_text(encoding='utf-8') if Path('outputs/reports/external_validation_summary.md').exists() else 'See external validation report.']
    else:
        lines += ['', '## G. External validation', 'No external adsorption/synthesis validation dataset was provided; therefore, the present results should be interpreted as retrieval and descriptor-relevance validation rather than experimental materials validation.']

    (rdir / 'manuscript_results_snippets.md').write_text('\n'.join(lines), encoding='utf-8')
    (rdir / 'manuscript_methods_update.md').write_text('Methods updated to use config-driven enrichment, model-specific embeddings, sparse kNN graph construction (HNSW + exact audit), and descriptor-relevance retrieval benchmarks.', encoding='utf-8')
    (rdir / 'manuscript_limitations_update.md').write_text('No external adsorption labels are included by default. Claims are limited to retrieval and descriptor-relevance evaluation.', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--run-matbert', action='store_true')
    ap.add_argument('--skip-neo4j', action='store_true')
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    Path('outputs/reports').mkdir(parents=True, exist_ok=True)

    run(['python3', '-m', 'forge.data.name_enrichment', '--input', cfg['paths']['raw_csv'], '--output', cfg['paths']['enriched_csv']])
    run(['python3', '-m', 'forge.retrieval.embeddings', '--input', cfg['paths']['enriched_csv'], '--model', 'minilm', '--out-dir', f"{cfg['paths']['embeddings_dir']}/minilm", '--faiss'])
    if args.run_matbert:
        run(['python3', '-m', 'forge.retrieval.embeddings', '--input', cfg['paths']['enriched_csv'], '--model', 'matbert', '--out-dir', f"{cfg['paths']['embeddings_dir']}/matbert", '--faiss'])

    run(['python3', '-m', 'forge.graph.knn_graph', '--input', cfg['paths']['enriched_csv'], '--embeddings', f"{cfg['paths']['embeddings_dir']}/minilm/mof_embeddings.npy", '--config', f"{cfg['paths']['embeddings_dir']}/minilm/embedding_config.json", '--backend', cfg['graph']['backend'], '--top-k', str(cfg['graph']['top_k']), '--out-dir', f"{cfg['paths']['graph_dir']}/minilm", '--exact-audit'])

    run(['python3', '-m', 'forge.graph.graphrag_build', '--input', cfg['paths']['enriched_csv'], '--embedding-config', f"{cfg['paths']['embeddings_dir']}/minilm/embedding_config.json", '--edges', f"{cfg['paths']['graph_dir']}/minilm/edges_topk_hnsw.csv", '--communities', f"{cfg['paths']['graph_dir']}/minilm/node_communities.csv", '--degree', f"{cfg['paths']['graph_dir']}/minilm/degree_distribution.csv", '--skip-neo4j'])

    run(['python3', '-m', 'forge.evaluation.benchmark', '--config', args.config, '--tasks', 'benchmark_tasks.yaml', '--model', 'minilm'])
    run(['python3', '-m', 'forge.evaluation.external_validation'])

    case_json = 'outputs/reports/case_study_retrieval.json'
    case_csv = 'outputs/reports/case_study_retrieval.csv'
    run(['python3', '-m', 'forge.retrieval.graphrag_retrieval', '--query', 'Find copper-based MOFs with large pores and open metal sites suitable for CO2 capture screening', '--model', 'minilm', '--method', 'hybrid', '--lambda-weight', '0.7', '--top-k', '20', '--output-json', case_json, '--output-csv', case_csv])

    run(['python3', '-m', 'forge.reasoning.llm_reasoning', '--input', case_json, '--mode', 'local', '--out', 'outputs/reports/case_study_reasoning.md'])
    run(['python3', '-m', 'forge.reasoning.faithfulness_eval', '--retrieval', case_json, '--reasoning-raw', 'outputs/reports/case_study_reasoning_raw.json', '--reasoning-checked', 'outputs/reports/case_study_reasoning.json'])
    run(['python3', '-m', 'forge.evaluation.figures_tables', '--config', args.config])

    snippet_report(cfg)

    manifest = {'timestamp': now_iso(), 'config': args.config, 'run_matbert': args.run_matbert, 'skip_neo4j': args.skip_neo4j}
    Path('outputs/reports/experiment_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    Path('outputs/reports/reproducibility_report.md').write_text('Run configuration and outputs are captured in outputs/ with fixed seed in config.yaml.', encoding='utf-8')


if __name__ == '__main__':
    main()
