import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forge.utils.common import ensure_dirs_from_config, load_yaml, set_seed
from forge.retrieval.retrieval_methods import (
    constrained_hybrid_graphrag,
    descriptor_filter_baseline,
    graph_only,
    hybrid_graphrag,
    lexical_bm25,
    vector_only,
)


def relevance_mask(df: pd.DataFrame, rel: dict) -> np.ndarray:
    m = np.ones(len(df), dtype=bool)
    if 'primary_metal' in rel and 'primary_metal' in df.columns:
        m &= df['primary_metal'].astype(str).eq(str(rel['primary_metal']))
    if 'PLD_class' in rel:
        m &= df['PLD_class'].astype(str).eq(str(rel['PLD_class']))
    if 'PLD_class_in' in rel:
        m &= df['PLD_class'].astype(str).isin(rel['PLD_class_in'])
    if 'has_OMS_bool' in rel:
        m &= df['has_OMS_bool'].astype(bool).eq(bool(rel['has_OMS_bool']))
    if 'AV_VF_quantile_min' in rel and 'AV_VF' in df.columns:
        t = pd.to_numeric(df['AV_VF'], errors='coerce').quantile(float(rel['AV_VF_quantile_min']))
        m &= pd.to_numeric(df['AV_VF'], errors='coerce').fillna(-np.inf) >= t
    if 'ASA_m2_g_quantile_min' in rel and 'ASA_m2_g' in df.columns:
        t = pd.to_numeric(df['ASA_m2_g'], errors='coerce').quantile(float(rel['ASA_m2_g_quantile_min']))
        m &= pd.to_numeric(df['ASA_m2_g'], errors='coerce').fillna(-np.inf) >= t
    if 'primary_metal_frequency_quantile_max' in rel and 'primary_metal' in df.columns:
        freq = df['primary_metal'].value_counts(normalize=True)
        cutoff = freq.quantile(float(rel['primary_metal_frequency_quantile_max']))
        rare = set(freq[freq <= cutoff].index)
        m &= df['primary_metal'].isin(rare)
    return m


def dcg(rels):
    return sum((2**r - 1) / np.log2(i + 2) for i, r in enumerate(rels))


def metrics_for_ranking(ranked: pd.DataFrame, relevant_set: set, ks=(5, 10, 20)):
    hits = [1 if f in relevant_set else 0 for f in ranked['filename'].tolist()]
    out = {}
    for k in ks:
        h = hits[:k]
        out[f'Precision@{k}'] = float(np.mean(h)) if k else 0.0
        out[f'Recall@{k}'] = float(np.sum(h) / max(1, len(relevant_set)))
        idcg = dcg(sorted([1] * min(len(relevant_set), k), reverse=True))
        out[f'nDCG@{k}'] = float(dcg(h) / idcg) if idcg else 0.0
    ranks = [i + 1 for i, v in enumerate(hits[:20]) if v]
    out['MRR@20'] = float(1.0 / ranks[0]) if ranks else 0.0
    out['Hit@10'] = float(any(hits[:10]))
    out['mean_rank_first_relevant'] = float(ranks[0]) if ranks else np.nan
    out['num_candidates_retrieved'] = int(len(ranked))
    return out


def compact_method_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    cols = ['method_name', 'Precision@10', 'nDCG@10', 'Hit@10', 'latency_seconds']
    out = summary_df[cols].copy()
    out = out.rename(columns={'method_name': 'Method', 'Precision@10': 'P@10', 'nDCG@10': 'nDCG@10', 'Hit@10': 'Hit@10', 'latency_seconds': 'Latency_s'})
    for c in ['P@10', 'nDCG@10', 'Hit@10', 'Latency_s']:
        out[c] = out[c].round(3)
    return out.sort_values('nDCG@10', ascending=False)


def to_tex(df: pd.DataFrame, path: Path):
    path.write_text(df.to_latex(index=False), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--tasks', default='benchmark_tasks.yaml')
    ap.add_argument('--model', default='minilm')
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    ensure_dirs_from_config(cfg)
    set_seed(cfg['benchmark']['seed'])

    nodes = pd.read_csv(cfg['paths']['enriched_csv'])
    tasks = yaml.safe_load(Path(args.tasks).read_text(encoding='utf-8')).get('tasks', [])
    ks = tuple(cfg['benchmark']['k_values'])

    emb_dir = Path(cfg['paths']['embeddings_dir']) / args.model
    embeddings = np.load(emb_dir / 'mof_embeddings.npy')
    emb_cfg = str(emb_dir / 'embedding_config.json')
    edges_csv = str(Path(cfg['paths']['graph_dir']) / args.model / 'edges_topk_hnsw.csv')

    all_rankings = []
    all_metrics = []

    for task in tasks:
        rel = task.get('relevance', {})
        relevant = set(nodes.loc[relevance_mask(nodes, rel), 'filename'].astype(str).tolist())
        if len(relevant) == 0:
            continue
        query = task['query']

        methods = {
            'lexical_bm25': lambda: lexical_bm25(query, nodes, top_k=max(ks)),
            'descriptor_filter_baseline': lambda: descriptor_filter_baseline(query, nodes, top_k=max(ks)),
            f'vector_only_{args.model}': lambda: vector_only(query, nodes, embeddings, emb_cfg, top_k=max(ks)),
            f'graph_only_{args.model}': lambda: graph_only(query, nodes, edges_csv, embeddings, emb_cfg, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed']),
        }
        for lam in [0.3, 0.5, 0.7, 0.9]:
            methods[f'hybrid_{args.model}_lambda_{lam}'] = lambda lam=lam: hybrid_graphrag(query, nodes, embeddings, emb_cfg, edges_csv, lambda_weight=lam, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed'])
        for lam in [0.7, 0.9]:
            methods[f'constrained_hybrid_{args.model}_lambda_{lam}'] = lambda lam=lam: constrained_hybrid_graphrag(query, nodes, embeddings, emb_cfg, edges_csv, lambda_weight=lam, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed'])

        matbert_dir = Path(cfg['paths']['embeddings_dir']) / 'matbert'
        if matbert_dir.exists() and (matbert_dir / 'mof_embeddings.npy').exists():
            emb2 = np.load(matbert_dir / 'mof_embeddings.npy')
            cfg2 = str(matbert_dir / 'embedding_config.json')
            e2 = str(Path(cfg['paths']['graph_dir']) / 'matbert' / 'edges_topk_hnsw.csv')
            methods['vector_only_matbert'] = lambda: vector_only(query, nodes, emb2, cfg2, top_k=max(ks))
            if Path(e2).exists():
                methods['hybrid_matbert_lambda_0.7'] = lambda: hybrid_graphrag(query, nodes, emb2, cfg2, e2, lambda_weight=0.7, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed'])
                methods['hybrid_matbert_lambda_0.9'] = lambda: hybrid_graphrag(query, nodes, emb2, cfg2, e2, lambda_weight=0.9, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed'])
                methods['constrained_hybrid_matbert_lambda_0.9'] = lambda: constrained_hybrid_graphrag(query, nodes, emb2, cfg2, e2, lambda_weight=0.9, top_k=max(ks), seed_top_k=cfg['retrieval']['neighbors_per_seed'])

        for name, fn in methods.items():
            t0 = time.time()
            ranked = fn()
            latency = time.time() - t0
            ranked['task_id'] = task['id']
            ranked['query'] = query
            ranked['method_name'] = name
            all_rankings.append(ranked)
            m = metrics_for_ranking(ranked, relevant, ks=ks)
            m.update({'task_id': task['id'], 'query': query, 'method_name': name, 'latency_seconds': latency, 'relevant_count': len(relevant)})
            all_metrics.append(m)

    bdir = Path(cfg['paths']['benchmark_dir'])
    tdir = Path(cfg['paths']['tables_dir'])
    rdir = Path(cfg['paths']['reports_dir'])

    rankings_df = pd.concat(all_rankings, ignore_index=True) if all_rankings else pd.DataFrame()
    metrics_df = pd.DataFrame(all_metrics)
    summary_df = metrics_df.groupby('method_name', as_index=False).mean(numeric_only=True).sort_values('nDCG@10', ascending=False)

    rankings_df.to_csv(bdir / 'all_rankings.csv', index=False)
    metrics_df.to_csv(bdir / 'metrics_by_task.csv', index=False)
    summary_df.to_csv(bdir / 'metrics_summary.csv', index=False)

    summary_df.to_csv(tdir / 'table_baseline_comparison.csv', index=False)
    to_tex(summary_df.round(6), tdir / 'table_baseline_comparison.tex')

    constrained = summary_df[summary_df['method_name'].str.contains('constrained_hybrid|descriptor_filter|vector_only_minilm|hybrid_minilm_lambda_0.9|graph_only_minilm', na=False)].copy()
    constrained.to_csv(tdir / 'table_constrained_retrieval.csv', index=False)
    to_tex(constrained.round(6), tdir / 'table_constrained_retrieval.tex')

    lambda_df = metrics_df[metrics_df['method_name'].str.contains('hybrid_minilm_lambda_', na=False)].groupby('method_name', as_index=False).mean(numeric_only=True)
    lambda_df.to_csv(tdir / 'table_lambda_ablation.csv', index=False)
    to_tex(lambda_df.round(6), tdir / 'table_lambda_ablation.tex')

    emb_df = summary_df[summary_df['method_name'].str.contains('minilm|matbert', na=False)].copy()
    emb_df.to_csv(tdir / 'table_embedding_comparison.csv', index=False)
    to_tex(emb_df.round(6), tdir / 'table_embedding_comparison.tex')

    compact_base = compact_method_table(summary_df)
    compact_base.to_csv(tdir / 'table_baseline_comparison_compact.csv', index=False)
    to_tex(compact_base, tdir / 'table_baseline_comparison_compact.tex')

    compact_constrained = compact_method_table(constrained) if len(constrained) else pd.DataFrame(columns=['Method','P@10','nDCG@10','Hit@10','Latency_s'])
    compact_constrained.to_csv(tdir / 'table_constrained_retrieval_compact.csv', index=False)
    to_tex(compact_constrained, tdir / 'table_constrained_retrieval_compact.tex')

    compact_lambda = lambda_df[['method_name', 'Precision@10', 'nDCG@10', 'Hit@10', 'latency_seconds']].copy() if len(lambda_df) else pd.DataFrame(columns=['method_name','Precision@10','nDCG@10','Hit@10','latency_seconds'])
    if len(compact_lambda):
        compact_lambda.columns = ['Method', 'P@10', 'nDCG@10', 'Hit@10', 'Latency_s']
        compact_lambda[['P@10', 'nDCG@10', 'Hit@10', 'Latency_s']] = compact_lambda[['P@10', 'nDCG@10', 'Hit@10', 'Latency_s']].round(3)
    compact_lambda.to_csv(tdir / 'table_lambda_ablation_compact.csv', index=False)
    to_tex(compact_lambda, tdir / 'table_lambda_ablation_compact.tex')

    if len(emb_df):
        compact_emb = compact_method_table(emb_df)
    else:
        compact_emb = pd.DataFrame(columns=['Method','P@10','nDCG@10','Hit@10','Latency_s'])
    compact_emb.to_csv(tdir / 'table_embedding_comparison_compact.csv', index=False)
    to_tex(compact_emb, tdir / 'table_embedding_comparison_compact.tex')

    report = [
        '# Benchmark Summary',
        '',
        'Descriptor-relevance benchmarks were used; these are not experimental adsorption validation tasks.',
        '',
        'Top methods by mean nDCG@10:',
        summary_df[['method_name', 'nDCG@10', 'Precision@10', 'Recall@10']].head(12).to_markdown(index=False),
    ]

    ext = Path('external')
    ext.mkdir(exist_ok=True)
    if not (ext / 'external_validation.csv').exists():
        pd.DataFrame(columns=['filename', 'MOF_name', 'CO2_uptake', 'Henry_CO2', 'selectivity_CO2_N2']).to_csv(ext / 'external_validation_template.csv', index=False)
        report += ['', 'external validation not run because no external adsorption dataset was provided.']

    (rdir / 'benchmark_summary.md').write_text('\n'.join(report), encoding='utf-8')


if __name__ == '__main__':
    main()
