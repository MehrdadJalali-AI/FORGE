import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forge.utils.common import now_iso
from forge.retrieval.retrieval_methods import (
    constrained_hybrid_graphrag,
    descriptor_filter_baseline,
    graph_only,
    hybrid_graphrag,
    lexical_bm25,
    vector_only,
)


def _graph_neighbor_map(edges_path: Path):
    graph_neighbors = {}
    if edges_path.exists():
        e = pd.read_csv(edges_path)
        for _, r in e.iterrows():
            graph_neighbors.setdefault(r['source'], []).append({'filename': r['target'], 'score': float(r['score'])})
            graph_neighbors.setdefault(r['target'], []).append({'filename': r['source'], 'score': float(r['score'])})
        for k in graph_neighbors:
            graph_neighbors[k] = sorted(graph_neighbors[k], key=lambda x: x['score'], reverse=True)
    return graph_neighbors


def _enrich_case_table(ranked: pd.DataFrame, graph_neighbors: dict) -> pd.DataFrame:
    out = ranked.copy()
    if 'score' in out.columns and 'combined_score' not in out.columns:
        out['combined_score'] = out['score']
    out['top_graph_neighbors'] = out['filename'].map(lambda fn: '; '.join([f"{n['filename']}:{n['score']:.3f}" for n in graph_neighbors.get(fn, [])[:5]]))
    out['evidence_fields'] = 'primary_metal,All_Metals,PLD,PLD_class,LCD,AV_VF,has_OMS_bool,semantic_score,graph_score,node_description'
    required = ['rank', 'filename', 'MOF_name', 'primary_metal', 'All_Metals', 'PLD', 'PLD_class', 'LCD', 'AV_VF', 'has_OMS_bool', 'semantic_score', 'graph_score', 'combined_score', 'top_graph_neighbors', 'evidence_fields']
    for c in required:
        if c not in out.columns:
            out[c] = np.nan
    return out[required]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', required=True)
    ap.add_argument('--model', default='minilm')
    ap.add_argument('--method', choices=['lexical', 'vector', 'graph', 'hybrid', 'descriptor_filter', 'constrained_hybrid'], default='hybrid')
    ap.add_argument('--lambda-weight', type=float, default=0.7)
    ap.add_argument('--top-k', type=int, default=20)
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--output-json', default='outputs/reports/retrieval_bundle.json')
    ap.add_argument('--output-csv', default='outputs/reports/retrieval_results.csv')
    ap.add_argument('--validate-case-constraints', action='store_true')
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    nodes = pd.read_csv(cfg['paths']['enriched_csv'])
    emb_dir = Path(cfg['paths']['embeddings_dir']) / args.model
    emb = np.load(emb_dir / 'mof_embeddings.npy') if (emb_dir / 'mof_embeddings.npy').exists() else None
    emb_cfg = str(emb_dir / 'embedding_config.json')
    edges_path = Path(cfg['paths']['graph_dir']) / args.model / 'edges_topk_hnsw.csv'

    if args.method == 'lexical':
        ranked = lexical_bm25(args.query, nodes, args.top_k)
    elif args.method == 'vector':
        ranked = vector_only(args.query, nodes, emb, emb_cfg, args.top_k)
    elif args.method == 'graph':
        ranked = graph_only(args.query, nodes, str(edges_path), emb, emb_cfg, args.top_k, cfg['retrieval']['neighbors_per_seed'])
    elif args.method == 'descriptor_filter':
        ranked = descriptor_filter_baseline(args.query, nodes, args.top_k)
    elif args.method == 'constrained_hybrid':
        ranked = constrained_hybrid_graphrag(args.query, nodes, emb, emb_cfg, str(edges_path), args.lambda_weight, args.top_k, cfg['retrieval']['neighbors_per_seed'])
    else:
        ranked = hybrid_graphrag(args.query, nodes, emb, emb_cfg, str(edges_path), args.lambda_weight, args.top_k, cfg['retrieval']['neighbors_per_seed'])

    graph_neighbors = _graph_neighbor_map(edges_path)
    case_df = _enrich_case_table(ranked, graph_neighbors)

    if args.validate_case_constraints:
        top = case_df.head(5)
        bad = []
        for _, r in top.iterrows():
            metal_ok = str(r.get('primary_metal', '')).strip().lower() == 'cu' or 'cu' in str(r.get('All_Metals', '')).lower()
            pld_ok = str(r.get('PLD_class', '')) == 'large-pore'
            oms_ok = bool(r.get('has_OMS_bool', False))
            if not (metal_ok and pld_ok and oms_ok):
                bad.append(r.get('filename'))
        if bad:
            raise RuntimeError(f'Constraint validation failed for top-5 candidates: {bad}')

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    case_df.to_csv(args.output_csv, index=False)

    bundle = {
        'query': args.query,
        'method': args.method,
        'model': args.model,
        'lambda': args.lambda_weight,
        'top_k': args.top_k,
        'timestamp': now_iso(),
        'ranked_candidates': case_df.to_dict(orient='records'),
        'graph_neighbors': graph_neighbors,
        'provenance': {
            'nodes_csv': cfg['paths']['enriched_csv'],
            'edges_csv': str(edges_path),
            'embedding_config': emb_cfg,
            'neo4j_enabled': cfg.get('neo4j', {}).get('enabled', False),
        },
    }
    Path(args.output_json).write_text(json.dumps(bundle, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
