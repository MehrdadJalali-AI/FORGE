import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _search(index, vecs, top_k):
    d, i = index.search(vecs, top_k + 1)
    return d, i


def build_edges(filenames, scores, neighs, top_k):
    edge_map = {}
    degree = {f: 0 for f in filenames}
    for src_idx, src in enumerate(filenames):
        rank = 0
        for j, s in zip(neighs[src_idx], scores[src_idx]):
            if j == src_idx or j < 0:
                continue
            dst = filenames[j]
            rank += 1
            if rank > top_k:
                break
            a, b = sorted((src, dst))
            key = (a, b)
            rec = edge_map.get(key)
            if rec is None or s > rec['score']:
                edge_map[key] = {'source': a, 'target': b, 'score': float(s), 'source_rank': rank, 'neighbor_rank': rank}
    for e in edge_map.values():
        degree[e['source']] += 1
        degree[e['target']] += 1
    return pd.DataFrame(edge_map.values()), degree


def graph_stats(filenames, edges_df, degree, backend, top_k, elapsed, overlap=None):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(filenames)
    for _, r in edges_df.iterrows():
        g.add_edge(r['source'], r['target'], weight=float(r['score']))
    n = len(filenames)
    m = len(edges_df)
    comps = list(nx.connected_components(g)) if n else []
    largest = max((len(c) for c in comps), default=0)
    stats = {
        'n_nodes': n, 'n_edges': m, 'possible_edges': int(n * (n - 1) / 2),
        'density': float((2 * m) / (n * (n - 1))) if n > 1 else 0.0,
        'mean_degree': float(np.mean(list(degree.values()))) if degree else 0.0,
        'median_degree': float(np.median(list(degree.values()))) if degree else 0.0,
        'min_degree': int(min(degree.values())) if degree else 0,
        'max_degree': int(max(degree.values())) if degree else 0,
        'connected_components': len(comps),
        'largest_component_fraction': float(largest / n) if n else 0.0,
        'average_clustering': float(nx.average_clustering(g)) if n > 1 else 0.0,
        'backend': backend, 'top_k': int(top_k), 'construction_time_seconds': float(elapsed),
    }
    if overlap is not None:
        stats['edge_overlap_with_exact'] = float(overlap)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--embeddings', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--backend', default='hnsw')
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--exact-audit', action='store_true')
    p.add_argument('--hnsw-m', type=int, default=32)
    p.add_argument('--hnsw-ef-construction', type=int, default=80)
    p.add_argument('--hnsw-ef-search', type=int, default=64)
    args = p.parse_args()

    import faiss

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    filenames = df['filename'].astype(str).tolist()
    vecs = np.load(args.embeddings).astype(np.float32)
    faiss.normalize_L2(vecs)

    t0 = time.time()
    if args.backend == 'hnsw':
        index = faiss.IndexHNSWFlat(vecs.shape[1], args.hnsw_m)
        index.hnsw.efConstruction = args.hnsw_ef_construction
        index.hnsw.efSearch = args.hnsw_ef_search
    else:
        index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    s, n = _search(index, vecs, args.top_k)
    edges, degree = build_edges(filenames, s, n, args.top_k)
    elapsed = time.time() - t0

    edges['model'] = json.loads(Path(args.config).read_text(encoding='utf-8')).get('model_key', 'unknown')
    edges['backend'] = args.backend
    edges['top_k'] = args.top_k
    edges.to_csv(out / 'edges_topk_hnsw.csv', index=False)

    overlap = None
    if args.exact_audit:
        exact = faiss.IndexFlatIP(vecs.shape[1]); exact.add(vecs)
        se, ne = _search(exact, vecs, args.top_k)
        edges_e, _ = build_edges(filenames, se, ne, args.top_k)
        edges_e['model'] = edges['model'].iloc[0] if len(edges) else 'unknown'
        edges_e['backend'] = 'exact'; edges_e['top_k'] = args.top_k
        edges_e.to_csv(out / 'edges_topk_exact.csv', index=False)
        a = set(map(tuple, edges[['source', 'target']].values.tolist()))
        b = set(map(tuple, edges_e[['source', 'target']].values.tolist()))
        overlap = len(a & b) / max(1, len(b))

    stats = graph_stats(filenames, edges, degree, args.backend, args.top_k, elapsed, overlap)

    import networkx as nx
    g = nx.Graph(); g.add_nodes_from(filenames)
    for _, r in edges.iterrows():
        g.add_edge(r['source'], r['target'], weight=float(r['score']))

    communities = []; modularity = None; method = 'greedy_modularity'
    try:
        import community as community_louvain
        part = community_louvain.best_partition(g) if len(g) else {}
        communities = [{'filename': n, 'community_id': int(c)} for n, c in part.items()]
        modularity = community_louvain.modularity(part, g) if len(g.edges()) else None
        method = 'louvain'
    except Exception:
        if len(g.edges()):
            comms = list(nx.algorithms.community.greedy_modularity_communities(g))
            for cid, comm in enumerate(comms):
                for n in comm:
                    communities.append({'filename': n, 'community_id': cid})
            modularity = nx.algorithms.community.modularity(g, comms)

    stats['community_method'] = method
    if modularity is not None:
        stats['modularity'] = float(modularity)

    pd.DataFrame(communities).to_csv(out / 'node_communities.csv', index=False)
    pd.DataFrame([{'filename': k, 'degree': v} for k, v in degree.items()]).to_csv(out / 'degree_distribution.csv', index=False)
    Path(out / 'graph_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
