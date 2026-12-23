import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from forge.retrieval.embeddings import load_encoder_from_config


DESCRIPTOR_HINTS = {
    'cu': ['copper', ' cu ', 'cu-', '(cu', 'cu,'],
    'zn': ['zinc', ' zn ', 'zn-', '(zn', 'zn,'],
}


def _load_graph_scores(edges_csv: str):
    edges = pd.read_csv(edges_csv)
    g = {}
    for _, r in edges.iterrows():
        s, t, v = r['source'], r['target'], float(r['score'])
        g.setdefault(s, []).append((t, v))
        g.setdefault(t, []).append((s, v))
    return g


def _lexical_scores(query: str, docs: List[str]) -> np.ndarray:
    try:
        from rank_bm25 import BM25Okapi

        tokenized = [d.lower().split() for d in docs]
        bm = BM25Okapi(tokenized)
        return np.asarray(bm.get_scores(query.lower().split()), dtype=np.float32)
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer()
        x = vec.fit_transform(docs)
        q = vec.transform([query])
        return cosine_similarity(q, x).ravel().astype(np.float32)


def _normalize(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    mn, mx = float(np.min(x)), float(np.max(x))
    if abs(mx - mn) < 1e-12:
        return np.ones_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)


def _base_result(df: pd.DataFrame):
    out = df.copy()
    out['semantic_score'] = 0.0
    out['graph_score'] = 0.0
    out['lexical_score'] = 0.0
    out['score'] = 0.0
    return out


def _finalize(df: pd.DataFrame, method: str, evidence: str, top_k: int) -> pd.DataFrame:
    keep = [
        'filename',
        'MOF_name',
        'score',
        'semantic_score',
        'graph_score',
        'lexical_score',
        'primary_metal',
        'All_Metals',
        'PLD',
        'PLD_class',
        'LCD',
        'AV_VF',
        'has_OMS_bool',
        'node_description',
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = np.nan
    df = df.sort_values('score', ascending=False).head(top_k).reset_index(drop=True)
    df['rank'] = np.arange(1, len(df) + 1)
    df['evidence_source'] = evidence
    df['method'] = method
    return df[['rank'] + keep + ['evidence_source', 'method']]


def _build_constraints(query: str, nodes_df: pd.DataFrame) -> pd.Series:
    q = f" {query.lower()} "
    mask = pd.Series(True, index=nodes_df.index)

    if any(k in q for k in DESCRIPTOR_HINTS['cu']):
        metal_cu = nodes_df['primary_metal'].astype(str).str.lower().eq('cu')
        all_metals_cu = nodes_df.get('All_Metals', pd.Series('', index=nodes_df.index)).astype(str).str.lower().str.contains(r'(?:^|,|\s)cu(?:$|,|\s)', regex=True)
        mask &= (metal_cu | all_metals_cu)

    if any(k in q for k in DESCRIPTOR_HINTS['zn']):
        metal_zn = nodes_df['primary_metal'].astype(str).str.lower().eq('zn')
        all_metals_zn = nodes_df.get('All_Metals', pd.Series('', index=nodes_df.index)).astype(str).str.lower().str.contains(r'(?:^|,|\s)zn(?:$|,|\s)', regex=True)
        mask &= (metal_zn | all_metals_zn)

    if 'large pore' in q or 'large-pore' in q:
        mask &= nodes_df['PLD_class'].astype(str).eq('large-pore')

    if 'open metal sites' in q or re.search(r'\boms\b', q):
        mask &= nodes_df['has_OMS_bool'].astype(bool)

    return mask


def _graph_seed_scores(seed_df: pd.DataFrame, graph: Dict[str, List[Tuple[str, float]]], filenames: List[str]) -> np.ndarray:
    scores = {fn: 0.0 for fn in filenames}
    for _, s in seed_df.iterrows():
        for n, w in graph.get(s['filename'], []):
            scores[n] = max(scores.get(n, 0.0), float(w))
    return np.array([scores.get(fn, 0.0) for fn in filenames], dtype=np.float32)


def lexical_bm25(query: str, nodes_df: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    out = _base_result(nodes_df)
    scores = _lexical_scores(query, nodes_df['node_description'].fillna('').astype(str).tolist())
    out['lexical_score'] = _normalize(scores)
    out['score'] = out['lexical_score']
    return _finalize(out, 'lexical_bm25', 'node_description', top_k)


def vector_only(query: str, nodes_df: pd.DataFrame, embeddings: np.ndarray, config_path: str, top_k: int = 20) -> pd.DataFrame:
    encoder, _ = load_encoder_from_config(config_path)
    q = encoder([query], batch_size=1, normalize=True)[0]
    emb = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    q = q / (np.linalg.norm(q) + 1e-8)
    sims = emb @ q
    out = _base_result(nodes_df)
    out['semantic_score'] = _normalize(sims)
    out['score'] = out['semantic_score']
    return _finalize(out, 'vector_only', 'embedding_similarity', top_k)


def graph_only(query: str, nodes_df: pd.DataFrame, edges_csv: str, embeddings: np.ndarray, config_path: str, top_k: int = 20, seed_top_k: int = 5) -> pd.DataFrame:
    seeds = vector_only(query, nodes_df, embeddings, config_path, top_k=seed_top_k)
    graph = _load_graph_scores(edges_csv)
    out = _base_result(nodes_df)
    out['graph_score'] = _normalize(_graph_seed_scores(seeds, graph, nodes_df['filename'].tolist()))
    out['score'] = out['graph_score']
    return _finalize(out, 'graph_only', 'graph_neighbors', top_k)


def hybrid_graphrag(query: str, nodes_df: pd.DataFrame, embeddings: np.ndarray, config_path: str, edges_csv: str, lambda_weight: float = 0.7, top_k: int = 20, seed_top_k: int = 5) -> pd.DataFrame:
    vec = vector_only(query, nodes_df, embeddings, config_path, top_k=len(nodes_df)).set_index('filename')
    graph = graph_only(query, nodes_df, edges_csv, embeddings, config_path, top_k=len(nodes_df), seed_top_k=seed_top_k).set_index('filename')
    out = _base_result(nodes_df).set_index('filename')
    out['semantic_score'] = vec['semantic_score']
    out['graph_score'] = graph['graph_score']
    out['score'] = lambda_weight * out['semantic_score'].fillna(0.0) + (1 - lambda_weight) * out['graph_score'].fillna(0.0)
    out = out.reset_index()
    return _finalize(out, f'hybrid_graphrag_lambda_{lambda_weight}', 'hybrid_semantic_graph', top_k)


def constrained_hybrid_graphrag(query: str, nodes_df: pd.DataFrame, embeddings: np.ndarray, config_path: str, edges_csv: str, lambda_weight: float = 0.7, top_k: int = 20, seed_top_k: int = 5) -> pd.DataFrame:
    constraint_mask = _build_constraints(query, nodes_df)
    constrained_df = nodes_df.loc[constraint_mask].copy()
    if constrained_df.empty:
        out = _base_result(nodes_df)
        return _finalize(out, f'constrained_hybrid_graphrag_lambda_{lambda_weight}', 'constraint_filter+hybrid', top_k)

    encoder, _ = load_encoder_from_config(config_path)
    q = encoder([query], batch_size=1, normalize=True)[0]
    emb = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    q = q / (np.linalg.norm(q) + 1e-8)
    sims = emb @ q

    all_sem = _normalize(sims)
    graph = _load_graph_scores(edges_csv)

    seed_idx = np.argsort(sims)[::-1][:seed_top_k]
    seed_df = nodes_df.iloc[seed_idx][['filename']]
    all_graph = _normalize(_graph_seed_scores(seed_df, graph, nodes_df['filename'].tolist()))

    out = _base_result(nodes_df)
    out['semantic_score'] = all_sem
    out['graph_score'] = all_graph
    out['score'] = lambda_weight * out['semantic_score'] + (1 - lambda_weight) * out['graph_score']
    out = out.loc[constraint_mask].copy()
    return _finalize(out, f'constrained_hybrid_graphrag_lambda_{lambda_weight}', 'constraint_filter+hybrid', top_k)


def descriptor_filter_baseline(query: str, nodes_df: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    mask = _build_constraints(query, nodes_df)
    out = _base_result(nodes_df)
    out['score'] = mask.astype(float)
    return _finalize(out, 'descriptor_filter_baseline', 'rule_based_descriptors', top_k)
