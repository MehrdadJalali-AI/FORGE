"""Run benchmark-v3 (148 tasks) and write per-task metrics.

Optimized for speed:
  * loads the MatBERT and MiniLM encoders ONCE (instead of per method-task);
  * computes query embeddings ONCE per task per encoder;
  * caches the sparse graph adjacency for each encoder ONCE;
  * runs the full method suite per task with shared intermediate state.

Outputs:
  outputs/benchmarks/v3/all_rankings.csv
  outputs/benchmarks/v3/metrics_by_task.csv
  outputs/benchmarks/v3/metrics_summary.csv

Methods (per task):
  lexical_bm25
  descriptor_filter_baseline
  vector_only_minilm
  vector_only_matbert
  hybrid_matbert_lambda_0.7
  hybrid_matbert_lambda_0.9
  constrained_hybrid_matbert_lambda_0.9
  constrained_hybrid_matbert_seedinC_lambda_0.9   <-- new variant
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forge.evaluation.benchmark import relevance_mask, metrics_for_ranking  # type: ignore
from forge.retrieval.retrieval_methods import (  # type: ignore
    _build_constraints,
    _graph_seed_scores,
    _lexical_scores,
    _normalize,
    descriptor_filter_baseline,
)


CFG_PATH = "config.yaml"
TASK_PATH = "outputs/benchmarks/forge_query_benchmark_v3.yaml"
OUT_DIR = Path("outputs/benchmarks/v3")
TOP_K_OUTPUT = 20
SEED_TOP_K = 5
KS = (5, 10, 20)


def _load_encoder(cfg_json_path: str):
    from forge.retrieval.embeddings import load_encoder_from_config  # type: ignore
    enc, _ = load_encoder_from_config(cfg_json_path)
    return enc


def _load_graph(edges_csv: str):
    edges = pd.read_csv(edges_csv)
    g: dict = {}
    for s, t, v in edges[["source", "target", "score"]].itertuples(index=False):
        g.setdefault(s, []).append((t, float(v)))
        g.setdefault(t, []).append((s, float(v)))
    return g


def _embed_query(encoder, q: str) -> np.ndarray:
    return encoder([q], batch_size=1, normalize=True)[0]


def _semantic_sims(embeddings_norm: np.ndarray, q_vec: np.ndarray) -> np.ndarray:
    return embeddings_norm @ q_vec


def _build_ranked(df_meta: pd.DataFrame, sims: np.ndarray, semantic_scores: np.ndarray,
                  graph_scores: np.ndarray, lex_scores: np.ndarray, score: np.ndarray,
                  method: str, top_k: int) -> pd.DataFrame:
    keep = ['filename', 'MOF_name', 'primary_metal', 'All_Metals', 'PLD',
            'PLD_class', 'LCD', 'AV_VF', 'has_OMS_bool', 'node_description']
    out = df_meta[keep].copy()
    out['semantic_score'] = semantic_scores
    out['graph_score'] = graph_scores
    out['lexical_score'] = lex_scores
    out['score'] = score
    out = out.sort_values('score', ascending=False).head(top_k).reset_index(drop=True)
    out['rank'] = np.arange(1, len(out) + 1)
    out['method_name'] = method
    return out


def _seeds_indices(sims: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(sims)[::-1][:k]


def _graph_propagation(seed_files: list[str], graph: dict, all_files: list[str]) -> np.ndarray:
    scores = {fn: 0.0 for fn in all_files}
    for s in seed_files:
        for n, w in graph.get(s, []):
            if w > scores.get(n, 0.0):
                scores[n] = w
    return np.array([scores[fn] for fn in all_files], dtype=np.float32)


def run() -> None:
    cfg = yaml.safe_load(Path(CFG_PATH).read_text(encoding="utf-8"))
    nodes = pd.read_csv(cfg["paths"]["enriched_csv"])
    nodes = nodes.reset_index(drop=True)
    files_list = nodes["filename"].astype(str).tolist()

    tasks_doc = yaml.safe_load(Path(TASK_PATH).read_text(encoding="utf-8"))
    tasks = tasks_doc.get("tasks", [])

    matbert_dir = Path(cfg["paths"]["embeddings_dir"]) / "matbert"
    minilm_dir = Path(cfg["paths"]["embeddings_dir"]) / "minilm"
    matbert_emb = np.load(matbert_dir / "mof_embeddings.npy")
    minilm_emb = np.load(minilm_dir / "mof_embeddings.npy")
    matbert_emb_norm = matbert_emb / (np.linalg.norm(matbert_emb, axis=1, keepdims=True) + 1e-8)
    minilm_emb_norm = minilm_emb / (np.linalg.norm(minilm_emb, axis=1, keepdims=True) + 1e-8)
    enc_matbert = _load_encoder(str(matbert_dir / "embedding_config.json"))
    enc_minilm = _load_encoder(str(minilm_dir / "embedding_config.json"))
    g_matbert = _load_graph(str(Path(cfg["paths"]["graph_dir"]) / "matbert" / "edges_topk_hnsw.csv"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rankings: list[pd.DataFrame] = []
    all_metrics: list[dict] = []

    docs_list = nodes["node_description"].fillna("").astype(str).tolist()

    t_global = time.time()
    for i, task in enumerate(tasks):
        rel = task.get("relevance", {})
        relevant = set(nodes.loc[relevance_mask(nodes, rel), "filename"].astype(str).tolist())
        n_rel = len(relevant)
        task_id = task["id"]
        query = task["query"]
        family = task.get("family", "unassigned")
        if n_rel == 0:
            # Keep this row as a zero-relevance entry for accounting.
            all_metrics.append({
                "task_id": task_id, "query": query, "family": family,
                "method_name": "skipped_zero_relevance",
                "relevant_count": 0,
            })
            print(f"[{i+1}/{len(tasks)}] {task_id} ({family}): zero-relevance, skipped")
            continue

        q_mat = _embed_query(enc_matbert, query)
        q_min = _embed_query(enc_minilm, query)
        sims_mat = _semantic_sims(matbert_emb_norm, q_mat)
        sims_min = _semantic_sims(minilm_emb_norm, q_min)
        sem_mat_norm = _normalize(sims_mat)
        sem_min_norm = _normalize(sims_min)
        seed_idx_mat = _seeds_indices(sims_mat, SEED_TOP_K)
        seed_files_mat = nodes.iloc[seed_idx_mat]["filename"].astype(str).tolist()

        try:
            lex_scores = _normalize(_lexical_scores(query, docs_list))
        except Exception:
            lex_scores = np.zeros(len(nodes), dtype=np.float32)
        zero = np.zeros(len(nodes), dtype=np.float32)

        constraint_mask_arr = _build_constraints(query, nodes).to_numpy(dtype=bool)
        no_constraints = bool(constraint_mask_arr.all())

        def _record(method: str, score: np.ndarray, sem: np.ndarray, graph: np.ndarray,
                    lex: np.ndarray, latency: float) -> None:
            ranked = _build_ranked(nodes, sims_mat, sem, graph, lex, score, method, TOP_K_OUTPUT)
            ranked["task_id"] = task_id
            ranked["query"] = query
            ranked["family"] = family
            all_rankings.append(ranked)
            m = metrics_for_ranking(ranked, relevant, ks=KS)
            m.update({"task_id": task_id, "query": query, "family": family,
                      "method_name": method, "latency_seconds": latency,
                      "relevant_count": n_rel})
            all_metrics.append(m)

        t0 = time.time(); _record("lexical_bm25", lex_scores, zero, zero, lex_scores, time.time() - t0)
        t0 = time.time()
        df_filt = descriptor_filter_baseline(query, nodes, top_k=TOP_K_OUTPUT)
        df_filt["task_id"] = task_id; df_filt["query"] = query; df_filt["family"] = family
        df_filt["method_name"] = "descriptor_filter_baseline"
        all_rankings.append(df_filt)
        m = metrics_for_ranking(df_filt, relevant, ks=KS)
        m.update({"task_id": task_id, "query": query, "family": family,
                  "method_name": "descriptor_filter_baseline",
                  "latency_seconds": time.time() - t0, "relevant_count": n_rel})
        all_metrics.append(m)

        t0 = time.time(); _record("vector_only_minilm", sem_min_norm, zero, zero, zero, time.time() - t0)
        t0 = time.time(); _record("vector_only_matbert", sem_mat_norm, sem_mat_norm, zero, zero, time.time() - t0)

        graph_v_all_mat = _normalize(_graph_propagation(seed_files_mat, g_matbert, files_list))
        for lam in (0.7, 0.9):
            t0 = time.time()
            score = lam * sem_mat_norm + (1 - lam) * graph_v_all_mat
            _record(f"hybrid_matbert_lambda_{lam}", score, sem_mat_norm, graph_v_all_mat, zero, time.time() - t0)

        if not no_constraints:
            lam = 0.9
            t0 = time.time()
            score = lam * sem_mat_norm + (1 - lam) * graph_v_all_mat
            score_masked = np.where(constraint_mask_arr, score, -np.inf)
            sem_masked = np.where(constraint_mask_arr, sem_mat_norm, -np.inf)
            graph_masked = np.where(constraint_mask_arr, graph_v_all_mat, -np.inf)
            _record(f"constrained_hybrid_matbert_lambda_{lam}", score_masked,
                    sem_masked, graph_masked, zero, time.time() - t0)

            t0 = time.time()
            constrained_sims = np.where(constraint_mask_arr, sims_mat, -np.inf)
            seed_idx_c = _seeds_indices(constrained_sims, SEED_TOP_K)
            seed_files_c = nodes.iloc[seed_idx_c]["filename"].astype(str).tolist()
            graph_v_c = _normalize(_graph_propagation(seed_files_c, g_matbert, files_list))
            score_c = lam * sem_mat_norm + (1 - lam) * graph_v_c
            score_c_masked = np.where(constraint_mask_arr, score_c, -np.inf)
            sem_c_masked = np.where(constraint_mask_arr, sem_mat_norm, -np.inf)
            graph_c_masked = np.where(constraint_mask_arr, graph_v_c, -np.inf)
            _record(f"constrained_hybrid_matbert_seedinC_lambda_{lam}",
                    score_c_masked, sem_c_masked, graph_c_masked, zero,
                    time.time() - t0)
        else:
            for variant in (f"constrained_hybrid_matbert_lambda_0.9",
                            f"constrained_hybrid_matbert_seedinC_lambda_0.9"):
                t0 = time.time()
                score = 0.9 * sem_mat_norm + 0.1 * graph_v_all_mat
                _record(variant, score, sem_mat_norm, graph_v_all_mat, zero, time.time() - t0)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_global
            rate = (i + 1) / elapsed
            eta = (len(tasks) - (i + 1)) / max(rate, 1e-6)
            print(f"[{i+1}/{len(tasks)}] elapsed={elapsed:.1f}s, "
                  f"rate={rate:.2f} tasks/s, ETA={eta:.1f}s")

    rankings_df = pd.concat(all_rankings, ignore_index=True) if all_rankings else pd.DataFrame()
    metrics_df = pd.DataFrame(all_metrics)
    scored = metrics_df[metrics_df["method_name"] != "skipped_zero_relevance"].copy()
    summary_df = (scored
                  .groupby("method_name", as_index=False)
                  .mean(numeric_only=True)
                  .sort_values("nDCG@10", ascending=False))

    rankings_df.to_csv(OUT_DIR / "all_rankings.csv", index=False)
    metrics_df.to_csv(OUT_DIR / "metrics_by_task.csv", index=False)
    summary_df.to_csv(OUT_DIR / "metrics_summary.csv", index=False)
    print(f"Wrote {OUT_DIR}/{{all_rankings,metrics_by_task,metrics_summary}}.csv")
    print(f"Scored tasks: {scored['task_id'].nunique()}; "
          f"zero-relevance skipped: "
          f"{(metrics_df['method_name'] == 'skipped_zero_relevance').sum()}")


if __name__ == "__main__":
    run()
