"""Bootstrap confidence intervals and graph-neighbor contribution analysis
over the per-task benchmark-v2 results.

Inputs (existing, unmodified):
  - outputs/benchmarks/metrics_by_task.csv (per-task metrics for every method)
  - outputs/benchmarks/forge_query_benchmark_v2.json (task family map; 34 defs)
  - outputs/tables/table_main_provenance_evidence_results.csv (family-level
    provenance / neighborhood diagnostics)

Outputs:
  - outputs/reports/bootstrap_ci_benchmark_v2.csv
  - outputs/reports/bootstrap_delta_ci_benchmark_v2.csv
  - outputs/reports/bootstrap_ci_summary.md
  - outputs/reports/graph_contribution_per_method.csv
  - outputs/reports/graph_contribution_by_family.csv
  - outputs/reports/graph_contribution_summary.md

Notes:
  - 32 tasks are scored (34 benchmark definitions; 2 nonporous-OMS tasks have
    no relevant items and contribute zero metric mass to all methods).
  - Bootstrap uses 10,000 resamples with seed 42, percentile 95% CIs.
  - Paired bootstrap CIs use the same task indices for both methods.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BOOT = 10_000
METRICS = ["Precision@10", "nDCG@10", "Hit@10", "latency_seconds"]

MAIN_METHODS = [
    "constrained_hybrid_matbert_lambda_0.9",
    "vector_only_matbert",
    "hybrid_matbert_lambda_0.9",
    "lexical_bm25",
    "descriptor_filter_baseline",
    "constrained_hybrid_minilm_lambda_0.7",
]

DELTA_PAIRS = [
    ("constrained_hybrid_matbert_lambda_0.9", "vector_only_matbert"),
    ("constrained_hybrid_matbert_lambda_0.9", "descriptor_filter_baseline"),
    ("constrained_hybrid_matbert_lambda_0.9", "lexical_bm25"),
    ("hybrid_matbert_lambda_0.9", "vector_only_matbert"),
    ("constrained_hybrid_matbert_lambda_0.9", "hybrid_matbert_lambda_0.9"),
]

GRAPH_METHODS_VS_VECTOR = {
    "constrained_hybrid_matbert_lambda_0.9": "vector_only_matbert",
    "hybrid_matbert_lambda_0.9": "vector_only_matbert",
    "hybrid_matbert_lambda_0.7": "vector_only_matbert",
}


def _load_inputs():
    df = pd.read_csv("outputs/benchmarks/metrics_by_task.csv")
    bench = json.loads(Path("outputs/benchmarks/forge_query_benchmark_v2.json").read_text())
    fam_map = {t["id"]: t["family"] for t in bench["tasks"]}
    df["family"] = df["task_id"].map(fam_map)
    return df, fam_map


def _wide(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Pivot to (task_id x method) matrix for one metric."""
    return df.pivot(index="task_id", columns="method_name", values=metric)


def _bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """Return (mean, 2.5%, 97.5%) percentile CI of the mean by task-level bootstrap."""
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def _paired_bootstrap_delta_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """Paired-task bootstrap CI for delta = a - b."""
    delta = a - b
    n = len(delta)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = delta[idx].mean(axis=1)
    return float(delta.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def run_bootstrap(df: pd.DataFrame, out_dir: Path) -> dict:
    rng = np.random.default_rng(SEED)
    methods = sorted(df["method_name"].unique())
    rows = []
    for metric in METRICS:
        wide = _wide(df, metric).reindex(columns=methods).fillna(0.0)
        for m in methods:
            vals = wide[m].to_numpy(dtype=float)
            mean, lo, hi = _bootstrap_mean_ci(vals, rng)
            rows.append(
                {"method_name": m, "metric": metric, "mean": mean, "ci_lo": lo, "ci_hi": hi, "n_tasks": len(vals)}
            )
    ci_df = pd.DataFrame(rows)
    ci_df.to_csv(out_dir / "bootstrap_ci_benchmark_v2.csv", index=False)

    delta_rows = []
    for metric in METRICS:
        wide = _wide(df, metric).reindex(columns=methods).fillna(0.0)
        for m_a, m_b in DELTA_PAIRS:
            a = wide[m_a].to_numpy(dtype=float)
            b = wide[m_b].to_numpy(dtype=float)
            mean, lo, hi = _paired_bootstrap_delta_ci(a, b, rng)
            delta_rows.append(
                {
                    "method_a": m_a,
                    "method_b": m_b,
                    "metric": metric,
                    "delta_mean": mean,
                    "delta_ci_lo": lo,
                    "delta_ci_hi": hi,
                    "n_tasks": len(a),
                }
            )
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out_dir / "bootstrap_delta_ci_benchmark_v2.csv", index=False)
    return {"ci": ci_df, "delta": delta_df, "methods": methods}


def _fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write_bootstrap_summary(boot: dict, out_dir: Path) -> None:
    ci = boot["ci"]
    delta = boot["delta"]
    lines = []
    lines.append("# Bootstrap confidence intervals (benchmark-v2)\n")
    lines.append(
        "Task-level bootstrap with 10,000 resamples, seed 42, 95% percentile intervals. "
        "Bootstrap is performed over the 32 scored benchmark-v2 tasks (the 34 task "
        "definitions include 2 nonporous-OMS tasks with no relevant items, which "
        "contribute zero metric mass to all methods).\n"
    )
    lines.append("## Main methods\n")
    lines.append("| Method | P@10 [95% CI] | nDCG@10 [95% CI] | Hit@10 [95% CI] | Latency (s) [95% CI] |")
    lines.append("|---|---|---|---|---|")
    for m in MAIN_METHODS:
        row = {metric: ci[(ci.method_name == m) & (ci.metric == metric)].iloc[0] for metric in METRICS}
        lines.append(
            "| {m} | {p} | {n} | {h} | {l} |".format(
                m=m,
                p=_fmt_ci(row["Precision@10"]["mean"], row["Precision@10"]["ci_lo"], row["Precision@10"]["ci_hi"]),
                n=_fmt_ci(row["nDCG@10"]["mean"], row["nDCG@10"]["ci_lo"], row["nDCG@10"]["ci_hi"]),
                h=_fmt_ci(row["Hit@10"]["mean"], row["Hit@10"]["ci_lo"], row["Hit@10"]["ci_hi"]),
                l=_fmt_ci(
                    row["latency_seconds"]["mean"],
                    row["latency_seconds"]["ci_lo"],
                    row["latency_seconds"]["ci_hi"],
                ),
            )
        )
    lines.append("\n## Paired bootstrap deltas (a - b)\n")
    lines.append("| A vs B | metric | delta [95% CI] |")
    lines.append("|---|---|---|")
    for _, r in delta.iterrows():
        lines.append(
            "| {a} vs {b} | {m} | {ci} |".format(
                a=r.method_a, b=r.method_b, m=r.metric,
                ci=_fmt_ci(r.delta_mean, r.delta_ci_lo, r.delta_ci_hi),
            )
        )
    Path(out_dir / "bootstrap_ci_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_graph_contribution(df: pd.DataFrame, out_dir: Path) -> dict:
    rng = np.random.default_rng(SEED + 1)
    methods_with_graph = list(GRAPH_METHODS_VS_VECTOR.keys())
    fam_rows = []
    per_method_rows = []

    for m, baseline in GRAPH_METHODS_VS_VECTOR.items():
        for metric in ["nDCG@10", "Hit@10", "Precision@10"]:
            wide = _wide(df, metric).reindex(columns=[m, baseline]).fillna(0.0)
            a = wide[m].to_numpy(dtype=float)
            b = wide[baseline].to_numpy(dtype=float)
            mean, lo, hi = _paired_bootstrap_delta_ci(a, b, rng)
            n_pos = int((a - b > 0).sum())
            n_neg = int((a - b < 0).sum())
            n_zero = int((a - b == 0).sum())
            per_method_rows.append(
                {
                    "method": m,
                    "baseline": baseline,
                    "metric": metric,
                    "delta_mean": mean,
                    "delta_ci_lo": lo,
                    "delta_ci_hi": hi,
                    "tasks_with_positive_delta": n_pos,
                    "tasks_with_negative_delta": n_neg,
                    "tasks_with_zero_delta": n_zero,
                    "n_tasks": len(a),
                }
            )

        # Per family
        df_m = df[df.method_name.isin([m, baseline])]
        pivot = df_m.pivot_table(index=["task_id", "family"], columns="method_name", values="nDCG@10").reset_index()
        if baseline in pivot.columns and m in pivot.columns:
            pivot["delta_nDCG10"] = pivot[m] - pivot[baseline]
            grp = (
                pivot.groupby("family")
                .agg(
                    n_tasks=("task_id", "count"),
                    mean_delta_nDCG10=("delta_nDCG10", "mean"),
                    median_delta_nDCG10=("delta_nDCG10", "median"),
                    pos_delta_count=("delta_nDCG10", lambda s: int((s > 0).sum())),
                    neg_delta_count=("delta_nDCG10", lambda s: int((s < 0).sum())),
                )
                .reset_index()
            )
            grp.insert(0, "method", m)
            grp.insert(1, "baseline", baseline)
            fam_rows.append(grp)

    per_method = pd.DataFrame(per_method_rows)
    per_method.to_csv(out_dir / "graph_contribution_per_method.csv", index=False)
    fam_df = pd.concat(fam_rows, ignore_index=True) if fam_rows else pd.DataFrame()
    fam_df.to_csv(out_dir / "graph_contribution_by_family.csv", index=False)

    return {"per_method": per_method, "by_family": fam_df, "methods": methods_with_graph}


def _provenance_summary() -> pd.DataFrame:
    p = Path("outputs/tables/table_main_provenance_evidence_results.csv")
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    if "Family" in df.columns and "family" not in df.columns:
        df = df.rename(columns={"Family": "family"})
    keep = ["family", "ProvenanceCoverage@10", "MeanNeighbors@10"]
    keep = [c for c in keep if c in df.columns]
    return df[keep] if keep else df


def write_graph_contribution_summary(g: dict, out_dir: Path) -> None:
    per = g["per_method"]
    fam = g["by_family"]
    prov = _provenance_summary()
    lines = []
    lines.append("# Graph-neighbor contribution beyond vector-only retrieval\n")
    lines.append(
        "Paired per-task comparisons of methods that combine semantic and graph-neighbor "
        "scoring against vector-only MatBERT, over the same 32 scored benchmark-v2 tasks. "
        "Paired-bootstrap CIs use 10,000 resamples (seed 43).\n"
    )
    lines.append("## Aggregate deltas vs vector-only MatBERT\n")
    lines.append("| Method | metric | delta_mean | 95% CI | tasks (+ / - / =) |")
    lines.append("|---|---|---|---|---|")
    for _, r in per.iterrows():
        lines.append(
            "| {m} | {met} | {dm:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p} / {n} / {z} |".format(
                m=r.method,
                met=r.metric,
                dm=r.delta_mean,
                lo=r.delta_ci_lo,
                hi=r.delta_ci_hi,
                p=r.tasks_with_positive_delta,
                n=r.tasks_with_negative_delta,
                z=r.tasks_with_zero_delta,
            )
        )

    lines.append("\n## Per-family delta nDCG@10 (vs vector-only MatBERT)\n")
    if not fam.empty:
        lines.append("| Method | Family | n | mean delta nDCG@10 | median | tasks(+) | tasks(-) |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in fam.iterrows():
            lines.append(
                "| {m} | {f} | {n} | {mean:+.3f} | {med:+.3f} | {p} | {neg} |".format(
                    m=r.method, f=r.family, n=r.n_tasks,
                    mean=r.mean_delta_nDCG10, med=r.median_delta_nDCG10,
                    p=r.pos_delta_count, neg=r.neg_delta_count,
                )
            )

    if not prov.empty:
        lines.append("\n## Family-level provenance coverage and mean neighbors\n")
        lines.append("| Family | ProvenanceCoverage@10 | MeanNeighbors@10 |")
        lines.append("|---|---|---|")
        for _, r in prov.iterrows():
            lines.append(
                f"| {r['family']} | {float(r.get('ProvenanceCoverage@10', float('nan'))):.3f} | {float(r.get('MeanNeighbors@10', float('nan'))):.3f} |"
            )

    Path(out_dir / "graph_contribution_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, _ = _load_inputs()
    boot = run_bootstrap(df, out_dir)
    write_bootstrap_summary(boot, out_dir)

    g = run_graph_contribution(df, out_dir)
    write_graph_contribution_summary(g, out_dir)

    print("Wrote:")
    for fn in [
        "bootstrap_ci_benchmark_v2.csv",
        "bootstrap_delta_ci_benchmark_v2.csv",
        "bootstrap_ci_summary.md",
        "graph_contribution_per_method.csv",
        "graph_contribution_by_family.csv",
        "graph_contribution_summary.md",
    ]:
        print(f"  outputs/reports/{fn}")


if __name__ == "__main__":
    main()
