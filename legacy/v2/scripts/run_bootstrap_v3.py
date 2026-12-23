"""Bootstrap CIs and paired-delta CIs for benchmark-v3.

Mirrors the v2 procedure:
  - 10,000 task-level bootstrap resamples for each method/metric.
  - 95% percentile CIs for the mean.
  - Paired-difference CIs for selected method pairs.

Outputs:
  outputs/reports/bootstrap_ci_benchmark_v3.csv
  outputs/reports/bootstrap_delta_ci_benchmark_v3.csv
  outputs/reports/bootstrap_v3_summary.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 10_000
SEED_MEAN = 42
SEED_DELTA = 43
METRICS = ["Precision@10", "nDCG@10", "Hit@10", "latency_seconds"]
PAIRS = [
    ("constrained_hybrid_matbert_lambda_0.9", "descriptor_filter_baseline"),
    ("constrained_hybrid_matbert_lambda_0.9", "vector_only_matbert"),
    ("constrained_hybrid_matbert_lambda_0.9", "lexical_bm25"),
    ("constrained_hybrid_matbert_lambda_0.9", "hybrid_matbert_lambda_0.9"),
    ("constrained_hybrid_matbert_lambda_0.9", "constrained_hybrid_matbert_seedinC_lambda_0.9"),
    ("hybrid_matbert_lambda_0.7", "vector_only_matbert"),
    ("hybrid_matbert_lambda_0.9", "vector_only_matbert"),
]


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_delta_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    m = pd.read_csv("outputs/benchmarks/v3/metrics_by_task.csv")
    m = m[m["method_name"] != "skipped_zero_relevance"].copy()
    methods = sorted(m["method_name"].unique())

    rows = []
    for meth in methods:
        sub = m[m["method_name"] == meth].sort_values("task_id")
        for k in METRICS:
            vals = pd.to_numeric(sub[k], errors="coerce").dropna().to_numpy()
            mean, lo, hi = _bootstrap_mean_ci(vals, N_BOOT, SEED_MEAN)
            rows.append({"method_name": meth, "metric": k, "mean": mean,
                         "ci_lo": lo, "ci_hi": hi, "n_tasks": len(vals)})
    ci_df = pd.DataFrame(rows)
    ci_df.to_csv("outputs/reports/bootstrap_ci_benchmark_v3.csv", index=False)

    pivot = m.pivot_table(index="task_id", columns="method_name",
                          values=METRICS, aggfunc="mean")
    drows = []
    for (a, b) in PAIRS:
        for k in METRICS:
            try:
                pair = pivot[k][[a, b]].dropna()
            except KeyError:
                continue
            mean, lo, hi = _paired_delta_ci(
                pair[a].to_numpy(), pair[b].to_numpy(), N_BOOT, SEED_DELTA,
            )
            pos = int((pair[a] > pair[b]).sum())
            neg = int((pair[a] < pair[b]).sum())
            eq = int((pair[a] == pair[b]).sum())
            drows.append({"A": a, "B": b, "metric": k, "mean_delta": mean,
                          "ci_lo": lo, "ci_hi": hi, "n_pairs": len(pair),
                          "pos": pos, "neg": neg, "eq": eq})
    d_df = pd.DataFrame(drows)
    d_df.to_csv("outputs/reports/bootstrap_delta_ci_benchmark_v3.csv", index=False)

    lines = ["# Benchmark-v3 bootstrap summary", "",
             f"- {N_BOOT} task-level bootstrap resamples per (method, metric).",
             f"- Seeds: mean = {SEED_MEAN}, paired delta = {SEED_DELTA}.",
             f"- Scored tasks: {m['task_id'].nunique()}.",
             "",
             "## Mean nDCG@10 (95% CI)", ""]
    sub = ci_df[ci_df["metric"] == "nDCG@10"].sort_values("mean", ascending=False)
    for _, r in sub.iterrows():
        mean, lo, hi, n = float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"]), int(r["n_tasks"])
        lines.append(f"- `{r['method_name']}`: {mean:.3f} [{lo:.3f}, {hi:.3f}] (n={n})")

    lines += ["", "## Paired-delta nDCG@10 vs reference (95% CI)", ""]
    sub = d_df[d_df["metric"] == "nDCG@10"]
    for _, r in sub.iterrows():
        mean = float(r["mean_delta"]); lo = float(r["ci_lo"]); hi = float(r["ci_hi"])
        np_ = int(r["n_pairs"]); pos = int(r["pos"]); neg = int(r["neg"]); eq = int(r["eq"])
        lines.append(f"- `{r['A']}` vs `{r['B']}`: \u0394={mean:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                     f"(n_pairs={np_}, +{pos}/-{neg}/={eq})")

    Path("outputs/reports/bootstrap_v3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote outputs/reports/bootstrap_ci_benchmark_v3.csv")
    print("Wrote outputs/reports/bootstrap_delta_ci_benchmark_v3.csv")
    print("Wrote outputs/reports/bootstrap_v3_summary.md")


if __name__ == "__main__":
    main()
