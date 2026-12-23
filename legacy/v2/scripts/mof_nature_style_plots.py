import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "navy": "#0B1F3A",
    "blue": "#2F6BBA",
    "teal": "#1B9A8A",
    "orange": "#E9783A",
    "gray": "#A7A9AC",
    "light_gray": "#EDEDED",
}


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "savefig.dpi": 600,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def save(fig, base: Path):
    fig.tight_layout()
    fig.savefig(base.with_suffix(".pdf"), dpi=600, facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


def short_method(x: str) -> str:
    maps = {
        "constrained_hybrid_minilm_lambda_0.9": "Constrained hybrid MiniLM λ=0.9",
        "constrained_hybrid_minilm_lambda_0.7": "Constrained hybrid MiniLM λ=0.7",
        "constrained_hybrid_matbert_lambda_0.9": "Constrained hybrid MatBERT λ=0.9",
        "hybrid_matbert_lambda_0.7": "Hybrid MatBERT λ=0.7",
        "hybrid_minilm_lambda_0.9": "Hybrid MiniLM λ=0.9",
        "vector_only_minilm": "Vector-only MiniLM",
        "vector_only_matbert": "Vector-only MatBERT",
        "lexical_bm25": "Lexical BM25",
        "graph_only_minilm": "Graph-only MiniLM",
        "descriptor_filter_baseline": "Descriptor filter",
        "hybrid_minilm_lambda_0.3": "Hybrid MiniLM λ=0.3",
        "hybrid_minilm_lambda_0.5": "Hybrid MiniLM λ=0.5",
        "hybrid_matbert_lambda_0.9": "Hybrid MatBERT λ=0.9",
    }
    return maps.get(x, x.replace("_", " "))


def main():
    set_style()
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = Path("outputs/tables")
    tab_dir.mkdir(parents=True, exist_ok=True)

    enriched = pd.read_csv("data/processed/2019-ASR_with_names.csv")
    ms = pd.read_csv("outputs/benchmarks/metrics_summary.csv")

    # A) name source distribution (horizontal)
    name_map = {
        "filename_CSD_direct": "filename CSD",
        "Matched_CSD": "matched CSD",
        "filename_raw_filename": "raw filename",
        "filename_DOI_accession": "DOI accession",
        "filename_DOI_SI": "DOI SI",
    }
    ns = enriched["name_source"].value_counts().rename(index=name_map).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.barh(ns.index, ns.values, color=PALETTE["blue"])
    for y, v in enumerate(ns.values):
        ax.text(v + ns.max() * 0.01, y, f"{int(v)}", va="center", fontsize=7)
    ax.set_xlabel("Count")
    save(fig, fig_dir / "fig_name_source_distribution")

    # B) PLD distribution ordered
    order = ["nonporous", "small-pore", "medium-pore", "large-pore"]
    pld = (
        enriched["PLD_class"]
        .value_counts()
        .reindex(order)
        .fillna(0)
        .astype(int)
    )
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    bars = ax.bar(
        pld.index,
        pld.values,
        color=[PALETTE["teal"], "#289f95", "#3ca8a0", "#56b7af"],
    )
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(pld.values) * 0.01,
            f"{int(b.get_height())}",
            ha="center",
            fontsize=7,
        )
    ax.set_ylabel("Count")
    save(fig, fig_dir / "fig_pld_distribution")

    # C) primary metal distribution
    pm = enriched["primary_metal"].value_counts().head(15).sort_values()
    colors = [PALETTE["orange"] if m == "Cu" else PALETTE["gray"] for m in pm.index]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.barh(pm.index, pm.values, color=colors)
    for y, v in enumerate(pm.values):
        ax.text(v + pm.max() * 0.01, y, f"{int(v)}", va="center", fontsize=7)
    ax.set_xlabel("Count")
    save(fig, fig_dir / "fig_primary_metal_distribution")

    # D) graph degree distribution log histogram
    dd = pd.read_csv("outputs/graph/minilm/degree_distribution.csv")
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    bins = np.logspace(np.log10(max(1, dd["degree"].min())), np.log10(dd["degree"].max()), 25)
    ax.hist(dd["degree"], bins=bins, color=PALETTE["navy"], alpha=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Number of MOFs")
    ax.grid(axis="y", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_graph_degree_distribution")

    # E) community size rank-size curve
    comm = pd.read_csv("outputs/graph/minilm/node_communities.csv")
    cs = comm["community_id"].value_counts().sort_values(ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    ax.plot(np.arange(1, len(cs) + 1), cs.values, color=PALETTE["teal"], marker="o", markersize=2.5, linewidth=1)
    ax.set_xlabel("Community rank")
    ax.set_ylabel("Community size")
    ax.set_yscale("log")
    ax.grid(axis="y", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_community_size_distribution")

    # F) baseline comparison
    keep = [
        "constrained_hybrid_minilm_lambda_0.9",
        "constrained_hybrid_minilm_lambda_0.7",
        "constrained_hybrid_matbert_lambda_0.9",
        "descriptor_filter_baseline",
        "hybrid_matbert_lambda_0.7",
        "hybrid_minilm_lambda_0.9",
        "vector_only_minilm",
        "vector_only_matbert",
        "lexical_bm25",
        "graph_only_minilm",
    ]
    b = ms[ms["method_name"].isin(keep)].copy().sort_values("nDCG@10")
    b["label"] = b["method_name"].map(short_method)
    colors = [PALETTE["orange"] if m == "constrained_hybrid_minilm_lambda_0.9" else PALETTE["blue"] for m in b["method_name"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(b["label"], b["nDCG@10"], color=colors)
    for y, v in enumerate(b["nDCG@10"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("nDCG@10")
    ax.grid(axis="x", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_baseline_comparison_ndcg")

    # G) constrained retrieval comparison
    gkeep = [
        "descriptor_filter_baseline",
        "vector_only_minilm",
        "graph_only_minilm",
        "hybrid_minilm_lambda_0.9",
        "constrained_hybrid_minilm_lambda_0.9",
        "constrained_hybrid_matbert_lambda_0.9",
    ]
    g = ms[ms["method_name"].isin(gkeep)].copy().sort_values("nDCG@10")
    g["label"] = g["method_name"].map(short_method)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bars = ax.barh(g["label"], g["nDCG@10"], color=[PALETTE["teal"] if "constrained_hybrid" in m else PALETTE["gray"] for m in g["method_name"]])
    ax.scatter(g["Precision@10"], np.arange(len(g)), color=PALETTE["orange"], s=14, label="P@10 marker")
    for y, v in enumerate(g["nDCG@10"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("nDCG@10")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_constrained_retrieval_comparison")

    # H) lambda ablation (unconstrained + constrained)
    uncon = ms[ms["method_name"].isin(
        [
            "hybrid_minilm_lambda_0.3",
            "hybrid_minilm_lambda_0.5",
            "hybrid_minilm_lambda_0.7",
            "hybrid_minilm_lambda_0.9",
        ]
    )].copy()
    uncon["lambda"] = uncon["method_name"].str.extract(r"lambda_(0\\.\\d|1\\.0)").astype(float)
    uncon = uncon.sort_values("lambda")

    cons = ms[ms["method_name"].isin(
        [
            "constrained_hybrid_minilm_lambda_0.7",
            "constrained_hybrid_minilm_lambda_0.9",
        ]
    )].copy()
    cons["lambda"] = cons["method_name"].str.extract(r"lambda_(0\\.\\d|1\\.0)").astype(float)
    cons = cons.sort_values("lambda")

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(uncon["lambda"], uncon["nDCG@10"], color=PALETTE["blue"], marker="o", linewidth=1.4, label="nDCG@10 (hybrid)")
    ax.plot(uncon["lambda"], uncon["Precision@10"], color=PALETTE["orange"], marker="s", linewidth=1.4, label="P@10 (hybrid)")
    if len(cons):
        ax.plot(cons["lambda"], cons["nDCG@10"], color=PALETTE["teal"], marker="o", linewidth=1.8, linestyle="--", label="nDCG@10 (constrained)")
        ax.plot(cons["lambda"], cons["Precision@10"], color="#c95a3a", marker="s", linewidth=1.8, linestyle="--", label="P@10 (constrained)")
    ax.axvline(0.9, color=PALETTE["gray"], linestyle="--", linewidth=1)
    ymax = max(uncon["nDCG@10"].max(), uncon["Precision@10"].max(), cons["nDCG@10"].max() if len(cons) else 0, cons["Precision@10"].max() if len(cons) else 0)
    ax.text(0.905, ymax * 0.97, "best λ=0.9", fontsize=7)
    ax.set_xlabel("λ")
    ax.set_ylabel("Metric value")
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_xlim(0.28, 0.92)
    ax.set_ylim(0.15, 0.70)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.grid(axis="y", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_lambda_ablation")

    # I) embedding comparison grouped bars
    pairs = [
        ("vector_only_minilm", "vector_only_matbert", "Vector-only"),
        ("hybrid_minilm_lambda_0.9", "hybrid_matbert_lambda_0.9", "Hybrid λ=0.9"),
        ("constrained_hybrid_minilm_lambda_0.9", "constrained_hybrid_matbert_lambda_0.9", "Constrained λ=0.9"),
    ]
    rows = []
    for mn, mb, lab in pairs:
        r1 = ms[ms["method_name"] == mn]
        r2 = ms[ms["method_name"] == mb]
        if len(r1) and len(r2):
            rows.append((lab, float(r1["nDCG@10"].iloc[0]), float(r2["nDCG@10"].iloc[0])))
    if rows:
        idx = np.arange(len(rows))
        w = 0.36
        fig, ax = plt.subplots(figsize=(5.4, 3.1))
        ax.bar(idx - w / 2, [r[1] for r in rows], width=w, color=PALETTE["blue"], label="MiniLM")
        ax.bar(idx + w / 2, [r[2] for r in rows], width=w, color=PALETTE["teal"], label="MatBERT")
        ax.set_xticks(idx)
        ax.set_xticklabels([r[0] for r in rows])
        ax.set_ylabel("nDCG@10")
        ax.legend(frameon=False)
        ax.grid(axis="y", color=PALETTE["light_gray"], linewidth=0.7)
        save(fig, fig_dir / "fig_embedding_comparison")

    # J) faithfulness
    raw = pd.read_csv("outputs/tables/table_llm_faithfulness_raw.csv")
    chk = pd.read_csv("outputs/tables/table_llm_faithfulness_checked.csv")
    raw_rate = float(raw["unsupported_claim"].mean()) if len(raw) else 0.0
    chk_rate = float(chk["unsupported_claim"].mean()) if len(chk) else 0.0
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.bar(["Raw", "Checked"], [raw_rate, chk_rate], color=["#c95a3a", PALETTE["teal"]])
    ax.set_ylim(0, 1.05)
    for i, v in enumerate([raw_rate, chk_rate]):
        ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_ylabel("Unsupported-claim rate")
    save(fig, fig_dir / "fig_llm_faithfulness_raw_vs_checked")

    # K) runtime profile
    runtime = pd.read_csv("outputs/tables/table_runtime_profile.csv")
    rename = {
        "embedding_minilm": "MiniLM embedding",
        "embedding_matbert": "MatBERT embedding",
        "graph_build": "graph build",
        "benchmark_mean_query": "mean benchmark query",
    }
    runtime["Stage"] = runtime["Stage"].replace(rename)
    runtime = runtime.sort_values("Runtime_s")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.barh(runtime["Stage"], runtime["Runtime_s"], color=PALETTE["navy"])
    for y, v in enumerate(runtime["Runtime_s"]):
        ax.text(v + max(runtime["Runtime_s"]) * 0.01, y, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("Runtime (s)")
    ax.grid(axis="x", color=PALETTE["light_gray"], linewidth=0.7)
    save(fig, fig_dir / "fig_runtime_profile")


if __name__ == "__main__":
    main()
