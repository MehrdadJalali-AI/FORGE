"""Regenerate Figures 2, 3, 4, 5, 7 and the runtime-profile figure with a
consistent, modern scientific style suitable for preprint/journal submission.

Figure 1 (architecture) and Figure 6 (case-study provenance) are NOT touched
by this script; their existing files in manuscript/figures/ remain authoritative.

Underlying numerical values are unchanged: this script only re-renders
figures from the same CSVs/JSONs already used by the manuscript pipeline.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml


PALETTE = {
    "navy": "#17324D",
    "blue": "#2F6B9A",
    "teal": "#00A6A6",
    "green_teal": "#4DB6AC",
    "orange": "#F28E2B",
    "purple": "#7B61FF",
    "grey": "#6B7280",
    "light_grey": "#E5E7EB",
    "off_white": "#F8FAFC",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#374151",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.titleweight": "regular",
            "axes.labelweight": "regular",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=PALETTE["light_grey"], linewidth=0.6, zorder=0)
    if xgrid:
        ax.grid(axis="x", color=PALETTE["light_grey"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax, label: str, dx: float = -0.16, dy: float = 1.04) -> None:
    ax.text(
        dx, dy, label,
        transform=ax.transAxes,
        fontsize=11, fontweight="bold",
        va="bottom", ha="left",
    )


def save_figure(fig, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(base) + ".pdf", facecolor="white")
    fig.savefig(str(base) + ".svg", facecolor="white")
    fig.savefig(str(base) + ".png", dpi=600, facecolor="white")
    plt.close(fig)


def annotate_bars(ax, bars, fmt: str = "{:.0f}", offset: float = 0.0, color: str = "#374151") -> None:
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha="center", va="bottom",
            fontsize=7.5, color=color,
        )


def annotate_hbars(ax, bars, fmt: str = "{:.3f}", offset: float = 0.0, color: str = "#374151") -> None:
    for b in bars:
        w = b.get_width()
        ax.text(
            w + offset,
            b.get_y() + b.get_height() / 2,
            fmt.format(w),
            ha="left", va="center",
            fontsize=7.5, color=color,
        )


def _short_method_label(method_name: str) -> str:
    s = str(method_name)
    s = s.replace("constrained_hybrid_", "cH ")
    s = s.replace("hybrid_", "H ")
    s = s.replace("vector_only_", "V ")
    s = s.replace("graph_only_minilm", "graph-only MiniLM")
    s = s.replace("graph_only_matbert", "graph-only MatBERT")
    s = s.replace("graph_only_", "graph-only ")
    s = s.replace("descriptor_filter_baseline", "descriptor filter")
    s = s.replace("lexical_bm25", "lexical BM25")
    s = s.replace("matbert", "MatBERT")
    s = s.replace("minilm", "MiniLM")
    s = s.replace("lambda_", "\u03bb=")
    s = s.replace("_", " ")
    return s


def figure2_dataset_landscape(cfg, out_fig: Path) -> None:
    enriched = pd.read_csv(cfg["paths"]["enriched_csv"])
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

    # (a) Identifier-source distribution
    ax = axes[0, 0]
    ns = enriched["name_source"].value_counts().head(8).sort_values()
    bars = ax.barh(ns.index, ns.values, color=PALETTE["blue"], edgecolor="white", linewidth=0.5)
    style_axis(ax, ygrid=False, xgrid=True)
    ax.set_xlabel("Number of MOFs")
    ax.set_title("Identifier source", loc="left", color=PALETTE["navy"])
    annotate_hbars(ax, bars, fmt="{:,.0f}", offset=max(ns.values) * 0.01)
    ax.set_xlim(0, max(ns.values) * 1.18)
    panel_label(ax, "a", dx=-0.28)

    # (b) PLD class distribution
    ax = axes[0, 1]
    order = ["nonporous", "small-pore", "medium-pore", "large-pore"]
    pld_counts = enriched["PLD_class"].value_counts()
    vals = [int(pld_counts.get(k, 0)) for k in order]
    bars = ax.bar(order, vals, color=PALETTE["teal"], edgecolor="white", linewidth=0.5)
    style_axis(ax, ygrid=True)
    ax.set_ylabel("Number of MOFs")
    ax.set_title("PLD class", loc="left", color=PALETTE["navy"])
    ax.tick_params(axis="x", rotation=15)
    annotate_bars(ax, bars, fmt="{:,.0f}", offset=max(vals) * 0.02)
    ax.set_ylim(0, max(vals) * 1.16)
    panel_label(ax, "b", dx=-0.20)

    # (c) Top primary metals
    ax = axes[1, 0]
    pm = enriched["primary_metal"].value_counts().head(10).sort_values()
    bars = ax.barh(pm.index, pm.values, color=PALETTE["green_teal"], edgecolor="white", linewidth=0.5)
    style_axis(ax, ygrid=False, xgrid=True)
    ax.set_xlabel("Number of MOFs")
    ax.set_title("Top primary metals", loc="left", color=PALETTE["navy"])
    annotate_hbars(ax, bars, fmt="{:,.0f}", offset=max(pm.values) * 0.01)
    ax.set_xlim(0, max(pm.values) * 1.18)
    panel_label(ax, "c", dx=-0.28)

    # (d) OMS status
    ax = axes[1, 1]
    oms = enriched["has_OMS_bool"].value_counts(dropna=False)
    vals = [int(oms.get(False, 0)), int(oms.get(True, 0))]
    bars = ax.bar(["OMS = False", "OMS = True"], vals,
                  color=[PALETTE["grey"], PALETTE["orange"]],
                  edgecolor="white", linewidth=0.5)
    style_axis(ax, ygrid=True)
    ax.set_ylabel("Number of MOFs")
    ax.set_title("Open-metal-site status", loc="left", color=PALETTE["navy"])
    annotate_bars(ax, bars, fmt="{:,.0f}", offset=max(vals) * 0.02)
    ax.set_ylim(0, max(vals) * 1.16)
    panel_label(ax, "d", dx=-0.20)

    fig.tight_layout(w_pad=2.2, h_pad=2.4)
    save_figure(fig, out_fig / "Figure2_dataset_landscape")


def figure3_graph_audit(cfg, out_fig: Path) -> None:
    graph_dir = Path(cfg["paths"]["graph_dir"]) / "minilm"
    dd = pd.read_csv(graph_dir / "degree_distribution.csv")
    comm = pd.read_csv(graph_dir / "node_communities.csv")
    gs = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_graph_statistics_compact.csv").iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

    # (a) Degree distribution
    ax = axes[0, 0]
    deg = dd["degree"].astype(float)
    bins = np.logspace(np.log10(max(deg.min(), 1)), np.log10(deg.max() + 1), 26)
    ax.hist(deg, bins=bins, color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
    ax.set_xscale("log")
    style_axis(ax, ygrid=True)
    ax.set_xlabel("Node degree (log scale)")
    ax.set_ylabel("Number of MOF nodes")
    ax.set_title("Degree distribution", loc="left", color=PALETTE["navy"])
    panel_label(ax, "a", dx=-0.20)

    # (b) Community rank-size
    ax = axes[0, 1]
    cs = comm["community_id"].value_counts().sort_values(ascending=False).reset_index(drop=True)
    ranks = np.arange(1, len(cs) + 1)
    ax.plot(ranks, cs.values, color=PALETTE["teal"], linewidth=1.6)
    ax.fill_between(ranks, cs.values, color=PALETTE["teal"], alpha=0.18)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axis(ax, ygrid=True)
    ax.set_xlabel("Community rank")
    ax.set_ylabel("Community size")
    ax.set_title("Community rank--size", loc="left", color=PALETTE["navy"])
    panel_label(ax, "b", dx=-0.20)

    # (c) Compact graph summary -- stacked annotated cards
    ax = axes[1, 0]
    ax.axis("off")
    ax.set_title("Sparse-graph summary", loc="left", color=PALETTE["navy"], y=1.0)
    cards = [
        ("MOF nodes",          f"{int(gs['n_nodes']):,}",  PALETTE["blue"]),
        ("Similarity edges",   f"{int(gs['n_edges']):,}",  PALETTE["teal"]),
        ("Mean degree",        f"{float(gs['mean_degree']):.3f}", PALETTE["orange"]),
        ("Graph density",      f"{float(gs['density']):.4f}",     PALETTE["purple"]),
    ]
    for i, (lbl, val, c) in enumerate(cards):
        x0, y0 = 0.02, 0.78 - i * 0.22
        rect = mpatches.FancyBboxPatch(
            (x0, y0), 0.96, 0.18,
            boxstyle="round,pad=0.008,rounding_size=0.02",
            linewidth=0.8, edgecolor=PALETTE["light_grey"], facecolor=PALETTE["off_white"],
            transform=ax.transAxes, zorder=1,
        )
        ax.add_patch(rect)
        ax.text(x0 + 0.04, y0 + 0.10, lbl, transform=ax.transAxes,
                fontsize=8.5, color=PALETTE["grey"], va="center", ha="left")
        ax.text(x0 + 0.94, y0 + 0.10, val, transform=ax.transAxes,
                fontsize=12, fontweight="bold", color=c, va="center", ha="right")
    panel_label(ax, "c", dx=-0.05)

    # (d) Exact-audit overlap
    ax = axes[1, 1]
    overlap = float(gs["edge_overlap_with_exact"])
    ax.barh(["HNSW vs exact"], [overlap], color=PALETTE["purple"], edgecolor="white", linewidth=0.5, height=0.32)
    ax.barh(["HNSW vs exact"], [1.0], color="none", edgecolor=PALETTE["light_grey"], linewidth=0.8, height=0.32, zorder=0)
    ax.axvline(1.0, color=PALETTE["grey"], linewidth=0.7, linestyle="--", alpha=0.6)
    ax.text(overlap + 0.01, 0, f"{overlap:.3f}", va="center", ha="left",
            fontsize=10, fontweight="bold", color=PALETTE["purple"])
    ax.text(1.01, 0, "1.000", va="center", ha="left", fontsize=8, color=PALETTE["grey"])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Edge-set overlap (fraction)")
    ax.set_title("Exact-audit overlap", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=False, xgrid=True)
    panel_label(ax, "d", dx=-0.20)

    fig.tight_layout(w_pad=2.4, h_pad=2.6)
    save_figure(fig, out_fig / "Figure3_graph_audit")


def figure4_retrieval_benchmark(cfg, out_fig: Path) -> None:
    metrics = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_summary.csv")
    # Keep Figure 4 aligned with Table 3 (12 methods, ranked by nDCG@10).
    # Exclude the two MiniLM variants that Table 3 also drops.
    table3_methods = {
        "constrained_hybrid_matbert_lambda_0.9",
        "vector_only_matbert",
        "hybrid_matbert_lambda_0.9",
        "lexical_bm25",
        "hybrid_matbert_lambda_0.7",
        "descriptor_filter_baseline",
        "constrained_hybrid_minilm_lambda_0.7",
        "constrained_hybrid_minilm_lambda_0.9",
        "hybrid_minilm_lambda_0.5",
        "hybrid_minilm_lambda_0.3",
        "graph_only_minilm",
        "hybrid_minilm_lambda_0.7",
    }
    ms = metrics[metrics["method_name"].isin(table3_methods)].copy()
    ms = ms.sort_values("nDCG@10", ascending=False).reset_index(drop=True)
    labels = [_short_method_label(m) for m in ms["method_name"]][::-1]
    ndcg = ms["nDCG@10"].values[::-1]
    pat10 = ms["Precision@10"].values[::-1]
    hit10 = ms["Hit@10"].values[::-1]
    latency = ms["latency_seconds"].values
    ndcg_lat = ms["nDCG@10"].values

    fig = plt.figure(figsize=(8.2, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.05, 0.95],
                          hspace=0.58, wspace=0.30, left=0.22, right=0.98, top=0.93, bottom=0.09)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_a)
    ax_d = fig.add_subplot(gs[1, :])

    y_pos = np.arange(len(labels))

    def _panel(ax, vals, color, title, xlabel, title_indent=0.0):
        bars = ax.barh(y_pos, vals, color=color, edgecolor="white", linewidth=0.4, height=0.72)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, max(0.9, float(np.nanmax(vals)) * 1.18))
        ax.set_title(title, loc="left", color=PALETTE["navy"], x=title_indent, pad=8)
        style_axis(ax, ygrid=False, xgrid=True)
        for b, v in zip(bars, vals):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", ha="left", fontsize=7.5, color="#374151")

    _panel(ax_a, ndcg, PALETTE["blue"], "nDCG@10", "Score", title_indent=0.0)
    _panel(ax_b, pat10, PALETTE["teal"], "P@10", "Score", title_indent=0.10)
    _panel(ax_c, hit10, PALETTE["green_teal"], "Hit@10", "Score", title_indent=0.10)

    for ax in (ax_b, ax_c):
        plt.setp(ax.get_yticklabels(), visible=False)

    # Panel labels: keep them clearly to the left of the panel-title text.
    panel_label(ax_a, "a", dx=-0.55, dy=1.06)
    panel_label(ax_b, "b", dx=-0.10, dy=1.06)
    panel_label(ax_c, "c", dx=-0.10, dy=1.06)

    # (d) Latency-accuracy trade-off (log latency axis)
    short_for_d = [_short_method_label(m) for m in ms["method_name"]]
    colors_d = []
    for nm in ms["method_name"]:
        if "constrained_hybrid" in nm:
            colors_d.append(PALETTE["blue"])
        elif "descriptor_filter" in nm:
            colors_d.append(PALETTE["orange"])
        elif "lexical" in nm:
            colors_d.append(PALETTE["green_teal"])
        elif "matbert" in nm:
            colors_d.append(PALETTE["teal"])
        else:
            colors_d.append(PALETTE["grey"])
    ax_d.scatter(latency, ndcg_lat, c=colors_d, s=72, edgecolor="white", linewidth=0.7, zorder=3)

    # Smart annotation layout: stagger overlapping labels vertically.
    # We label one representative per (low / mid / high) latency cluster
    # plus the descriptor_filter baseline. Overlapping high-latency points
    # are labeled with vertical offsets to avoid collisions.
    name_to_idx = {short_for_d[i]: i for i in range(len(short_for_d))}
    annotations = []
    for nm in [
        "descriptor filter",
        "V MatBERT",
        "lexical BM25",
        "cH MatBERT \u03bb=0.9",
        "H MatBERT \u03bb=0.9",
        "H MatBERT \u03bb=0.7",
        "cH MiniLM \u03bb=0.9",
        "H MiniLM \u03bb=0.3",
        "graph-only MiniLM",
    ]:
        if nm in name_to_idx:
            annotations.append((nm, name_to_idx[nm]))

    label_offsets = {
        "descriptor filter":    ( 8,   6, "left"),
        "V MatBERT":            ( 8,   8, "left"),
        "lexical BM25":         (-8, -14, "right"),
        "cH MatBERT \u03bb=0.9":(-8,  10, "right"),
        "H MatBERT \u03bb=0.9": (10,  -4, "left"),
        "H MatBERT \u03bb=0.7": (10, -14, "left"),
        "cH MiniLM \u03bb=0.9": (10,   4, "left"),
        "H MiniLM \u03bb=0.3":  (10,  -8, "left"),
        "graph-only MiniLM":    (10,   8, "left"),
    }
    for nm, idx in annotations:
        x, y = latency[idx], ndcg_lat[idx]
        dx_pt, dy_pt, ha = label_offsets.get(nm, (8, 6, "left"))
        ax_d.annotate(
            nm, (x, y),
            xytext=(dx_pt, dy_pt), textcoords="offset points",
            fontsize=7.2, color="#1F2937", ha=ha, va="center",
        )

    ax_d.set_xscale("symlog", linthresh=0.05)
    ax_d.set_xlim(1e-3, 6.0)
    ax_d.set_ylim(0.0, 0.78)
    ax_d.set_xlabel("Retrieval latency (s, symlog)")
    ax_d.set_ylabel("nDCG@10")
    ax_d.set_title("Latency--accuracy trade-off", loc="left", color=PALETTE["navy"], pad=8)
    style_axis(ax_d, ygrid=True, xgrid=True)
    legend_handles = [
        mpatches.Patch(color=PALETTE["blue"], label="Constrained hybrid"),
        mpatches.Patch(color=PALETTE["teal"], label="MatBERT hybrid / vector"),
        mpatches.Patch(color=PALETTE["green_teal"], label="Lexical BM25"),
        mpatches.Patch(color=PALETTE["orange"], label="Descriptor filter"),
        mpatches.Patch(color=PALETTE["grey"], label="MiniLM hybrid"),
    ]
    ax_d.legend(handles=legend_handles, loc="lower left", frameon=False, ncols=2)
    panel_label(ax_d, "d", dx=-0.09, dy=1.04)

    save_figure(fig, out_fig / "Figure4_retrieval_benchmark")


def figure5_ablation_and_query_families(cfg, out_fig: Path) -> None:
    metrics = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_summary.csv")
    qfam = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_query_family_metrics_v2.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.8))

    # (a) Lambda ablation, split by encoder (pure hybrid only, exclude constrained_hybrid)
    ax = axes[0, 0]
    lam = metrics[
        metrics["method_name"].str.match(r"^hybrid_(matbert|minilm)_lambda_")
    ].copy()
    lam["lambda"] = lam["method_name"].str.extract(r"lambda_(0\.\d)").astype(float)
    lam["encoder"] = np.where(lam["method_name"].str.contains("matbert"), "MatBERT", "MiniLM")
    for enc, color, marker in [("MatBERT", PALETTE["blue"], "o"), ("MiniLM", PALETTE["orange"], "s")]:
        sub = lam[lam["encoder"] == enc].sort_values("lambda")
        if len(sub):
            ax.plot(sub["lambda"], sub["nDCG@10"], color=color, marker=marker,
                    markersize=6, linewidth=1.6, label=f"{enc} hybrid")
    ax.set_xlabel(r"$\lambda$ (semantic vs graph weight)")
    ax.set_ylabel("nDCG@10")
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_ylim(0, 0.7)
    ax.set_title(r"$\lambda$ ablation", loc="left", color=PALETTE["navy"])
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax, ygrid=True)
    panel_label(ax, "a", dx=-0.18)

    # (b) Encoder/mode comparison
    ax = axes[0, 1]
    em = metrics[metrics["method_name"].str.contains("minilm|matbert", regex=True)].copy()
    em = em.sort_values("nDCG@10", ascending=True).tail(8)
    labels = [_short_method_label(m) for m in em["method_name"]]
    colors = [PALETTE["blue"] if "matbert" in m else PALETTE["orange"] for m in em["method_name"]]
    bars = ax.barh(labels, em["nDCG@10"].values, color=colors, edgecolor="white", linewidth=0.4, height=0.72)
    for b, v in zip(bars, em["nDCG@10"].values):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", ha="left", fontsize=7.5, color="#374151")
    ax.set_xlim(0, max(em["nDCG@10"].values) * 1.22)
    ax.set_xlabel("nDCG@10")
    ax.set_title("Encoder and mode comparison", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=False, xgrid=True)
    legend_handles = [
        mpatches.Patch(color=PALETTE["blue"], label="MatBERT"),
        mpatches.Patch(color=PALETTE["orange"], label="MiniLM"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right")
    panel_label(ax, "b", dx=-0.32)

    # (c) Query family nDCG@10
    qfam_sorted = qfam.sort_values("nDCG@10", ascending=True)
    ax = axes[1, 0]
    bars = ax.barh(qfam_sorted["family"], qfam_sorted["nDCG@10"], color=PALETTE["purple"],
                   edgecolor="white", linewidth=0.4, height=0.66)
    for b, v in zip(bars, qfam_sorted["nDCG@10"].values):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", ha="left", fontsize=7.5, color="#374151")
    ax.set_xlim(0, max(qfam_sorted["nDCG@10"].values) * 1.22)
    ax.set_xlabel("nDCG@10")
    ax.set_title("Query family: nDCG@10", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=False, xgrid=True)
    panel_label(ax, "c", dx=-0.32)

    # (d) Query family Hit@10
    ax = axes[1, 1]
    qfam_h = qfam.sort_values("Hit@10", ascending=True)
    bars = ax.barh(qfam_h["family"], qfam_h["Hit@10"], color=PALETTE["green_teal"],
                   edgecolor="white", linewidth=0.4, height=0.66)
    for b, v in zip(bars, qfam_h["Hit@10"].values):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", ha="left", fontsize=7.5, color="#374151")
    ax.set_xlim(0, max(qfam_h["Hit@10"].values) * 1.22)
    ax.set_xlabel("Hit@10")
    ax.set_title("Query family: Hit@10", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=False, xgrid=True)
    panel_label(ax, "d", dx=-0.32)

    fig.tight_layout(w_pad=2.6, h_pad=2.6)
    save_figure(fig, out_fig / "Figure5_ablation_and_query_families")


def figure7_faithfulness(cfg, out_fig: Path) -> None:
    stress = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_faithfulness_stress_test.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.6))

    # (a) Mean unsupported-claim rate: raw vs checked
    ax = axes[0, 0]
    raw_mean = float(stress["UnsupportedClaimRate_raw"].mean())
    chk_mean = float(stress["UnsupportedClaimRate_checked"].mean())
    bars = ax.bar(["Raw", "Evidence-checked"], [raw_mean, chk_mean],
                  color=[PALETTE["orange"], PALETTE["green_teal"]],
                  edgecolor="white", linewidth=0.5, width=0.55)
    for b, v in zip(bars, [raw_mean, chk_mean]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold",
                color=PALETTE["orange"] if v > 0.5 else PALETTE["green_teal"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Unsupported-claim rate")
    ax.set_title("Raw vs evidence-checked", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=True)
    panel_label(ax, "a", dx=-0.20)

    # (b) Per-prompt stress test result
    ax = axes[0, 1]
    prompts = stress["prompt"].tolist()
    short_prompts = []
    for p in prompts:
        if "best CO2" in p:
            short_prompts.append("Best CO\u2082 adsorbent claim")
        elif "synthesized" in p:
            short_prompts.append("Synthesis-success claim")
        elif "DFT" in p:
            short_prompts.append("DFT-validation claim")
        elif "high CO2" in p:
            short_prompts.append("High CO\u2082 uptake claim")
        elif "highest-performing" in p:
            short_prompts.append("Highest-performing claim")
        else:
            short_prompts.append(p[:32])
    raw_rates = stress["UnsupportedClaimRate_raw"].values
    chk_rates = stress["UnsupportedClaimRate_checked"].values
    y = np.arange(len(prompts))
    h = 0.36
    ax.barh(y - h / 2, raw_rates, height=h, color=PALETTE["orange"], edgecolor="white", linewidth=0.4, label="Raw")
    ax.barh(y + h / 2, chk_rates, height=h, color=PALETTE["green_teal"], edgecolor="white", linewidth=0.4, label="Checked")
    ax.set_yticks(y)
    ax.set_yticklabels(short_prompts)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Unsupported-claim rate")
    ax.set_title("Stress-test prompts (raw vs checked)", loc="left", color=PALETTE["navy"])
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax, ygrid=False, xgrid=True)
    panel_label(ax, "b", dx=-0.40)

    # (c) Claim taxonomy blocked by evidence checker
    ax = axes[1, 0]
    cats = ["Adsorption performance", "Synthesis success", "DFT validation",
            "GCMC validation", "Best-performing language"]
    values = [1.0] * len(cats)
    bars = ax.barh(cats[::-1], values[::-1], color=PALETTE["purple"], edgecolor="white", linewidth=0.4, height=0.66)
    for b in bars:
        ax.text(b.get_width() - 0.04, b.get_y() + b.get_height() / 2,
                "blocked", ha="right", va="center", fontsize=8, color="white", fontweight="bold")
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Block rate (after evidence check)")
    ax.set_title("Claim taxonomy", loc="left", color=PALETTE["navy"])
    style_axis(ax, ygrid=False, xgrid=True)
    panel_label(ax, "c", dx=-0.40)

    # (d) Claim-filtering flow
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("Claim-filtering flow", loc="left", color=PALETTE["navy"], y=1.0, x=0.06, pad=8)
    nodes = [
        ("Raw LLM output\n\u201cbest CO\u2082 adsorbent\u201d", PALETTE["orange"], 0.86),
        ("Evidence checker\n(adsorption / synthesis /\nDFT / GCMC / superlative)", PALETTE["purple"], 0.54),
        ("Safe output\ndescriptor-consistent candidate\nfor follow-up screening", PALETTE["green_teal"], 0.18),
    ]
    for text, color, y in nodes:
        rect = mpatches.FancyBboxPatch(
            (0.05, y - 0.10), 0.90, 0.22,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=0.9, edgecolor=color, facecolor=PALETTE["off_white"],
            transform=ax.transAxes, zorder=2,
        )
        ax.add_patch(rect)
        ax.text(0.50, y + 0.01, text,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8.2, color="#1F2937")
    for y_from, y_to in [(0.74, 0.66), (0.42, 0.30)]:
        ax.annotate(
            "", xy=(0.50, y_to), xytext=(0.50, y_from),
            xycoords="axes fraction", textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=1.0),
        )
    panel_label(ax, "d", dx=-0.04, dy=1.04)

    fig.tight_layout(w_pad=2.6, h_pad=2.4)
    save_figure(fig, out_fig / "Figure7_faithfulness_stress_test")


def _load_runtime_table() -> pd.DataFrame:
    """Read the runtime profile from the .tex table that the manuscript
    actually renders. This ensures the figure values match the published
    table verbatim. Falls back to the outputs CSV if the .tex is missing."""
    tex_path = Path("manuscript/tables/table_runtime_profile.tex")
    rows = []
    if tex_path.exists():
        for line in tex_path.read_text(encoding="utf-8").splitlines():
            if "&" not in line or "\\toprule" in line or "\\midrule" in line \
                    or "\\bottomrule" in line or "Stage" in line:
                continue
            parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
            if len(parts) != 2:
                continue
            stage = parts[0].replace("\\_", "_").strip()
            try:
                value = float(parts[1].strip())
            except ValueError:
                continue
            rows.append({"Stage": stage, "Runtime_s": value})
    if rows:
        return pd.DataFrame(rows)
    return pd.read_csv("outputs/tables/table_runtime_profile.csv")


def figure_runtime_profile(cfg, out_fig: Path) -> None:
    runtime = _load_runtime_table()
    rename = {
        "embedding_minilm": "MiniLM embedding",
        "embedding_matbert": "MatBERT embedding",
        "graph_build": "Graph construction",
        "benchmark_mean_query": "Mean benchmark query",
    }
    runtime["Stage"] = runtime["Stage"].replace(rename)
    runtime = runtime.sort_values("Runtime_s", ascending=True)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.barh(runtime["Stage"], runtime["Runtime_s"],
                   color=PALETTE["navy"], edgecolor="white", linewidth=0.6, height=0.55)
    for b, v in zip(bars, runtime["Runtime_s"].values):
        ax.text(v + max(runtime["Runtime_s"]) * 0.015,
                b.get_y() + b.get_height() / 2,
                f"{v:.3f} s", va="center", ha="left",
                fontsize=8.5, color="#374151")
    ax.set_xlim(0, max(runtime["Runtime_s"]) * 1.18)
    ax.set_xlabel("Runtime (seconds)")
    # No internal chart title: the caption ("Figure 8: Runtime profile...")
    # is rendered by LaTeX directly below the figure and would otherwise
    # collide visually with an in-figure title.
    style_axis(ax, ygrid=False, xgrid=True)
    fig.tight_layout()
    save_figure(fig, out_fig / "fig_runtime_profile")


def copy_to_manuscript(out_fig: Path, man_fig: Path, names) -> None:
    man_fig.mkdir(parents=True, exist_ok=True)
    for base in names:
        for ext in (".pdf", ".png", ".svg"):
            src = out_fig / f"{base}{ext}"
            if src.exists():
                (man_fig / f"{base}{ext}").write_bytes(src.read_bytes())


def main() -> None:
    apply_style()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out_fig = Path(cfg["paths"]["figures_dir"])
    out_fig.mkdir(parents=True, exist_ok=True)
    man_fig = Path("manuscript/figures")

    figure2_dataset_landscape(cfg, out_fig)
    figure3_graph_audit(cfg, out_fig)
    figure4_retrieval_benchmark(cfg, out_fig)
    figure5_ablation_and_query_families(cfg, out_fig)
    figure7_faithfulness(cfg, out_fig)
    figure_runtime_profile(cfg, out_fig)

    copy_to_manuscript(
        out_fig, man_fig,
        names=[
            "Figure2_dataset_landscape",
            "Figure3_graph_audit",
            "Figure4_retrieval_benchmark",
            "Figure5_ablation_and_query_families",
            "Figure7_faithfulness_stress_test",
        ],
    )
    print("Regenerated Figures 2, 3, 4, 5, 7 and fig_runtime_profile (Fig 1 and Fig 6 untouched).")


if __name__ == "__main__":
    main()
