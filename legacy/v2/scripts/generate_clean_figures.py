"""Generate clean, vector-quality Figure 1 and Figure 6 for FORGE.

Figure 1 (FORGE_Conceptual_clean.{pdf,png}):
  Three panels (a, b, c):
    a. Applicability domain - descriptor-consistent vs unsupported region.
    b. FORGE workflow chain.
    c. Navigation across descriptor-consistent / unsupported regions, with
       named candidates AFEKAX, ONIXOZ, FASVIH inside the domain.

Figure 6 (FORGE_CaseStudy_clean.{pdf,png}):
  2x2 panels (a, b, c, d):
    a. Parsed query and hard constraints.
    b. Top descriptor-consistent candidates with semantic / graph / combined
       scores from the case-study CSV (graph-propagation = 0.000).
    c. Local HNSW graph-neighbor provenance for one candidate.
    d. Evidence-checked reporting flow.

All figures use a clean white background, blue/teal for in-domain items,
orange for out-of-domain or unsupported items, consistent typography, and
no embedded caption text. Captions live in the LaTeX document.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_IN = "#2A6E8E"
C_IN_LIGHT = "#A8C8D6"
C_OUT = "#D97A3F"
C_OUT_LIGHT = "#F2CDB1"
C_GRAY = "#666666"
C_LIGHT_BG = "#F5F8FA"
C_ACCENT = "#6BA292"
C_BOX_EDGE = "#444444"


# --------------------------------------------------------------------------
# Figure 1: applicability domain, workflow, navigation
# --------------------------------------------------------------------------

def _panel_a_applicability(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.axis("off")
    ax.set_title("a  Applicability domain $\\mathcal{C}(q)$", loc="left", x=0.0, y=0.96)

    # Outer "all curated MOFs" region (light box).
    outer = mpatches.Rectangle((-1.05, -1.0), 2.1, 2.0, linewidth=0.8,
                                edgecolor=C_GRAY, facecolor=C_LIGHT_BG,
                                linestyle="--")
    ax.add_patch(outer)
    ax.text(-1.0, 0.96, "Curated MOF corpus $V$", color=C_GRAY, fontsize=8.5,
            ha="left", va="top")

    # Inner descriptor-consistent ellipse.
    inner = mpatches.Ellipse((0.0, 0.05), 1.4, 1.05, linewidth=1.4,
                              edgecolor=C_IN, facecolor=C_IN_LIGHT, alpha=0.55)
    ax.add_patch(inner)
    ax.text(0.0, 0.65, "$\\mathcal{C}(q) = \\{v : d_v \\models \\phi(q)\\}$",
            color=C_IN, fontsize=10, ha="center", va="center", weight="bold")
    ax.text(0.0, 0.50, "descriptor-consistent", color=C_IN, fontsize=8.5,
            ha="center", va="center")

    rng = np.random.default_rng(42)
    in_pts = rng.uniform(-0.55, 0.55, size=(18, 2))
    in_pts[:, 1] *= 0.75
    in_pts += np.array([0.0, 0.05])
    ax.scatter(in_pts[:, 0], in_pts[:, 1], s=18, c=C_IN, edgecolors="white",
               linewidths=0.5, zorder=4)

    out_x = np.array([-0.85, 0.85, -0.78, 0.82, -0.65, 0.7, -0.92, 0.92,
                      -0.5, 0.55, -0.88])
    out_y = np.array([0.65, -0.55, -0.7, 0.55, 0.82, -0.82, 0.05, -0.05,
                      -0.85, 0.78, -0.4])
    ax.scatter(out_x, out_y, s=18, c=C_OUT, edgecolors="white", linewidths=0.5,
               marker="X", zorder=4)

    legend = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=C_IN,
               markeredgecolor="white", markersize=6,
               label="descriptor-consistent"),
        Line2D([0], [0], marker="X", linestyle="", markerfacecolor=C_OUT,
               markeredgecolor="white", markersize=7,
               label="descriptor-inconsistent / unsupported"),
    ]
    ax.legend(handles=legend, loc="lower center",
              bbox_to_anchor=(0.5, -0.05), frameon=False, fontsize=8.2)


def _wf_node(ax: plt.Axes, xy: tuple[float, float], label: str,
             color: str = C_IN, w: float = 0.16, h: float = 0.075) -> None:
    box = FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                          boxstyle="round,pad=0.012,rounding_size=0.012",
                          linewidth=1.0, edgecolor=color,
                          facecolor=(*plt.matplotlib.colors.to_rgb(color), 0.18))
    ax.add_patch(box)
    ax.text(xy[0], xy[1], label, color=color, ha="center", va="center",
            fontsize=8.0)


def _wf_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float],
              color: str = C_GRAY) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=1.2, color=color,
                                 shrinkA=2, shrinkB=2))


def _panel_b_workflow(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("b  FORGE workflow", loc="left", x=0.0, y=0.96)

    y_top = 0.78
    y_mid = 0.52
    y_bot = 0.20

    stage_top = [
        (0.10, y_top, "Natural-language\nquery"),
        (0.32, y_top, "Descriptor\nconstraints $\\phi(q)$"),
        (0.54, y_top, "Applicability\ndomain $\\mathcal{C}(q)$"),
        (0.78, y_top, "Controlled\nnode text"),
    ]
    for x, y, lbl in stage_top:
        _wf_node(ax, (x, y), lbl)
    for i in range(len(stage_top) - 1):
        _wf_arrow(ax, (stage_top[i][0] + 0.08, y_top),
                  (stage_top[i + 1][0] - 0.08, y_top))

    _wf_arrow(ax, (0.78, y_top - 0.04), (0.78, y_mid + 0.04))
    _wf_arrow(ax, (0.54, y_top - 0.04), (0.54, y_mid + 0.04))

    stage_mid = [
        (0.20, y_mid, "MatBERT\nembedding $z_v$"),
        (0.54, y_mid, "Sparse HNSW\ngraph $G$"),
        (0.78, y_mid, "Semantic\nseeds $\\mathcal{S}_q$"),
    ]
    for x, y, lbl in stage_mid:
        _wf_node(ax, (x, y), lbl, color=C_ACCENT)

    _wf_arrow(ax, (0.20 + 0.08, y_mid), (0.54 - 0.08, y_mid), color=C_ACCENT)
    _wf_arrow(ax, (0.54 + 0.08, y_mid), (0.78 - 0.08, y_mid), color=C_ACCENT)

    _wf_arrow(ax, (0.20, y_mid - 0.04), (0.30, y_bot + 0.04), color=C_ACCENT)
    _wf_arrow(ax, (0.78, y_mid - 0.04), (0.50, y_bot + 0.04), color=C_ACCENT)
    _wf_arrow(ax, (0.54, y_mid - 0.04), (0.40, y_bot + 0.04), color=C_ACCENT)

    _wf_node(ax, (0.30, y_bot), "Constrained\nhybrid ranking", color=C_IN,
             w=0.20, h=0.085)
    _wf_node(ax, (0.62, y_bot), "Evidence bundle\n$\\mathcal{B}(q,v)$",
             color=C_IN, w=0.20, h=0.085)
    _wf_node(ax, (0.88, y_bot), "Check $\\chi$", color=C_OUT, w=0.13, h=0.085)
    _wf_arrow(ax, (0.30 + 0.10, y_bot), (0.62 - 0.10, y_bot))
    _wf_arrow(ax, (0.62 + 0.10, y_bot), (0.88 - 0.065, y_bot))

    ax.text(0.05, 0.05, "query intent", color=C_GRAY, fontsize=7.5,
            ha="left", va="center")
    ax.text(0.5, 0.05, "ranking + provenance", color=C_GRAY, fontsize=7.5,
            ha="center", va="center")
    ax.text(0.93, 0.05, "evidence-checked output", color=C_GRAY,
            fontsize=7.5, ha="right", va="center")


def _panel_c_navigation(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.0, 1.0)
    ax.axis("off")
    ax.set_title("c  Navigation in MOF descriptor space",
                 loc="left", x=0.0, y=0.96)

    inner = mpatches.Ellipse((0.0, 0.05), 1.5, 1.1, linewidth=1.4,
                              edgecolor=C_IN, facecolor=C_IN_LIGHT, alpha=0.45)
    ax.add_patch(inner)
    out_path_x = [-0.95, -0.4, 0.0, 0.45, 0.95]
    out_path_y = [-0.5, -0.2, 0.05, 0.3, 0.5]
    for i in range(len(out_path_x) - 1):
        ax.annotate("", xy=(out_path_x[i + 1], out_path_y[i + 1]),
                    xytext=(out_path_x[i], out_path_y[i]),
                    arrowprops=dict(arrowstyle="->", color=C_GRAY,
                                    linewidth=1.0, alpha=0.6))

    rng = np.random.default_rng(7)
    extra_in = rng.uniform(-0.55, 0.55, size=(10, 2))
    extra_in[:, 1] *= 0.75
    extra_in += np.array([0.0, 0.05])
    ax.scatter(extra_in[:, 0], extra_in[:, 1], s=12, c=C_IN,
               edgecolors="white", linewidths=0.4, zorder=3)

    named = {
        "AFEKAX": (-0.30, -0.05),
        "ONIXOZ": (0.20, 0.18),
        "FASVIH": (0.05, -0.30),
    }
    for name, (x, y) in named.items():
        ax.scatter([x], [y], s=70, c=C_IN, edgecolors="white",
                   linewidths=0.9, zorder=5)
        ax.annotate(name, xy=(x, y), xytext=(x + 0.12, y + 0.05),
                    fontsize=8.0, color=C_IN, weight="bold")

    out_x = [-0.95, 0.95, -0.85, 0.85, -1.0, 1.0]
    out_y = [0.65, -0.55, -0.8, 0.7, -0.1, 0.0]
    ax.scatter(out_x, out_y, s=18, c=C_OUT, marker="X",
               edgecolors="white", linewidths=0.4, zorder=4)
    ax.text(-1.15, 0.92, "unsupported region", color=C_OUT, fontsize=8.0,
            ha="left", va="top")
    ax.text(0.0, -0.50, "$\\mathcal{C}(q)$: descriptor-consistent",
            color=C_IN, fontsize=8.5, ha="center", va="top", weight="bold")


def make_fig1(out_dir: Path) -> None:
    fig = plt.figure(figsize=(11, 4.0), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.6, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    _panel_a_applicability(ax_a)
    _panel_b_workflow(ax_b)
    _panel_c_navigation(ax_c)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"FORGE_Conceptual_clean.{ext}",
                    bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 6: case study (2x2)
# --------------------------------------------------------------------------

def _panel6_a(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_title("a  Parsed query and hard constraints",
                 loc="left", x=0.0, y=0.99)
    box = FancyBboxPatch((0.02, 0.55), 0.96, 0.30,
                          boxstyle="round,pad=0.01,rounding_size=0.015",
                          linewidth=1.0, edgecolor=C_BOX_EDGE,
                          facecolor=C_LIGHT_BG)
    ax.add_patch(box)
    ax.text(0.50, 0.72,
            "\u201cFind copper-based MOFs with large pores and open metal\n"
            "sites suitable for CO$_2$ capture screening\u201d",
            ha="center", va="center", fontsize=9.0, style="italic")
    ax.text(0.50, 0.50, "Deterministic descriptor parser $\\phi(q)$",
            ha="center", va="top", color=C_GRAY, fontsize=8.5)

    constraints = [
        ("metal", "Cu", "primary_metal == Cu"),
        ("pore", "large-pore", "PLD_class == large-pore"),
        ("OMS", "True", "has_OMS_bool == True"),
    ]
    for i, (k, v, expr) in enumerate(constraints):
        y = 0.36 - 0.10 * i
        cb = FancyBboxPatch((0.04, y - 0.04), 0.18, 0.075,
                             boxstyle="round,pad=0.008,rounding_size=0.012",
                             linewidth=0.9, edgecolor=C_IN,
                             facecolor=(*plt.matplotlib.colors.to_rgb(C_IN), 0.12))
        ax.add_patch(cb)
        ax.text(0.13, y, f"{k}: {v}", ha="center", va="center",
                color=C_IN, fontsize=8.2, weight="bold")
        ax.text(0.27, y, expr, ha="left", va="center",
                color=C_GRAY, fontsize=8.0, family="monospace")


def _panel6_b(ax: plt.Axes) -> None:
    ax.set_title("b  Top descriptor-consistent candidates (ranking scores)",
                 loc="left", x=0.0, y=1.02)
    try:
        df = pd.read_csv(
            "outputs/reports/case_study_constrained_retrieval.csv"
        ).head(5)
        audit = pd.read_csv(
            "outputs/reports/case_study_graph_score_audit.csv"
        )
        nbrs = dict(zip(audit["mof"], audit["n_neighbors"]))
    except Exception:
        df = pd.DataFrame({
            "MOF_name": ["AFEKAX", "ONIXOZ", "FASVIH", "AFOYIE", "COTYIV"],
            "PLD": [6.994, 9.191, 6.766, 8.619, 7.842],
            "semantic_score": [0.967, 0.966, 0.966, 0.966, 0.966],
            "graph_score": [0.0] * 5,
            "combined_score": [0.870, 0.870, 0.870, 0.870, 0.870],
        })
        nbrs = {"AFEKAX": 68, "ONIXOZ": 12, "FASVIH": 71,
                "AFOYIE": 20, "COTYIV": 83}

    names = df["MOF_name"].astype(str).tolist()
    sem = df["semantic_score"].astype(float).to_numpy()
    graph = df["graph_score"].astype(float).to_numpy()
    comb = df["combined_score"].astype(float).to_numpy()
    pld = df["PLD"].astype(float).to_numpy()

    y = np.arange(len(names))
    h = 0.25
    ax.barh(y - h, sem, h * 0.95, color=C_IN, label="semantic")
    ax.barh(y, graph, h * 0.95, color=C_OUT, label="graph propagation")
    ax.barh(y + h, comb, h * 0.95, color=C_ACCENT, label="combined")
    for i in range(len(names)):
        ax.text(sem[i] + 0.01, y[i] - h, f"{sem[i]:.3f}",
                va="center", fontsize=7.5, color=C_IN)
        ax.text(0.005, y[i], "0.000", va="center", fontsize=7.5,
                color=C_OUT)
        ax.text(comb[i] + 0.01, y[i] + h, f"{comb[i]:.3f}",
                va="center", fontsize=7.5, color=C_ACCENT)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}\nPLD={p:.2f} \u00C5  Cu  OMS=True  n={nbrs.get(n,'-')}"
                        for n, p in zip(names, pld)],
                       fontsize=7.8)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("score", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False, fontsize=7.8)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")


def _panel6_c(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_title("c  Local HNSW graph-neighbor provenance for AFEKAX",
                 loc="left", x=0.0, y=0.99)
    try:
        df = pd.read_csv(
            "outputs/reports/case_study_constrained_retrieval.csv"
        ).head(1)
        nbr_str = str(df.iloc[0]["top_graph_neighbors"])
        items = [s.strip() for s in nbr_str.split(";")][:5]
        parsed = []
        for it in items:
            if ":" in it:
                name, w = it.split(":")
                parsed.append((name.replace("_clean", ""), float(w)))
    except Exception:
        parsed = [("GUJREK01", 0.811), ("SUJNUH", 0.791), ("VOFFED", 0.756),
                  ("PORVID", 0.515), ("NIJZOV", 0.457)]

    cx, cy = 0.5, 0.55
    ax.scatter([cx], [cy], s=320, c=C_IN, edgecolors="white", linewidths=1.2,
               zorder=5)
    ax.text(cx, cy, "AFEKAX", ha="center", va="center", color="white",
            fontsize=8.2, weight="bold", zorder=6)
    n = len(parsed)
    angles = np.linspace(0.25 * np.pi, 1.75 * np.pi, n)
    r = 0.30
    for (name, w), a in zip(parsed, angles):
        x = cx + r * np.cos(a)
        y = cy + r * np.sin(a)
        ax.plot([cx, x], [cy, y], "-", color=C_GRAY, linewidth=1.0 + 1.6 * w,
                alpha=0.65, zorder=3)
        ax.text((cx + x) / 2 + 0.02, (cy + y) / 2 + 0.015, f"w={w:.2f}",
                fontsize=7.0, color=C_GRAY, ha="left", va="bottom", zorder=4)
        ax.scatter([x], [y], s=110, c=C_IN_LIGHT, edgecolors=C_IN,
                   linewidths=0.9, zorder=5)
        ax.text(x, y, name, ha="center", va="center", color=C_IN,
                fontsize=7.6, weight="bold", zorder=6)

    ax.text(0.5, 0.05,
            "Graph propagation score under the max-neighbour rule = 0.000\n"
            "Local HNSW neighborhood ($|\\mathcal{N}_G(v)|=68$) remains "
            "available for provenance inspection",
            ha="center", va="bottom", fontsize=8.0, color=C_GRAY)


def _panel6_d(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_title("d  Evidence-checked reporting", loc="left", x=0.0, y=0.99)

    flow = [
        ("Evidence bundle $\\mathcal{B}(q,v)$", C_IN,
         "primary_metal=Cu; PLD_class=large-pore; OMS=True;\n"
         "semantic=0.967; graph_propagation=0.000; combined=0.870;\n"
         "top neighbors: GUJREK01:0.811, SUJNUH:0.791, ..."),
        ("Raw rationale (LLM)", C_GRAY,
         "AFEKAX is a copper MOF with large pores and open metal\n"
         "sites. (Unsupported: \u201cwith excellent CO$_2$ uptake of\n"
         "X\u202fmmol/g and validated synthesis yield Y\u202f%\u201d.)"),
        ("Checked rationale (after $\\chi$)", C_ACCENT,
         "AFEKAX is a Cu-based large-pore MOF with open metal sites,\n"
         "prioritized as a descriptor-grounded hypothesis for\n"
         "follow-up CO$_2$ capture screening."),
    ]
    for i, (title, color, body) in enumerate(flow):
        y_top = 0.93 - 0.32 * i
        box = FancyBboxPatch((0.02, y_top - 0.27), 0.96, 0.27,
                              boxstyle="round,pad=0.01,rounding_size=0.015",
                              linewidth=1.0, edgecolor=color,
                              facecolor=(*plt.matplotlib.colors.to_rgb(color), 0.08))
        ax.add_patch(box)
        ax.text(0.04, y_top - 0.045, title, color=color, fontsize=8.6,
                weight="bold", ha="left", va="center")
        ax.text(0.04, y_top - 0.18, body, color="#222222", fontsize=7.8,
                ha="left", va="center", family="monospace")
        if i < len(flow) - 1:
            ax.annotate("", xy=(0.5, y_top - 0.30),
                        xytext=(0.5, y_top - 0.27),
                        arrowprops=dict(arrowstyle="->", color=C_GRAY,
                                        linewidth=1.0))


def make_fig6(out_dir: Path) -> None:
    fig = plt.figure(figsize=(11, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0],
                          height_ratios=[1.0, 1.05], hspace=0.18, wspace=0.12)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    _panel6_a(ax_a); _panel6_b(ax_b); _panel6_c(ax_c); _panel6_d(ax_d)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"FORGE_CaseStudy_clean.{ext}",
                    bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    out_dir = Path("manuscript/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(out_dir)
    make_fig6(out_dir)
    print(f"Wrote {out_dir}/FORGE_Conceptual_clean.{{pdf,png}}")
    print(f"Wrote {out_dir}/FORGE_CaseStudy_clean.{{pdf,png}}")


if __name__ == "__main__":
    main()
