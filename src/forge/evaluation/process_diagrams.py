import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import yaml


def save(fig, base: Path):
    fig.tight_layout()
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path("outputs/diagram_sources")
    src_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.axis("off")
    nodes = [
        ("Layer 1\nData+Curation", "#dbe9ff"),
        ("Layer 2\nEmbeddings", "#dbe9ff"),
        ("Layer 3\nSparse Graph\n+ Audit", "#dbe9ff"),
        ("Layer 4\nRetrieval\nBaselines", "#dff5df"),
        ("Layer 5\nConstrained\nCase Study", "#dff5df"),
        ("Layer 6\nEvidence-Checked\nReasoning", "#ffe8cc"),
        ("Layer 7\nTables/Figures/\nReports", "#f0f0f0"),
    ]
    xs = [0.07, 0.21, 0.35, 0.5, 0.64, 0.79, 0.93]
    for i, ((label, col), x) in enumerate(zip(nodes, xs)):
        ax.text(
            x,
            0.55,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", fc=col, ec="#355070", lw=1.2),
        )
        if i < len(xs) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.055, 0.55),
                xytext=(x + 0.055, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#355070"),
            )

    ax.text(0.18, 0.86, "reproducible", fontsize=9, color="#1f77b4")
    ax.text(0.41, 0.86, "frugal + auditable", fontsize=9, color="#1f77b4")
    ax.text(0.63, 0.86, "descriptor-constrained", fontsize=9, color="#2ca02c")
    ax.text(0.83, 0.86, "evidence-checked", fontsize=9, color="#ff7f0e")

    base = fig_dir / "fig_pipeline_architecture"
    save(fig, base)

    caption = (
        "Overview of Frugal GraphRAG from CoRE MOF curation and controlled node-text generation "
        "to sparse graph construction, retrieval benchmarking, constrained hybrid recommendation, "
        "and evidence-checked reasoning. Dashed/optional modules are represented as extensible branches "
        "in scripts (e.g., domain encoders and API reasoning backends)."
    )
    (rep_dir / "fig_pipeline_architecture_caption.txt").write_text(
        caption, encoding="utf-8"
    )

    graphviz = """digraph Pipeline {
  rankdir=LR;
  node [shape=box, style=rounded];
  L1 [label="Layer 1: Data + Curation"];
  L2 [label="Layer 2: Embeddings"];
  L3 [label="Layer 3: Sparse Graph + Exact Audit"];
  L4 [label="Layer 4: Retrieval Baselines"];
  L5 [label="Layer 5: Constrained Case Study"];
  L6 [label="Layer 6: Evidence-Checked Reasoning"];
  L7 [label="Layer 7: Outputs"];
  L1 -> L2 -> L3 -> L4 -> L5 -> L6 -> L7;
}"""
    (src_dir / "fig_pipeline_architecture.graphviz").write_text(
        graphviz, encoding="utf-8"
    )


if __name__ == "__main__":
    main()
