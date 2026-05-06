import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


def save(fig, base: Path):
    fig.tight_layout()
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)


def parse_neighbors(s: str):
    out = []
    if not isinstance(s, str) or not s.strip():
        return out
    for p in s.split(";"):
        p = p.strip()
        if not p:
            continue
        if ":" in p:
            fn, sc = p.split(":", 1)
            try:
                out.append((fn.strip(), float(sc)))
            except ValueError:
                out.append((fn.strip(), 0.0))
        else:
            out.append((p, 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--retrieval-csv", default="outputs/reports/case_study_constrained_retrieval.csv"
    )
    ap.add_argument(
        "--retrieval-json",
        default="outputs/reports/case_study_constrained_retrieval.json",
    )
    ap.add_argument("--max-nodes", type=int, default=30)
    args = ap.parse_args()

    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path("outputs/reports")
    rep_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.retrieval_csv).head(8)
    _ = json.loads(Path(args.retrieval_json).read_text(encoding="utf-8"))

    g = nx.Graph()
    query_node = "QUERY"
    g.add_node(query_node, node_type="query", label="Query")

    for _, r in df.iterrows():
        fn = r["filename"]
        tag = f"{r.get('primary_metal','?')} | {r.get('PLD_class','?')} | OMS={bool(r.get('has_OMS_bool',False))}"
        g.add_node(fn, node_type="final", label=f"{r.get('MOF_name', fn)}\n{tag}")
        g.add_edge(query_node, fn, weight=max(0.2, float(r.get("semantic_score", 0.0))))
        for n, w in parse_neighbors(r.get("top_graph_neighbors", ""))[:3]:
            if g.number_of_nodes() >= args.max_nodes:
                continue
            if n not in g:
                g.add_node(n, node_type="neighbor", label=n)
            g.add_edge(fn, n, weight=max(0.1, float(w)))

    pos = nx.spring_layout(g, seed=42, k=0.8)
    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    node_types = nx.get_node_attributes(g, "node_type")
    query_nodes = [n for n, t in node_types.items() if t == "query"]
    final_nodes = [n for n, t in node_types.items() if t == "final"]
    neigh_nodes = [n for n, t in node_types.items() if t == "neighbor"]

    nx.draw_networkx_nodes(
        g, pos, nodelist=neigh_nodes, node_color="#cfd8dc", node_size=700, ax=ax
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        nodelist=final_nodes,
        node_color="#81c784",
        node_size=900,
        edgecolors="#1b5e20",
        linewidths=2,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        nodelist=query_nodes,
        node_color="#ffcc80",
        node_shape="D",
        node_size=1100,
        edgecolors="#e65100",
        linewidths=2,
        ax=ax,
    )

    weights = [g[u][v].get("weight", 0.2) * 2.5 for u, v in g.edges()]
    nx.draw_networkx_edges(g, pos, width=weights, alpha=0.6, edge_color="#455a64", ax=ax)
    labels = {n: g.nodes[n].get("label", n) for n in g.nodes}
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=7, ax=ax)

    ax.set_title("Partial Retrieval Graph: constrained Cu/large-pore/OMS case study")
    ax.axis("off")
    save(fig, fig_dir / "fig_retrieval_partial_graph")

    fig2, ax2 = plt.subplots(figsize=(8.2, 4.8))
    ax2.axis("off")
    ax2.text(
        0.05,
        0.8,
        "Query -> Constraint filter -> Semantic seeds -> Graph neighbors -> Final recommendations",
        fontsize=10,
    )
    ax2.text(
        0.05,
        0.55,
        f"Final nodes shown: {len(final_nodes)} | Total nodes shown: {g.number_of_nodes()}",
        fontsize=9,
    )
    save(fig2, fig_dir / "fig_retrieval_partial_graph_simplified")

    cap = (
        "Local retrieval subgraph for the constrained Cu/large-pore/OMS query. "
        "Diamond node: query; green nodes: final constrained recommendations; "
        "gray nodes: graph-neighbor evidence. "
        "Edges visualize semantic/query and neighbor-support relations in the local evidence bundle."
    )
    (rep_dir / "fig_retrieval_partial_graph_caption.txt").write_text(cap, encoding="utf-8")


if __name__ == "__main__":
    main()
