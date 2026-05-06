import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
import yaml


def _save(fig, base: Path):
    fig.tight_layout()
    fig.savefig(base.with_suffix(".pdf"), dpi=600, facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


def _try_neo4j(cfg: dict, candidates: list):
    if not cfg.get("neo4j", {}).get("enabled", False):
        return None, "Neo4j disabled in config."
    try:
        from neo4j import GraphDatabase

        uri = cfg["neo4j"]["uri"]
        user = cfg["neo4j"]["user"]
        password = cfg["neo4j"]["password"]
        db = cfg["neo4j"]["database"]
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session(database=db) as s:
            _ = s.run("MATCH (m:MOF) RETURN count(m) AS n LIMIT 1").single()
            rows = s.run(
                """
                MATCH (m:MOF)-[r:SIMILAR_TO]-(n:MOF)
                WHERE m.filename IN $candidate_filenames
                RETURN m.filename AS src, m.mof_name AS src_name,
                       n.filename AS dst, n.mof_name AS dst_name, r.score AS score
                ORDER BY r.score DESC
                """,
                candidate_filenames=candidates,
            ).data()
        driver.close()
        return rows, "Neo4j query succeeded."
    except Exception as e:
        return None, f"Neo4j unavailable: {e}"


def _from_csv(candidates: list):
    edges = pd.read_csv("outputs/graph/minilm/edges_topk_hnsw.csv")
    edges = edges[
        edges["source"].isin(candidates) | edges["target"].isin(candidates)
    ].copy()
    edges = edges.sort_values("score", ascending=False).head(60)
    rows = []
    for _, r in edges.iterrows():
        rows.append(
            {
                "src": r["source"],
                "src_name": r["source"],
                "dst": r["target"],
                "dst_name": r["target"],
                "score": float(r["score"]),
            }
        )
    return rows


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    rep = Path("outputs/reports")
    rep.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    cypher = """MATCH (m:MOF)-[r:SIMILAR_TO]-(n:MOF)
WHERE m.filename IN $candidate_filenames
RETURN m.filename, m.mof_name, n.filename, n.mof_name, r.score
ORDER BY r.score DESC"""
    (rep / "neo4j_partial_graph_query.cypher").write_text(cypher, encoding="utf-8")

    case = pd.read_csv("outputs/reports/case_study_constrained_retrieval.csv").head(5)
    candidates = case["filename"].tolist()
    rows, msg = _try_neo4j(cfg, candidates)
    source = "neo4j"
    if rows is None:
        rows = _from_csv(candidates)
        source = "csv_fallback"

    g = nx.DiGraph()
    q = "QUERY"
    g.add_node(q, layer=0, label="Query")

    # candidate nodes from constrained retrieval
    for _, r in case.iterrows():
        label = f"{r['MOF_name']}\n{r['primary_metal']} | {r['PLD_class']} | OMS"
        g.add_node(r["filename"], layer=1, label=label, kind="candidate")
        g.add_edge(q, r["filename"], rel="semantic", score=float(r.get("semantic_score", 0.0)))

    # add up to 2-3 strongest neighbors per candidate
    per_cand = {c: 0 for c in candidates}
    for r in rows:
        src = r["src"]
        dst = r["dst"]
        score = float(r.get("score", 0.0))
        if src in candidates and per_cand[src] < 3:
            if dst not in g:
                g.add_node(dst, layer=2, label=r.get("dst_name", dst), kind="neighbor")
            g.add_edge(src, dst, rel="graph", score=score)
            per_cand[src] += 1
        if dst in candidates and per_cand[dst] < 3:
            if src not in g:
                g.add_node(src, layer=2, label=r.get("src_name", src), kind="neighbor")
            g.add_edge(dst, src, rel="graph", score=score)
            per_cand[dst] += 1

    # deterministic multipartite layout with fixed columns for readability
    layers = nx.get_node_attributes(g, "layer")
    pos = {}
    for layer in [0, 1, 2]:
        nodes = [n for n, l in layers.items() if l == layer]
        ys = np.linspace(1.0, -1.0, max(1, len(nodes)))
        for i, n in enumerate(nodes):
            x = {0: 0.0, 1: 1.3, 2: 2.6}[layer]
            pos[n] = (x, float(ys[i] if len(nodes) > 1 else 0.0))

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    ax.axis("off")
    cand_nodes = [n for n in g.nodes if g.nodes[n].get("kind") == "candidate"]
    neigh_nodes = [n for n in g.nodes if g.nodes[n].get("kind") == "neighbor"]
    query_nodes = [q]

    nx.draw_networkx_nodes(
        g, pos, nodelist=query_nodes, node_shape="D", node_size=1300, node_color="#0B1F3A", ax=ax
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        nodelist=cand_nodes,
        node_size=950,
        node_color="#1B9A8A",
        edgecolors="#0B1F3A",
        linewidths=1.8,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        g, pos, nodelist=neigh_nodes, node_size=520, node_color="#EDEDED", edgecolors="#A7A9AC", ax=ax
    )

    sem_edges = [(u, v) for u, v, d in g.edges(data=True) if d.get("rel") == "semantic"]
    graph_edges = [(u, v) for u, v, d in g.edges(data=True) if d.get("rel") == "graph"]
    nx.draw_networkx_edges(
        g, pos, edgelist=sem_edges, edge_color="#2F6BBA", width=1.8, arrows=True, ax=ax
    )
    gw = [max(0.6, g[u][v].get("score", 0.1) * 2.5) for u, v in graph_edges]
    nx.draw_networkx_edges(
        g,
        pos,
        edgelist=graph_edges,
        edge_color="#A7A9AC",
        width=gw,
        style="solid",
        arrows=False,
        alpha=0.9,
        ax=ax,
    )

    labels = {}
    for n in g.nodes:
        if n == q or n in cand_nodes:
            labels[n] = g.nodes[n].get("label", n)
        elif n in neigh_nodes:
            lbl = g.nodes[n].get("label", n)
            labels[n] = lbl[:8] if isinstance(lbl, str) else ""
        else:
            labels[n] = ""
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=7, font_color="black", ax=ax)
    legend_handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#0B1F3A", markersize=8, label="Query"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1B9A8A", markeredgecolor="#0B1F3A", markersize=8, label="Top candidates"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EDEDED", markeredgecolor="#A7A9AC", markersize=7, label="Graph neighbors"),
        Line2D([0], [0], color="#2F6BBA", linewidth=1.8, label="Query→candidate"),
        Line2D([0], [0], color="#A7A9AC", linewidth=1.2, label="Candidate↔neighbor"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False, fontsize=7)
    ax.set_title("Local retrieval graph for constrained Cu / large-pore / OMS case study", fontsize=9)
    _save(fig, fig_dir / "fig_retrieval_partial_graph")

    # source report
    top_graph_zero = bool((case["graph_score"] == 0).all()) if "graph_score" in case.columns else False
    lines = [
        "# Partial Graph Source Report",
        "",
        f"- Source mode: `{source}`",
        f"- Neo4j attempt: {msg}",
        f"- Candidate count (top-k shown): {len(case)}",
        f"- Total nodes in plotted subgraph: {g.number_of_nodes()}",
        f"- Total edges in plotted subgraph: {g.number_of_edges()}",
    ]
    if source != "neo4j":
        lines.append(
            "- Neo4j was not available; the partial graph was generated from exported edge CSV and retrieval JSON artifacts."
        )
    if top_graph_zero:
        lines.append(
            "- `graph_score` is zero for top candidates in this case study; constrained ranking appears semantically dominated after descriptor filtering. Graph provenance is still visualized where edges exist."
        )
    (rep / "partial_graph_source_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
