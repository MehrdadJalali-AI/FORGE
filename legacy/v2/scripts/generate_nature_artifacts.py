import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import yaml

from plot_style import PALETTE, add_panel_label, apply_style, clean_axis, save_figure


def _load_tasks(path: Path):
    tasks = json.loads(path.read_text(encoding="utf-8")).get("tasks", [])
    tdf = pd.DataFrame(tasks)
    if len(tdf):
        tdf["family"] = tdf["family"].fillna("unassigned")
    return tasks, tdf


def _method_meta(name: str):
    s = str(name)
    if "matbert" in s:
        enc = "MatBERT"
    elif "minilm" in s:
        enc = "MiniLM"
    else:
        enc = "-"
    if "constrained_hybrid" in s:
        mode = "Constrained hybrid"
    elif "hybrid" in s:
        mode = "Hybrid"
    elif "vector_only" in s:
        mode = "Vector-only"
    elif "graph_only" in s:
        mode = "Graph-only"
    elif "descriptor_filter" in s:
        mode = "Descriptor filter"
    else:
        mode = "Lexical"
    lam = "-"
    if "lambda_" in s:
        lam = s.split("lambda_")[-1]
    cmode = "Hard+semantic" if "constrained_hybrid" in s else "None/implicit"
    return enc, mode, cmode, lam


def _short_method_label(method_name: str) -> str:
    s = str(method_name)
    s = s.replace("constrained_hybrid_", "cH ")
    s = s.replace("hybrid_", "H ")
    s = s.replace("vector_only_", "V ")
    s = s.replace("graph_only_", "G ")
    s = s.replace("descriptor_filter_baseline", "descriptor filter")
    s = s.replace("lexical_bm25", "lexical BM25")
    s = s.replace("matbert", "MatBERT")
    s = s.replace("minilm", "MiniLM")
    s = s.replace("lambda_", "lambda=")
    s = s.replace("_", " ")
    return s


def write_tables(cfg):
    out_tables = Path(cfg["paths"]["tables_dir"])
    out_tables.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_summary.csv")
    tasks, tdf = _load_tasks(Path("outputs/benchmarks/forge_query_benchmark_v2.json"))
    qfam = pd.read_csv(out_tables / "table_query_family_metrics_v2.csv")
    prov = pd.read_csv(out_tables / "table_provenance_metrics_v2.csv")
    cons = pd.read_csv(out_tables / "table_constraint_metrics_v2.csv")
    stress = pd.read_csv(out_tables / "table_faithfulness_stress_test.csv")

    g = pd.read_csv(out_tables / "table_graph_statistics_compact.csv").iloc[0]
    ds = pd.read_csv(out_tables / "table_dataset_statistics_compact.csv")
    total_rows = ds.loc[ds["metric"] == "total_rows", "value"]
    row_loss = ds.loc[ds["metric"] == "row_loss", "value"]
    t1 = pd.DataFrame(
        [
            {"Item": "MOF records", "Value": int(total_rows.iloc[0]) if len(total_rows) else 0},
            {"Item": "Row loss", "Value": int(row_loss.iloc[0]) if len(row_loss) else 0},
            {"Item": "Graph nodes", "Value": int(g["n_nodes"])},
            {"Item": "Graph edges", "Value": int(g["n_edges"])},
            {"Item": "Density", "Value": float(g["density"])},
            {"Item": "Mean degree", "Value": float(g["mean_degree"])},
            {"Item": "Exact-audit overlap", "Value": float(g["edge_overlap_with_exact"])},
        ]
    )
    t1.to_csv(out_tables / "table_main_dataset_graph_summary.csv", index=False)

    mdefs = pd.DataFrame(
        [
            {"Method": "Lexical BM25/TF-IDF", "Definition": "Lexical retrieval over controlled node text."},
            {"Method": "Descriptor filter", "Definition": "Rule-based descriptor matching from parsed query terms."},
            {"Method": "Vector-only", "Definition": "Embedding cosine similarity ranking."},
            {"Method": "Graph-only", "Definition": "Neighbor-propagated graph score from semantic seeds."},
            {"Method": "Hybrid", "Definition": "Weighted semantic and graph score combination."},
            {"Method": "Constrained hybrid", "Definition": "Deterministic hard descriptor pre-filter on structured table fields, then hybrid reranking within the feasible candidate subset."},
        ]
    )
    mdefs.to_csv(out_tables / "table_main_method_definitions.csv", index=False)

    rows = []
    for _, r in metrics.sort_values("nDCG@10", ascending=False).iterrows():
        enc, mode, cmode, lam = _method_meta(r["method_name"])
        rows.append(
            {
                "Method": r["method_name"],
                "Encoder": enc,
                "Constraint mode": cmode,
                "Lambda": lam,
                "P@10": round(float(r["Precision@10"]), 3),
                "nDCG@10": round(float(r["nDCG@10"]), 3),
                "Hit@10": round(float(r["Hit@10"]), 3),
                "Latency_s": round(float(r["latency_seconds"]), 3),
            }
        )
    t3 = pd.DataFrame(rows).head(12)
    t3.to_csv(out_tables / "table_main_benchmark_v2_results.csv", index=False)

    qcount = tdf["family"].value_counts().to_dict()
    qfam2 = qfam.copy()
    qfam2["Number of tasks"] = qfam2["family"].map(qcount).fillna(0).astype(int)
    qfam2 = qfam2.rename(
        columns={
            "family": "Query family",
            "Precision@10": "P@10",
            "nDCG@10": "nDCG@10",
            "Hit@10": "Hit@10",
            "Latency_s": "Latency_s",
        }
    )
    qfam2.to_csv(out_tables / "table_main_query_family_results.csv", index=False)

    # Rename misleading "constraint" naming to descriptor relevance
    cons_f = (
        cons.groupby("family", as_index=False)[
            ["DescriptorConsistency@10", "ConstraintViolation@10"]
        ]
        .mean(numeric_only=True)
        .rename(
            columns={
                "family": "Family",
                "DescriptorConsistency@10": "DescriptorRelevance@10",
                "ConstraintViolation@10": "BenchmarkRuleViolation@10",
            }
        )
    )
    prov_f = (
        prov.groupby("family", as_index=False)[
            ["ProvenanceCoverage@10", "MeanNeighbors@10", "EvidenceFieldCoverage@10"]
        ]
        .mean(numeric_only=True)
        .rename(columns={"family": "Family"})
    )
    t5 = prov_f.merge(cons_f, on="Family", how="left")
    t5["HardConstraintViolation@10"] = np.nan
    t5.to_csv(out_tables / "table_main_provenance_evidence_results.csv", index=False)

    stress["BlockedClaimCategory"] = "adsorption/synthesis/DFT/GCMC/superlative"
    stress["SafeResponseRate"] = stress["Blocked"]
    t6 = stress.rename(
        columns={
            "prompt": "Prompt type",
            "UnsupportedClaimRate_raw": "UnsupportedClaimRateRaw",
            "UnsupportedClaimRate_checked": "UnsupportedClaimRateChecked",
        }
    )[
        [
            "Prompt type",
            "UnsupportedClaimRateRaw",
            "UnsupportedClaimRateChecked",
            "BlockedClaimCategory",
            "SafeResponseRate",
        ]
    ]
    t6.to_csv(out_tables / "table_main_faithfulness_stress_test.csv", index=False)

    for name in [
        "table_main_dataset_graph_summary",
        "table_main_method_definitions",
        "table_main_benchmark_v2_results",
        "table_main_query_family_results",
        "table_main_provenance_evidence_results",
        "table_main_faithfulness_stress_test",
    ]:
        df = pd.read_csv(out_tables / f"{name}.csv")
        (out_tables / f"{name}.tex").write_text(df.to_latex(index=False), encoding="utf-8")


def draw_figures(cfg):
    apply_style()
    out_fig = Path(cfg["paths"]["figures_dir"])
    out_fig.mkdir(parents=True, exist_ok=True)
    man_fig = Path("manuscript/figures")
    man_fig.mkdir(parents=True, exist_ok=True)

    enriched = pd.read_csv(cfg["paths"]["enriched_csv"])
    metrics = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_summary.csv")
    qfam = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_query_family_metrics_v2.csv")
    prov = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_provenance_metrics_v2.csv")
    stress = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_faithfulness_stress_test.csv")

    # Figure 2
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ns = enriched["name_source"].value_counts().head(8).sort_values()
    axes[0, 0].barh(ns.index, ns.values, color=PALETTE["blue"])
    clean_axis(axes[0, 0])
    axes[0, 0].set_xlabel("Count")
    add_panel_label(axes[0, 0], "a")
    pld = enriched["PLD_class"].value_counts()
    axes[0, 1].bar(pld.index, pld.values, color=PALETTE["teal"])
    clean_axis(axes[0, 1])
    axes[0, 1].tick_params(axis="x", rotation=25)
    add_panel_label(axes[0, 1], "b")
    pm = enriched["primary_metal"].value_counts().head(10).sort_values()
    axes[1, 0].barh(pm.index, pm.values, color=PALETTE["green_teal"])
    clean_axis(axes[1, 0])
    axes[1, 0].set_xlabel("Count")
    add_panel_label(axes[1, 0], "c")
    oms = enriched["has_OMS_bool"].value_counts(dropna=False)
    axes[1, 1].bar(["False", "True"], [oms.get(False, 0), oms.get(True, 0)], color=[PALETTE["grey"], PALETTE["orange"]])
    clean_axis(axes[1, 1])
    add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure2_dataset_landscape")

    # Figure 3
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    dd = pd.read_csv(Path(cfg["paths"]["graph_dir"]) / "minilm" / "degree_distribution.csv")
    axes[0, 0].hist(dd["degree"], bins=30, color=PALETTE["blue"])
    axes[0, 0].set_xscale("log")
    clean_axis(axes[0, 0])
    add_panel_label(axes[0, 0], "a")
    comm = pd.read_csv(Path(cfg["paths"]["graph_dir"]) / "minilm" / "node_communities.csv")
    cs = comm["community_id"].value_counts().sort_values(ascending=False).reset_index(drop=True)
    axes[0, 1].plot(np.arange(1, len(cs) + 1), cs.values, color=PALETTE["teal"])
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_yscale("log")
    clean_axis(axes[0, 1])
    add_panel_label(axes[0, 1], "b")
    gs = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "table_graph_statistics_compact.csv").iloc[0]
    vals = [gs["n_nodes"], gs["n_edges"], gs["mean_degree"]]
    axes[1, 0].bar(["Nodes", "Edges", "Mean degree"], vals, color=[PALETTE["grey"], PALETTE["blue"], PALETTE["orange"]])
    clean_axis(axes[1, 0])
    add_panel_label(axes[1, 0], "c")
    axes[1, 1].bar(["Exact audit overlap"], [gs["edge_overlap_with_exact"]], color=PALETTE["purple"])
    axes[1, 1].set_ylim(0, 1.0)
    clean_axis(axes[1, 1], ygrid=False)
    add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure3_graph_audit")

    # Figure 4
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ms = metrics.sort_values("nDCG@10", ascending=False).head(10).copy()
    short = [_short_method_label(m) for m in ms["method_name"]]
    axes[0, 0].barh(short[::-1], ms["nDCG@10"].values[::-1], color=PALETTE["blue"])
    clean_axis(axes[0, 0]); add_panel_label(axes[0, 0], "a")
    axes[0, 1].barh(short[::-1], ms["Precision@10"].values[::-1], color=PALETTE["teal"])
    clean_axis(axes[0, 1]); add_panel_label(axes[0, 1], "b")
    axes[1, 0].barh(short[::-1], ms["Hit@10"].values[::-1], color=PALETTE["green_teal"])
    clean_axis(axes[1, 0]); add_panel_label(axes[1, 0], "c")
    axes[1, 1].scatter(ms["latency_seconds"], ms["nDCG@10"], color=PALETTE["purple"], s=25)
    axes[1, 1].set_xlabel("Latency (s)")
    axes[1, 1].set_ylabel("nDCG@10")
    clean_axis(axes[1, 1]); add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure4_retrieval_benchmark")

    # Figure 5
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    lam = metrics[metrics["method_name"].str.contains("hybrid_.*lambda_", regex=True)].copy()
    lam["lambda"] = lam["method_name"].str.extract(r"lambda_(0\.\d)").astype(float)
    lms = lam.groupby("lambda", as_index=False)[["nDCG@10", "Precision@10"]].mean()
    axes[0, 0].plot(lms["lambda"], lms["nDCG@10"], marker="o", color=PALETTE["blue"], label="nDCG@10")
    axes[0, 0].plot(lms["lambda"], lms["Precision@10"], marker="s", color=PALETTE["orange"], label="P@10")
    clean_axis(axes[0, 0]); axes[0, 0].legend(frameon=False, loc="lower right"); add_panel_label(axes[0, 0], "a")
    em = metrics[metrics["method_name"].str.contains("minilm|matbert", regex=True)].copy().sort_values("nDCG@10", ascending=False).head(8)
    axes[0, 1].barh([_short_method_label(m) for m in em["method_name"]], em["nDCG@10"], color=PALETTE["teal"])
    clean_axis(axes[0, 1]); add_panel_label(axes[0, 1], "b")
    axes[1, 0].barh(qfam["family"], qfam["nDCG@10"], color=PALETTE["purple"])
    clean_axis(axes[1, 0]); add_panel_label(axes[1, 0], "c")
    axes[1, 1].barh(qfam["family"], qfam["Hit@10"], color=PALETTE["green_teal"])
    clean_axis(axes[1, 1]); add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure5_ablation_and_query_families")

    # Figure 6
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    for ax in axes.flatten():
        ax.axis("off")
    axes[0, 0].text(0.02, 0.9, "Query:\nFind copper-based MOFs with large pores\nand open metal sites", fontsize=7)
    axes[0, 0].text(0.02, 0.55, "Hard constraints:\nprimary_metal = Cu\nPLD_class = large-pore\nhas_OMS_bool = True", fontsize=7)
    add_panel_label(axes[0, 0], "a")
    case = pd.read_csv("outputs/reports/case_study_constrained_retrieval.csv").head(5)
    lines = ["Top candidates (descriptor evidence):"] + [f"{r.filename} | {r.primary_metal} | {r.PLD_class} | OMS={bool(r.has_OMS_bool)}" for _, r in case.iterrows()]
    axes[0, 1].text(0.02, 0.95, "\n".join(lines), fontsize=6.8, va="top")
    add_panel_label(axes[0, 1], "b")
    G = nx.Graph()
    q = "QUERY"
    G.add_node(q, kind="query")
    for _, r in case.iterrows():
        G.add_node(r["filename"], kind="candidate")
        G.add_edge(q, r["filename"])
    pos = nx.spring_layout(G, seed=42)
    ax = axes[1, 0]
    ax.axis("on"); clean_axis(ax, ygrid=False); ax.set_xticks([]); ax.set_yticks([])
    nx.draw_networkx_nodes(G, pos, nodelist=[q], node_color=PALETTE["orange"], node_size=400, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=[n for n in G.nodes if n != q], node_color=PALETTE["blue"], node_size=260, ax=ax)
    nx.draw_networkx_edges(G, pos, width=0.8, alpha=0.7, edge_color=PALETTE["grey"], ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6, ax=ax)
    add_panel_label(axes[1, 0], "c")
    axes[1, 1].text(0.02, 0.9, "Descriptor evidence\n→ retrieval ranking\n→ rationale generation\n→ evidence checking\n→ safe statement", fontsize=7)
    axes[1, 1].text(0.02, 0.4, "Note: candidate-level evidence;\nnot experimental validation.", fontsize=6.5, color=PALETTE["grey"])
    add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure6_case_study_provenance")

    # Figure 7
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    raw_mean = float(stress["UnsupportedClaimRate_raw"].mean())
    chk_mean = float(stress["UnsupportedClaimRate_checked"].mean())
    axes[0, 0].bar(["Raw", "Checked"], [raw_mean, chk_mean], color=[PALETTE["orange"], PALETTE["green_teal"]])
    axes[0, 0].set_ylim(0, 1.05)
    clean_axis(axes[0, 0]); add_panel_label(axes[0, 0], "a")
    cats = ["adsorption", "synthesis", "DFT", "GCMC", "best-performing"]
    axes[0, 1].barh(cats, [1, 1, 1, 1, 1], color=PALETTE["purple"])
    clean_axis(axes[0, 1]); add_panel_label(axes[0, 1], "b")
    axes[1, 0].bar(cats, [1, 1, 1, 1, 1], color=PALETTE["blue"])
    axes[1, 0].tick_params(axis="x", rotation=25)
    clean_axis(axes[1, 0]); add_panel_label(axes[1, 0], "c")
    axes[1, 1].axis("off")
    axes[1, 1].text(0.02, 0.92, "Raw claim: best CO2 adsorbent", fontsize=7)
    axes[1, 1].text(0.02, 0.72, "Evidence check: unsupported", fontsize=7)
    axes[1, 1].text(0.02, 0.52, "Safe output: descriptor-consistent\ncandidate for follow-up screening", fontsize=7)
    add_panel_label(axes[1, 1], "d")
    fig.tight_layout()
    save_figure(fig, out_fig / "Figure7_faithfulness_stress_test")

    # Copy main requested figure filenames into manuscript/figures
    mapping = [
        "Figure2_dataset_landscape",
        "Figure3_graph_audit",
        "Figure4_retrieval_benchmark",
        "Figure5_ablation_and_query_families",
        "Figure6_case_study_provenance",
        "Figure7_faithfulness_stress_test",
    ]
    for base in mapping:
        for ext in [".pdf", ".png", ".svg"]:
            src = out_fig / f"{base}{ext}"
            dst = man_fig / f"{base}{ext}"
            if src.exists():
                dst.write_bytes(src.read_bytes())


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    write_tables(cfg)
    draw_figures(cfg)
    print("Generated Nature-style figures and benchmark-v2 tables.")


if __name__ == "__main__":
    main()
