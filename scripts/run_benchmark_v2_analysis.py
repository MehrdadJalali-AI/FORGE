import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forge.evaluation.benchmark import relevance_mask


def _constraint_ok(row: pd.Series, rel: dict, df: pd.DataFrame) -> bool:
    r = pd.DataFrame([row.to_dict()])
    try:
        return bool(relevance_mask(df=pd.concat([df.iloc[:0], r], ignore_index=True), rel=rel)[0])
    except Exception:
        return False


def _family_map(tasks: list[dict]) -> dict:
    fmap = {}
    for t in tasks:
        family = t.get("family", "unassigned")
        fmap[t["id"]] = family
    return fmap


def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    tasks_path = Path("outputs/benchmarks/forge_query_benchmark_v2.json")
    tasks = json.loads(tasks_path.read_text(encoding="utf-8")).get("tasks", [])
    task_rel = {t["id"]: t.get("relevance", {}) for t in tasks}
    fmap = _family_map(tasks)

    nodes = pd.read_csv(cfg["paths"]["enriched_csv"])
    rankings = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "all_rankings.csv")
    summary = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_summary.csv")

    primary_method = "constrained_hybrid_minilm_lambda_0.9"
    if primary_method not in set(rankings["method_name"].astype(str)):
        primary_method = summary.sort_values("nDCG@10", ascending=False).iloc[0]["method_name"]

    pr = rankings[rankings["method_name"] == primary_method].copy()
    top10 = pr[pr["rank"] <= 10].copy()

    constraints = []
    for task_id, g in top10.groupby("task_id"):
        rel = task_rel.get(task_id, {})
        sat = g.apply(lambda row: _constraint_ok(row, rel, nodes), axis=1)
        constraints.append(
            {
                "task_id": task_id,
                "family": fmap.get(task_id, "unassigned"),
                "ConstraintSatisfaction@10": float(np.mean(sat)),
                "ConstraintViolation@10": float(1.0 - np.mean(sat)),
                "DescriptorConsistency@10": float(np.mean(sat)),
            }
        )
    cdf = pd.DataFrame(constraints)

    edges = pd.read_csv(Path(cfg["paths"]["graph_dir"]) / "minilm" / "edges_topk_hnsw.csv")
    nbr = {}
    for _, r in edges.iterrows():
        nbr.setdefault(r["source"], []).append(r["target"])
        nbr.setdefault(r["target"], []).append(r["source"])

    node_index = nodes.set_index("filename")
    prov_rows = []
    for task_id, g in top10.groupby("task_id"):
        rel = task_rel.get(task_id, {})
        has_n = []
        mean_n = []
        consistent_n = []
        evidence_cov = []
        for _, row in g.iterrows():
            fn = row["filename"]
            neigh = nbr.get(fn, [])
            has_n.append(1 if len(neigh) > 0 else 0)
            mean_n.append(len(neigh))
            if neigh:
                ndf = node_index.loc[[n for n in neigh if n in node_index.index]].reset_index()
                if len(ndf):
                    cm = relevance_mask(ndf, rel)
                    consistent_n.append(float(np.mean(cm)))
                else:
                    consistent_n.append(0.0)
            else:
                consistent_n.append(0.0)
            evidence_fields = ["primary_metal", "PLD_class", "PLD", "LCD", "AV_VF", "ASA_m2_g", "has_OMS_bool"]
            cov = np.mean([pd.notna(row.get(k)) for k in evidence_fields])
            evidence_cov.append(float(cov))

        prov_rows.append(
            {
                "task_id": task_id,
                "family": fmap.get(task_id, "unassigned"),
                "ProvenanceCoverage@10": float(np.mean(has_n)),
                "MeanNeighbors@10": float(np.mean(mean_n)),
                "DescriptorConsistentNeighbors@10": float(np.mean(consistent_n)),
                "EvidenceFieldCoverage@10": float(np.mean(evidence_cov)),
            }
        )
    pdf = pd.DataFrame(prov_rows)

    mtask = pd.read_csv(Path(cfg["paths"]["benchmark_dir"]) / "metrics_by_task.csv")
    s = mtask[mtask["method_name"] == primary_method].copy()
    s["family"] = s["task_id"].map(fmap).fillna("unassigned")
    strat = (
        s.groupby("family", as_index=False)[["Precision@10", "nDCG@10", "Hit@10", "latency_seconds"]]
        .mean(numeric_only=True)
        .rename(columns={"latency_seconds": "Latency_s"})
        .sort_values("nDCG@10", ascending=False)
    )

    out_tables = Path(cfg["paths"]["tables_dir"])
    out_reports = Path(cfg["paths"]["reports_dir"])
    out_tables.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    cdf.to_csv(out_tables / "table_constraint_metrics_v2.csv", index=False)
    pdf.to_csv(out_tables / "table_provenance_metrics_v2.csv", index=False)
    strat.to_csv(out_tables / "table_query_family_metrics_v2.csv", index=False)

    report = [
        "# Benchmark v2 analysis",
        "",
        f"- Primary method for analysis: `{primary_method}`",
        f"- Number of benchmark tasks: {len(tasks)}",
        "",
        "## Query-family stratified metrics",
        strat.to_markdown(index=False),
        "",
        "## Constraint and descriptor consistency metrics (@10)",
        cdf.groupby("family", as_index=False)[["ConstraintSatisfaction@10", "ConstraintViolation@10", "DescriptorConsistency@10"]]
        .mean(numeric_only=True)
        .to_markdown(index=False),
        "",
        "## Provenance and evidence metrics (@10)",
        pdf.groupby("family", as_index=False)[["ProvenanceCoverage@10", "MeanNeighbors@10", "DescriptorConsistentNeighbors@10", "EvidenceFieldCoverage@10"]]
        .mean(numeric_only=True)
        .to_markdown(index=False),
    ]
    (out_reports / "benchmark_v2_analysis.md").write_text("\n".join(report), encoding="utf-8")
    print("Wrote benchmark v2 analysis artifacts.")


if __name__ == "__main__":
    main()
