# Figure Refinement Report

- Old workflow Figure 1 replaced with `fig_architecture_mofrag.jpg/.pdf` in manuscript as `\label{fig:architecture}`.
- Regenerated Nature-style figures with consistent matplotlib rcParams, colorblind-safe palette, cleaned spines, and 600 dpi export.
- New/updated plot files include all requested distribution, benchmark, ablation, faithfulness, runtime, and partial-graph figures in PDF and PNG.
- Partial graph data source: CSV fallback (`neo4j.enabled=false` in `config.yaml`); Neo4j extraction attempt logged.
- Case-study check: top candidates have `graph_score = 0`; interpretation updated to semantic-dominant constrained ranking with graph provenance shown where available.

## Generated PDF figures

- `fig_architecture_mofrag.pdf`
- `fig_baseline_comparison_ndcg.pdf`
- `fig_community_size_distribution.pdf`
- `fig_constrained_retrieval_comparison.pdf`
- `fig_embedding_comparison.pdf`
- `fig_graph_degree_distribution.pdf`
- `fig_lambda_ablation.pdf`
- `fig_llm_faithfulness_raw_vs_checked.pdf`
- `fig_name_source_distribution.pdf`
- `fig_pipeline_architecture.pdf`
- `fig_pld_distribution.pdf`
- `fig_primary_metal_distribution.pdf`
- `fig_retrieval_partial_graph.pdf`
- `fig_retrieval_partial_graph_simplified.pdf`
- `fig_retrieval_provenance_case_study.pdf`
- `fig_runtime_profile.pdf`

## Generated PNG figures

- `fig_baseline_comparison_ndcg.png`
- `fig_community_size_distribution.png`
- `fig_constrained_retrieval_comparison.png`
- `fig_embedding_comparison.png`
- `fig_graph_degree_distribution.png`
- `fig_lambda_ablation.png`
- `fig_llm_faithfulness_raw_vs_checked.png`
- `fig_name_source_distribution.png`
- `fig_pipeline_architecture.png`
- `fig_pld_distribution.png`
- `fig_primary_metal_distribution.png`
- `fig_retrieval_partial_graph.png`
- `fig_retrieval_partial_graph_simplified.png`
- `fig_retrieval_provenance_case_study.png`
- `fig_runtime_profile.png`