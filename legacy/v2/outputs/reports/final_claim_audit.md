# Final Claim Audit

| claim | supporting figure/table/output | status | revised wording (if needed) |
|---|---|---|---|
| Curation preserves full row continuity (12,020 rows; row loss 0). | `outputs/tables/table_dataset_statistics_compact.tex` | supported | keep as written |
| Sparse graph is frugal and auditable with exact-overlap reporting. | `outputs/tables/table_graph_statistics_compact.tex` | supported | keep as written |
| Constrained hybrid retrieval reaches nDCG@10 = 0.647 at λ=0.9. | `outputs/tables/table_constrained_retrieval_compact.tex`, `outputs/figures/fig_lambda_ablation.pdf` | supported | keep benchmark-scoped wording |
| Descriptor filter is a strong transparent baseline. | `outputs/tables/table_baseline_comparison_compact.tex`, `outputs/figures/fig_baseline_comparison_ndcg.pdf` | supported | keep as written |
| Case-study provenance includes graph-neighbor support for top-ranked items. | `outputs/tables/table_case_study_candidates_compact.tex`, `outputs/reports/partial_graph_source_report.md`, `outputs/figures/fig_retrieval_partial_graph.pdf` | needs caution | top-ranked items show graph_score = 0; use “graph-neighbor provenance where available” |
| Evidence checking reduces unsupported claims from raw to checked outputs. | `outputs/tables/table_llm_faithfulness_comparison_compact.tex`, `outputs/figures/fig_llm_faithfulness_raw_vs_checked.pdf` | supported | keep as written |
| Framework provides experimental adsorption/synthesis validation. | no external validation dataset present | unsupported | keep descriptor-relevance + faithfulness framing only |
| Framework is a decision-support system for prioritized hypotheses. | `frugal_graphrag_mof_manuscript.tex` (Introduction/Conclusion/Validation status) | supported | keep as written |