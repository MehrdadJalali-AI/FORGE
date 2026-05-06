# Claim Audit After Final Cleanup

| claim | supporting evidence | status | revised wording |
|---|---|---|---|
| Curation preserves full row continuity (12,020 records). | `outputs/tables/table_dataset_statistics_compact.tex` | supported | keep as written |
| Sparse HNSW graph is auditable with exact-overlap reporting. | `outputs/tables/table_graph_statistics_compact.tex` | supported | keep with density and overlap together |
| Constrained hybrid reaches nDCG@10 = 0.647 at lambda=0.9. | `outputs/tables/table_constrained_retrieval_compact.tex; outputs/figures/fig_lambda_ablation.pdf` | supported | keep benchmark-scoped wording |
| Case-study includes graph-neighbor provenance. | `outputs/tables/table_case_study_candidates_compact.tex; outputs/figures/fig_retrieval_partial_graph.pdf` | needs caution | state: graph-neighbor provenance where available; top candidates have graph_score=0. |
| Unsupported-claim rate drops from raw to checked output. | `outputs/tables/table_llm_faithfulness_comparison_compact.tex; outputs/figures/fig_llm_faithfulness_raw_vs_checked.pdf` | supported | keep as written |
| Results indicate experimental validation or discovery. | `external/external_validation.csv (absent)` | unsupported | limit to descriptor-relevance retrieval and prioritized hypotheses. |