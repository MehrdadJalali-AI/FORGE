# Claim Audit After Plot Refinement

| claim | supporting evidence | status | suggested wording |
|---|---|---|---|
| Sparse graph is frugal and auditable. | `outputs/tables/table_graph_statistics_compact.tex` | supported | keep as written; include exact overlap and density together. |
| Constrained hybrid improves descriptor-relevance ranking. | `outputs/tables/table_constrained_retrieval_compact.tex`, `outputs/figures/fig_constrained_retrieval_comparison.pdf` | supported | keep benchmark-scoped wording. |
| Descriptor filter is a strong control baseline. | `outputs/tables/table_baseline_comparison_compact.tex` | supported | keep explicit control framing. |
| Case-study ranking has graph contribution in top candidates. | `outputs/reports/case_study_constrained_retrieval.csv` | needs caution | top candidates show `graph_score=0`; describe as semantic-dominant with graph provenance where available. |
| Faithfulness filtering reduces unsupported claims from raw to checked output. | `outputs/tables/table_llm_faithfulness_comparison_compact.tex` | supported | keep with raw-vs-checked context. |
| Framework demonstrates experimental discovery performance. | no external adsorption/synthesis validation file | unsupported | limit claim to descriptor-relevance retrieval and evidence control. |