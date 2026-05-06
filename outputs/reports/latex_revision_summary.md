# LaTeX Revision Summary

## Sections changed
- Title and front matter (affiliations/correspondence alignment)
- Abstract (rewritten with generated benchmark metrics and limitations)
- Introduction (problem framing, positioning, explicit contributions)
- Methods (2.1--2.8 style coverage: curation, node text, embeddings, sparse graph, retrieval baselines, descriptor-relevance tasks, faithfulness, reproducibility)
- Results (3.1--3.7 structure with benchmark-focused reporting)
- Discussion (trade-offs, baseline interpretation, faithfulness implications, limitations, future work)
- Conclusion (balanced decision-support framing)
- Data/Code availability (reproducibility assets and GitHub/Zenodo placeholders)

## Tables inserted via generated artifacts
- `outputs/tables/table_dataset_statistics.tex`
- `outputs/tables/table_name_source_breakdown.tex`
- `outputs/tables/table_graph_statistics.tex`
- `outputs/tables/table_baseline_comparison.tex`
- `outputs/tables/table_lambda_ablation.tex`
- `outputs/tables/table_embedding_comparison.tex`
- `outputs/tables/table_llm_faithfulness.tex`

## Figures inserted
- `outputs/figures/fig_name_source_distribution.pdf`
- `outputs/figures/fig_pld_distribution.pdf`
- `outputs/figures/fig_primary_metal_distribution.pdf`
- `outputs/figures/fig_graph_degree_distribution.pdf`
- `outputs/figures/fig_community_size_distribution.pdf`
- `outputs/figures/fig_baseline_comparison_ndcg.pdf`
- `outputs/figures/fig_lambda_ablation.pdf`
- `outputs/figures/fig_embedding_comparison.pdf`
- `outputs/figures/fig_retrieval_provenance_case_study.pdf`
- `outputs/figures/fig_runtime_profile.pdf`

## Claims weakened or strengthened
- Strengthened: explicit benchmark reporting (descriptor-filter, lexical, vector-only, graph-only, hybrid, lambda ablation, graph stats, faithfulness).
- Weakened/controlled: no adsorption/synthesis/DFT/GCMC claims; explicit validation-status paragraph added.
- Clarified: current evaluation is descriptor-relevance + retrieval faithfulness, not experimental validation.

## Missing files / TODOs
- MatBERT comparison is not fully populated in current outputs; manuscript includes TODO to rerun with `--run-matbert`.
- External validation dataset is absent; manuscript states this explicitly.
- GitHub and Zenodo DOI placeholders remain TODO.

## Unsupported-claim safety
- Manuscript now explicitly avoids unsupported experimental discovery claims and includes a dedicated validation-status warning.

## Compile status
- Compiled successfully with `latexmk -pdf -interaction=nonstopmode frugal_graphrag_mof_manuscript.tex`.
- PDF generated: `frugal_graphrag_mof_manuscript.pdf`.
- Remaining output includes non-fatal overfull box warnings and one bibliographic warning (`lewis2020` empty pages field).
