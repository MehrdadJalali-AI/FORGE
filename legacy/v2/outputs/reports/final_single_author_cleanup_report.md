# Final Single-Author Cleanup Report

- only Mehrdad Jalali remains as author: yes
- only SRH affiliation remains: yes
- corresponding author fixed: yes
- Contributions.. fixed: yes
- Validation status.. fixed: yes
- abstract graph-provenance wording softened: yes
- Figure 1 architecture retained: yes
- Figure 9 caption updated: yes
- Figure 11 caption softened: yes
- no co-author affiliations remain: yes

## Figures regenerated/updated
- `outputs/figures/fig_lambda_ablation.pdf` and `.png` regenerated using actual metrics at λ = 0.3, 0.5, 0.7, 0.9.
- `outputs/figures/fig_retrieval_partial_graph.pdf` and `.png` regenerated with deterministic query-candidate-neighbor layout and legend.
- All core manuscript figures re-exported in consistent Nature-style formatting.

## Float and structure checks
- `\usepackage{placeins}` is enabled.
- `\FloatBarrier` inserted before Discussion, Conclusion, Data and Code Availability, and References.

## Compile status
- compile command: `latexmk -pdf -interaction=nonstopmode frugal_graphrag_mof_manuscript.tex`
- compile result: success
- pdf path: `frugal_graphrag_mof_manuscript.pdf`

## Remaining TODOs
- `GitHub: TODO` remains in Data and Code Availability.
- `Zenodo DOI: TODO` remains in Data and Code Availability.
- Overfull hbox warnings remain (typesetting polish only, not blocking).