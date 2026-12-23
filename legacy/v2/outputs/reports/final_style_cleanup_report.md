# Final style cleanup report

This report tracks the style / layout / disclaimer-cleanup pass applied to the
FORGE manuscript after the NMI-strengthening revision. The pass changes only
wording, placement, and table/figure layout — it does not change any reported
numerical result.

## Compilation status

- `manuscript/main.pdf`: compiled cleanly via `latexmk -pdf` (**38 pages**).
- `manuscript/supplementary/Supplementary_Information.pdf`: compiled cleanly
  via `latexmk -pdf` (4 pages).
- `scripts/check_manuscript_consistency.py`: `CONSISTENCY_CHECK_OK`.
- No undefined references, no missing citations.
- Figures 1 and 6 image files unchanged (md5 verified).
- Remaining `Overfull \hbox` warnings: 14 minor warnings, max `47.98pt` (from
  the long benchmark-v2 results table column). The previous 230pt and 91pt
  warnings on the path-string lines were eliminated by reordering `\path` /
  `\shortpath` usage.

## Files modified

- `manuscript/main.tex`
- `manuscript/references.bib` (3 new bib entries added)
- `manuscript/tables/table_main_graph_contribution.tex` (Table 8 redesigned)
- `manuscript/tables/table_main_forge_qna_compact.tex` (disclaimer wording
  softened)
- `manuscript/tables/forge_qna_examples.tex` (disclaimer wording softened in
  the long-form SI Table S1 source)

## Figure 1 placement (Task 2)

Fixed. The figure environment now uses `\begin{figure}[H]` (anchored at its
source position, courtesy of the already-loaded `float` package) together with
`\FloatBarrier` on both sides, so it no longer drifts to the top of a page
already occupied by Section 2.1 prose. In the compiled PDF the layout is:

- **Page 7**: Section 2.1 prose, ending cleanly with "...yielding
  descriptor-consistent prioritized candidates together with evidence bundles
  and graph-neighbor provenance for inspection."
- **Page 8**: Figure 1 (full-page, height capped at `0.70\textheight`).
- **Page 9**: Section 2.2 (Formalization of constrained scientific GraphRAG)
  begins.

Figure 1 caption was also shortened to the requested wording, ending with "The
figure is conceptual and summarizes descriptor-grounded retrieval and
evidence-checked reporting." The optional short caption
`Conceptual representation of the FORGE applicability domain and workflow` is
attached for the List of Figures.

## Figure 6 readability (Task 5)

Fixed. The figure environment now uses `\begin{figure}[p]` and
`\includegraphics[width=\textwidth, height=0.82\textheight, keepaspectratio]`,
giving Figure 6 a dedicated float page near Section 3.9. The caption was
replaced with the requested polished panel-labeled text ending in "The figure
summarizes candidate-level retrieval evidence, provenance, and evidence-checked
reporting for follow-up screening."

## Table 8 redesign (Task 4)

Fully redesigned to a clean 4-column compact main-text version
(`Comparison`, `Query family`, `ΔnDCG@10`, `Interpretation`) with the user's
specified six rows. The "Notes" column with awkward word breaks is removed.
Full per-family / per-metric details remain in Supplementary Table S3
(`tab:si_graph_contribution`). New main-text caption explicitly points to
"Supplementary Table~S3" for the full table.

## 34 vs 32 task clarification (Task 3)

Reconciled consistently across:
- **Abstract**: now reads "On a 34-task descriptor-relevance benchmark, of
  which 32 tasks contain at least one relevant item under the programmatic
  relevance rule, descriptor filtering is a transparent baseline..."
- **Section 2.9 (Descriptor-relevance benchmark protocol)**: "The benchmark
  contains 34 task definitions; 32 tasks contain at least one relevant item
  under the programmatic relevance rule and are used for metric averaging and
  bootstrap CIs."
- **Section 2.10 (Statistical uncertainty analysis)**: "The benchmark
  contains 34 task definitions; 32 of these scored tasks contain at least one
  relevant item under the programmatic relevance rule..."
- **Section 3.4 (Benchmark-v2 retrieval performance)**: "Benchmark-v2
  contains 34 descriptor-relevance task definitions...; 32 of these tasks are
  scored under the programmatic relevance rule..."
- **Section 3.5 (Bootstrap CIs)**: "Task-level non-parametric bootstrap
  (10,000 resamples, seed 42; Sec. 2.10) over the 34 benchmark-v2 task
  definitions, of which 32 are scored under the programmatic relevance rule..."
- **Table 3 caption**: "Primary benchmark-v2 retrieval results over 32 scored
  tasks (out of 34 task definitions)."
- **Discussion**: "On the 32 scored benchmark-v2 tasks (out of 34 task
  definitions)..."
- **Limitations**: "...the current benchmark is query-template based with 34
  task definitions, of which 32 contain at least one relevant item..."

The reported numerical values (P@10, nDCG@10, Hit@10, latency, paired deltas
and CIs) are unchanged because they were already computed over the 32 scored
tasks; only the wording is now precise and uniform.

## Repetitive disclaimer reduction (Task 1)

Verified by an automated scan of the compiled PDF text:

| Disclaimer pattern                                          | Occurrences |
|---|---|
| `no external adsorption[/synthesis/DFT/GCMC] validation dataset is included` | 0 |
| `does not imply experimental adsorption, synthesis, DFT or GCMC validation`   | 0 |
| `does not constitute experimental validation`                | 0 |
| `not adsorption or synthesis validation`                     | 0 |
| `not validated adsorption discoveries`                       | 0 |
| `not a substitute for simulation or experimental validation` | 0 |
| `ongoing work and will be required` (the single final statement) | **1** |

Specifically:
- **Abstract** ends with the positive scope: "descriptor-grounded retrieval,
  provenance inspection, and faithfulness-controlled hypothesis prioritization
  for follow-up materials screening."
- **Figure 1 caption** ends with the positive: "summarizes descriptor-grounded
  retrieval and evidence-checked reporting."
- **Figure 4 caption** ends with: "...descriptor-relevance benchmarking for
  evidence-grounded retrieval." (formerly "...not adsorption or synthesis
  validation").
- **Figure 6 caption** ends with: "...candidate-level retrieval evidence,
  provenance, and evidence-checked reporting for follow-up screening."
- **Case-study text** (Section 3.9): "These candidates are prioritized
  hypotheses for follow-up CO2 screening." (formerly "...not validated
  adsorption discoveries").
- **`\paragraph{Validation status}`** was replaced by a positive
  `\paragraph{Reporting status}` summarizing scope.
- **Data Availability** no longer states "No external adsorption/synthesis/
  DFT/GCMC validation dataset is included"; instead it points to the external
  validation template as preparation for future benchmarking.
- **Q&A tables** (compact main + long-form SI): "not adsorption validation"
  language replaced by "reported as prioritized hypotheses for follow-up
  screening" and explicit description of evidence-check blocking.

## Single final ongoing-work statement

Location: **Section 4 Discussion, "Limitations and ongoing work" paragraph**,
final sentence:

> "External adsorption-linked, synthesis-aware, DFT- or GCMC-supported
> validation is ongoing work and will be required before FORGE-prioritized
> candidates can be interpreted as performance-validated materials; in this
> direction we are extending the released external-validation template,
> integrating active-learning loops for iterative query refinement, and
> planning prospective expert-in-the-loop studies of candidate-report
> utility."

This is the only sentence in the manuscript that asserts the validation
limitation in full.

## New references added (Task 6)

Seven targeted references were wired into the Introduction and the
faithfulness sections; three new BibTeX entries were added to
`manuscript/references.bib`. None were fabricated.

### New BibTeX entries

- `ji2023hallucination` — Ji et al., "Survey of hallucination in natural
  language generation", ACM Computing Surveys 55(12), 248 (2023),
  doi:10.1145/3571730.
- `maynez2020faithfulness` — Maynez et al., "On faithfulness and factuality
  in abstractive summarization", ACL 2020, doi:10.18653/v1/2020.acl-main.173.
- `gao2024ragsurvey` — Gao et al., "Retrieval-augmented generation for large
  language models: A survey", arXiv:2312.10997 (2024).

### Existing entries newly cited

- `lewis2020` (RAG) — Introduction (RAG/GraphRAG sentence).
- `edge2024` (GraphRAG) — Introduction.
- `bran2023chemcrow` (ChemCrow / chemistry tool agents) — Introduction
  (Marwitz-context paragraph).
- `boiko2023autonomous` (autonomous chemistry research agents) — Introduction.

### Where they appear

- Introduction, "Existing approaches..." paragraph: `lewis2020`,
  `gao2024ragsurvey`, `edge2024` — to ground the RAG / GraphRAG framing.
- Introduction, Marwitz-context paragraph: `bran2023chemcrow`,
  `boiko2023autonomous` — to position FORGE next to LLM-based scientific
  agents.
- Section 2.12 (Evidence checking and claim taxonomy): `maynez2020faithfulness`,
  `ji2023hallucination` — to link the FORGE checker to standard faithfulness /
  hallucination definitions.
- Discussion, Faithfulness contribution paragraph: `ji2023hallucination`,
  `maynez2020faithfulness` — to reinforce the same framing.

## Supplementary consistency (Task 8)

- `manuscript/supplementary/Supplementary_Information.tex` exists, compiles
  cleanly, and uses S-numbered tables.
- Supplementary Table S1 (`tab:si_qna`) — full long-form FORGE query-response
  examples.
- Supplementary Table S2 (`tab:si_bootstrap_full`) — full bootstrap CIs across
  all 14 evaluated methods.
- Supplementary Table S3 (`tab:si_graph_contribution`) — full per-method,
  per-metric graph-contribution.
- Main text references "Supplementary Table~S1", "S2", "S3" verbatim in the
  matching contexts.

## Remaining layout warnings

After this pass the compiled main PDF has 14 minor `Overfull \hbox` warnings,
maximum overrun `47.98pt` (a wide column in the benchmark-v2 results table).
The largest pre-existing warnings (230pt and 91pt on
`\shortpath{outputs/reports/...}` lines) were eliminated by switching to
`\path{}` where breakable. No layout warning materially affects readability of
the rendered PDF, and the consistency check still reports
`CONSISTENCY_CHECK_OK`.
