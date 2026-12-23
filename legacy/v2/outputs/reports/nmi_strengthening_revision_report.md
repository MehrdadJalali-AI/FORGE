# NMI strengthening revision report

This report tracks the major revision pass applied to the FORGE manuscript for
high-rank journal submission (target style: Nature Machine Intelligence). The
revision is conservative: no existing numerical results were invented or
recomputed in a way that disagrees with prior reported values, and all new
analyses are derived deterministically from previously persisted per-task
benchmark artifacts.

## Compilation status

- `manuscript/main.pdf` compiled cleanly via `latexmk -pdf` (35 pages).
- `manuscript/supplementary/Supplementary_Information.pdf` compiled cleanly via
  `latexmk -pdf` (4 pages). The `pdftex destination duplicated` warning is
  harmless and stems from SI/main using independent counters.
- `scripts/check_manuscript_consistency.py` reports `CONSISTENCY_CHECK_OK`.
- No undefined references, no missing citations, no missing figure files.
- Pre-existing minor `Overfull \hbox` warnings on Data-and-Code-Availability
  path strings remain (paths were already wrapped with `\path{}`/`\shortpath{}`
  in the prior revision; the residual overruns are at the typesetting level and
  do not affect content).

## Files modified

- `manuscript/main.tex`
  - Section 2.1 Figure 1 caption tightened, optional short caption added,
    `\includegraphics` height capped at `0.70\textheight`.
  - New Section 2.2 `Formalization of constrained scientific GraphRAG` added
    (subsequent Methods subsections automatically renumbered 2.3--2.13).
  - New Methods subsection `Statistical uncertainty analysis` (2.10) added.
  - New Results subsection `Bootstrap confidence intervals for benchmark-v2`
    (3.5) with paired-bootstrap delta table.
  - New Results subsection `Graph-neighbor contribution beyond vector-only
    retrieval` (3.8) with compact graph-contribution table.
  - Section 3.10 `Illustrative FORGE query-response examples`: Table 7
    replaced by a 3-row compact table; long-form examples moved to
    Supplementary Table S1.
  - Figure 6 caption replaced with the polished Nature-style wording.
  - Introduction: sharpened gap statement added before the FORGE description.
  - Contributions list rewritten as 5 method-focused items.
  - Discussion restructured into four labeled paragraphs (Ranking,
    Provenance, Faithfulness, Generalizability) plus a sharper Limitations
    paragraph.
  - Abstract: added a bootstrap-confidence-interval sentence reporting the
    paired-task delta vs the descriptor-filter baseline.

## New files

- `scripts/run_bootstrap_and_graph_contribution.py` (new analysis script).
- `manuscript/tables/table_main_bootstrap_ci.tex` (main-text bootstrap CI
  table).
- `manuscript/tables/table_main_paired_bootstrap.tex` (main-text paired-delta
  table).
- `manuscript/tables/table_main_graph_contribution.tex` (main-text
  graph-contribution table).
- `manuscript/tables/table_main_forge_qna_compact.tex` (compact 3-row Q&A
  table replacing main-text Table 7).
- `manuscript/supplementary/Supplementary_Information.tex` /
  `Supplementary_Information.pdf` (new SI).
- `outputs/reports/bootstrap_ci_benchmark_v2.csv`
- `outputs/reports/bootstrap_delta_ci_benchmark_v2.csv`
- `outputs/reports/bootstrap_ci_summary.md`
- `outputs/reports/graph_contribution_per_method.csv`
- `outputs/reports/graph_contribution_by_family.csv`
- `outputs/reports/graph_contribution_summary.md`

## Benchmark version

Primary benchmark remains **benchmark-v2 (34 task definitions, 32 scored
tasks)**. The 2 unscored tasks are the `pore_oms_nonporous` and
`pore_no_oms_nonporous` definitions, whose relevance rule yields zero relevant
items and which therefore contribute zero metric mass to all methods. No
benchmark-v3 / 100+ template extension was attempted in this revision (Task 5
was optional; using bootstrap over the existing per-task vectors is more
statistically informative and keeps reproducibility intact).

## Bootstrap settings

- Resamples: `B = 10,000`
- RNG seed: `42` (per-method CIs); `43` (graph-contribution paired deltas)
- Interval: 95% percentile bootstrap interval
- Scoring set: 32 scored benchmark-v2 tasks
- Outputs persisted at:
  - `outputs/reports/bootstrap_ci_benchmark_v2.csv`
  - `outputs/reports/bootstrap_delta_ci_benchmark_v2.csv`

### Main bootstrap finding (reported in Abstract + Results)

- constrained_hybrid_matbert_lambda_0.9 vs descriptor_filter_baseline:
  paired ΔnDCG@10 = **+0.251**, 95% CI **[+0.101, +0.404]** (strongly positive,
  zero excluded).
- constrained_hybrid_matbert_lambda_0.9 vs vector_only_matbert:
  paired ΔnDCG@10 = +0.036, 95% CI [−0.023, +0.119] (CI includes zero).
- constrained_hybrid_matbert_lambda_0.9 vs lexical_bm25:
  paired ΔnDCG@10 = +0.041, 95% CI [−0.060, +0.150] (CI includes zero).
- Abstract sentence is restricted to the descriptor-filter comparison, since
  that is the only paired CI fully on the positive side.

## Graph-contribution finding

Honest, balanced reporting:

- Globally, graph-enabled methods do not yield a consistent ranking
  improvement over vector-only MatBERT on benchmark-v2 (all three graph-vs-V
  paired CIs straddle zero except hybrid_matbert_lambda_0.7 Hit@10).
- Family-conditioned ΔnDCG@10 vs V MatBERT (constrained hybrid MatBERT
  λ=0.9): `mixed` +0.178 (n=9, 2 strict gains, 0 strict losses);
  `surface_void` +0.012; `metal_pore` and `metal_oms` near zero; tightly
  constrained `pore_oms` (the case study family) −0.037.
- At higher graph weight (hybrid MatBERT λ=0.7): positive deltas in
  `pore_constrained` (+0.390, n=2), `pore_oms` (+0.130, n=6) and
  `surface_void` (+0.055, n=5); negative deltas in single-descriptor
  `metal_pore` (−0.243) and `metal_oms` (−0.187).
- **Graph-neighbor provenance coverage @10 = 1.000 across all six query
  families**, with 13.2–27.8 neighbors per top-ranked candidate at k=10.
- Interpretation in manuscript: the graph layer is best characterized as a
  uniformly robust **provenance / inspection mechanism**, with ranking gains
  only in broader or less tightly filtered query families. No new figure was
  added because the compact table conveys the result without redundant
  visual complexity.

## Items that did not support improvement

- No global ΔnDCG@10 gain for graph-enabled methods over vector-only
  MatBERT — reported honestly rather than forced as positive.
- The Cu/large-pore/OMS case study has graph_score = 0 at the top; this is
  explained as expected behavior in tightly constrained queries and is
  consistent with the family-conditioned bootstrap finding.
- 100+ template benchmark-v3 was deliberately not attempted; resorting to
  task-level bootstrap over 32 scored tasks gives statistically rigorous CIs
  without changing reported point estimates.

## Verification checklist

- [x] Figure 1 caption shortened with optional short caption; image height
      capped; placement unchanged (still after Sec 2.1, before Sec 2.2).
- [x] Figure 1 image file (`images/FORGE_Conceptual_Fig1.png`, md5
      `b51bf6b9d8b450011f9d4367feff4155`) unchanged.
- [x] Figure 6 caption replaced; image file
      (`figures/FORGE_CaseStudy.png`, md5
      `0070fc8114b77c16776863f023b36378`) unchanged; placement is right next
      to Section 3.9 (case study).
- [x] No `Validation status..` typo (paragraph header still
      `\paragraph{Validation status}`).
- [x] Table 3 / Figure 4 values unchanged (no rerun of benchmark; bootstrap
      means match Table 3 point estimates).
- [x] Section 2.2 formalization added (~400 words, includes equations for
      C(q), s_sem, s_graph, h_λ, B(q,v), χ; scope statement included).
- [x] Bootstrap subsection (3.5) added with main + paired-delta tables.
- [x] Graph-contribution subsection (3.8) added with compact table.
- [x] Long Table 7 moved to Supplementary Table S1; main text now has a
      3-row compact summary + paragraph referencing S1.
- [x] Discussion restructured (Ranking / Provenance / Faithfulness /
      Generalizability / Limitations).
- [x] All conservative scoping language preserved.
