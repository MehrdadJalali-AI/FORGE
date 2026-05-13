# FORGE manuscript: high-rank-journal revision audit

This audit documents the changes made during the comprehensive
Nature-family-style revision of the FORGE manuscript and its
Supplementary Information.

## -1. Latest revision (specialized-journal narrative pass)

This pass focused on the Abstract, Introduction, contributions list, and
the Figure 1 / Figure 6 captions, on top of the cleanup pass recorded in
Section 0 below.

### Abstract (`manuscript/main.tex`)

- Rewritten end-to-end (now exactly $250$ words, down from $\sim\!300$).
- Opens with the retrieval-and-prioritization-bottleneck hook.
- Explains why MOF queries are difficult (semantic intent $+$ hard
  descriptor constraints: metal, pore class, OMS, porosity).
- Names three innovations explicitly:
  (i) applicability domain $\mathcal{C}(q)$ imposed \emph{before}
  ranking;
  (ii) per-candidate evidence bundles $\mathcal{B}(q,v)$ with
  graph-neighbor provenance $\mathcal{N}_G(v)$;
  (iii) deterministic evidence-checking operator $\chi$ for unsupported
  adsorption, synthesis, DFT, GCMC, and superlative claims.
- States the primary benchmark as benchmark-v3 ($148$ task definitions,
  $135$ scored) and the main result conservatively
  (\emph{small but statistically detectable} nDCG@10 gains over four
  baselines, paired-bootstrap CIs excluding zero).
- States the graph contribution honestly (family-dependent ranking,
  uniform provenance).
- Closes by positioning FORGE as decision support rather than automated
  materials validation, with external validation as prospective work.

### Introduction (`manuscript/main.tex`)

- Restructured from eight long paragraphs into five focused paragraphs
  matching the requested narrative arc:
  P1 retrieval/prioritization bottleneck;
  P2 MOFs as descriptor-constrained testbed;
  P3 why existing approaches are incomplete (descriptor filters,
  property models, vector retrieval, graph traversal, RAG);
  P4 related work (MOFSocialNet / MOFGalaxyNet / Black Hole Strategy,
  LLM-ELN, chemistry agents, Marwitz et al.\ contrasted as
  literature-scale ideation vs FORGE's structured database triage);
  P5 the missing capability and how FORGE addresses it, plus an
  explicit honest scope statement (no external adsorption / synthesis
  / DFT / GCMC validation; described as prospective work).
- Removed two long parallel related-work paragraphs and folded them
  into a single tighter paragraph.

### Contributions list (`manuscript/main.tex`)

Rewritten to the sharper five-item structure with bold lead-ins:

1. \textbf{Constrained scientific GraphRAG.}
2. \textbf{Frugal sparse-graph construction with exact audit.}
3. \textbf{Per-candidate evidence bundles.}
4. \textbf{Evidence-checking operator.}
5. \textbf{Benchmark-v3 evaluation with statistical control.}

The benchmark-v3 contribution explicitly separates the family-dependent
ranking contribution of graph propagation from the uniform contribution
of graph-neighbor provenance.

### Figure 1 caption (`manuscript/main.tex`)

Rewritten for the restored PNG (`images/FORGE_Conceptual_Fig1.png`) to
emphasize:
applicability domain $\mathcal{C}(q)$;
descriptor-constrained retrieval;
controlled node text $\rightarrow$ MatBERT embedding;
sparse HNSW graph;
evidence bundles $\mathcal{B}(q,v)$;
evidence checking $\chi$;
descriptor-consistent vs descriptor-inconsistent candidates.

### Figure 6 caption (`manuscript/main.tex`)

Rewritten for the restored PNG (`figures/FORGE_CaseStudy.png`) to
emphasize:
parsed Cu/large-pore/OMS query;
the three explicit hard descriptor filters (with field names);
top descriptor-consistent candidates (AFEKAX, ONIXOZ, FASVIH, AFOYIE,
COTYIV);
why $s_{\mathrm{graph}}=0.000$ in this tightly constrained query;
local HNSW graph-neighbor provenance remaining available
($|\mathcal{N}_G|{=}68$ for AFEKAX);
evidence checker $\chi$ blocking unsupported CO$_2$ adsorption,
synthesis, DFT, and GCMC claims.

### Minor typesetting fix

One $63.7$\,pt `Overfull \hbox` in the alternative-graph-variant
paragraph (caused by long math intervals such as $0.235\,[0.169,
0.304]$) was wrapped in `{\sloppy ... \par}`; all remaining `Overfull
\hbox` warnings are under $10$\,pt and cosmetic.

### Compilation status

- `manuscript/main.pdf`: $39$ pages. No undefined references or
  citations. No LaTeX errors.
- `manuscript/supplementary/Supplementary_Information.pdf`: $12$ pages.
  No undefined references or citations. No LaTeX errors.

### Items still requiring manual author decision

- Whether to commission and append an external human-query /
  expert-evaluation log using the SI template
  (`Sec.~S_external` in Supplementary Information).
- Whether to add an external property-validation experiment
  (adsorption / DFT / GCMC) before submission, which would unlock a
  Nature-family submission as discussed.

---

## 0. Latest revision (specialized-journal cleanup pass)

This section records the additional changes made in the most recent
specialized-journal-readiness pass on top of the high-rank-journal
revision documented below.

- **Figure 1 replaced with `figures/FORGE_Conceptual_clean.pdf`**
  (matplotlib-generated, vector-quality, three panels: applicability
  domain, FORGE workflow, navigation). Generator:
  `scripts/generate_clean_figures.py`. Caption rewritten to be concise,
  grammatically clean, and consistent with the panels.
- **Figure 6 replaced with `figures/FORGE_CaseStudy_clean.pdf`**
  (matplotlib-generated, 2x2 panels: parsed query, top candidates with
  semantic/graph/combined scores, AFEKAX HNSW neighborhood, evidence-
  checked reporting). Caption rewritten to explain the zero graph-
  propagation score and the available HNSW neighborhood for provenance.
- **Results restructured.** Benchmark-v3 is now the primary benchmark
  in the main text (Section ``Primary benchmark: descriptor-relevance
  retrieval on benchmark-v3'', containing both v3 main and paired-delta
  tables). Benchmark-v2 is now a brief ``Earlier diagnostic
  benchmark-v2'' subsection; the full per-method v2 bootstrap CI and
  paired-delta tables that previously appeared in the main text were
  removed from the main text and remain in Supplementary Tables S2-S3.
- **Parser-generality wording softened** in
  Methods/``Hard descriptor filtering'': the operator $\phi(q)$ is
  presented as defined over the full curated descriptor schema, while
  the *present implementation* of the deterministic parser is
  described as deliberately conservative
  (Cu/Zn, large-pore, OMS) with broader descriptor families exercised
  through the programmatic benchmark relevance rules and listed as
  natural parser extensions.
- **Graph contribution reframed** as ``family-dependent ranking and
  uniform provenance''. The Abstract, Results, Discussion and
  Conclusion now consistently state that graph-neighbor propagation
  yields ranking benefits in specific broader query families, that
  global graph-related ranking gains are modest and family-dependent,
  and that the most robust contribution is uniform provenance and
  neighborhood inspection (which is decoupled from whether the
  propagation score moves the top-$k$ order).
- **Alternative graph-propagation variant** (seed restriction to
  $\mathcal{C}(q)$) is now reported inside the
  ``Graph-neighbor contribution'' subsection rather than as a separate
  subsection, with the negative-result framing retained.
- **External validation handling.** No external adsorption / synthesis
  / DFT / GCMC data are added. The SI external-validation section now
  also includes a short ``Prospective human-query / expert-evaluation
  template'' note with a recorded schema for future expert-in-the-loop
  studies, clearly marked as prospective work.
- **SI typo fixed.** ``HNSW $k{=}\,$top edges per node'' changed to
  ``HNSW with $k{=}10$ top edges per node''. The SI ``Benchmark task
  lists'' section now describes both v2 (diagnostic) and v3 (primary,
  148 task definitions / 135 scored) explicitly with their query
  families.
- **Language and consistency.**
  - American spelling unified: every ``neighbour''/``Neighbour''
    instance in `main.tex` and
    `supplementary/Supplementary_Information.tex` was replaced with
    ``neighbor''/``Neighbor'' (`grep -c neighbour` is now 0 in both;
    `neighbor` count = 31 in main, 9 in SI).
  - No occurrences of ``best-performing'', ``state-of-the-art'',
    ``optimal MOF'', or ``validated MOF'' remain in the manuscript;
    every use of ``discover''/``discovery'' is in a neutral or
    contrasting sense (``automated discovery engine'' is explicitly
    negated by ``rather than''; the bottleneck-for-discovery framing
    refers to materials databases in general, not FORGE outputs).
  - Hyphenation unified for ``graph-neighbor'',
    ``descriptor-consistent'', ``evidence-checked'',
    ``retrieval-augmented''.

**Compilation status (post-cleanup pass).** The main manuscript
compiles cleanly to 39 pages; the Supplementary Information compiles
cleanly to 12 pages. No undefined references or undefined citations
remain in either log. Remaining `Overfull \hbox` warnings are minor
typesetting micro-overflows from long math, code paths, or single-word
lines and do not affect rendering of figures, tables, or text. No
LaTeX errors.

**Files modified in this pass.**

- `manuscript/main.tex` (Abstract; Methods/Hard descriptor filtering;
  Results restructured; Discussion ``Ranking contribution'';
  graph-contribution subsection; Figure 1 and Figure 6 blocks).
- `manuscript/supplementary/Supplementary_Information.tex`
  (Benchmark task lists section expanded; HNSW typo; prospective
  human-query/expert-evaluation template; spelling pass).
- `scripts/generate_clean_figures.py` (new, generates the new
  Figure 1 and Figure 6 PDFs/PNGs).
- `manuscript/figures/FORGE_Conceptual_clean.{pdf,png}` (new).
- `manuscript/figures/FORGE_CaseStudy_clean.{pdf,png}` (new).

**Remaining items that need manual author input.**

- External property validation (adsorption / synthesis / DFT / GCMC):
  not added in this pass; clearly framed as prospective work in main
  text and SI. A real expert-in-the-loop or simulated-property
  evaluation, when available, can be appended using the SI template.
- Final journal selection. The cleaned manuscript reads as
  specialized-journal-ready (Patterns, Digital Discovery, npj
  Computational Materials, or a strong materials-informatics venue).
  Submission to Nature Machine Intelligence or Nature Communications
  would still require external validation and an expert-in-the-loop
  human evaluation, as the manuscript itself states.

---


## 1. Files changed

### Main manuscript and supplementary
- `manuscript/main.tex`
  - Rewrote the Abstract in conceptual, high-impact-journal style (problem
    → method → main qualitative evidence → honest scope; no quantitative
    detail; named the four formal objects $\mathcal{C}(q)$,
    $\mathcal{B}(q,v)$, $\mathcal{N}_G(v)$, $\chi$).
  - Sharpened the Discussion opening with two structural design choices
    (descriptor consistency as a structural prerequisite of ranking;
    LM downstream of an evidence-bundle layer with a deterministic check)
    and removed defensive wording.
  - Rewrote the Limitations paragraph as five numbered scope statements,
    keeping the central honest limitation (no adsorption/synthesis/DFT/GCMC
    validation) and clearly framing prospective work.
  - Rewrote the Conclusion to enumerate three concrete contributions and
    state the v3 corroboration.
  - Added Section 3.9 ``Extended benchmark-v3: 4$\times$-larger sample size
    and an alternative graph variant'' with two new tables (Tables~9 and
    10) and an explicit negative result for the seed-in-$\mathcal{C}(q)$
    variant.
  - Added Table~14 ``Claims supported vs.\ not supported by FORGE evidence
    bundles''.
  - Updated the Discussion ``Ranking contribution'' paragraph to integrate
    the v3 paired-delta CIs that exclude zero.
  - Updated the Provenance paragraph to use ``graph-propagation score''
    consistently and cross-reference the case-study audit report.
  - Fixed Supplementary cross-reference from S6 to S8 (external-validation
    section in the expanded SI).
- `manuscript/supplementary/Supplementary_Information.tex`
  - Expanded the SI from 4 to 11 pages.
  - Added sections S2--S10 covering: benchmark-v2 task list,
    descriptor-relevance rules, descriptor-parser rules, controlled
    node-text template, faithfulness stress-test prompts and claim
    categories, failure cases and negative results, external-validation
    template and prospective evaluation plan, example Neo4j provenance
    queries, and reproducibility manifest summary.
  - Fixed the numbering inconsistency: the SI now correctly references
    main Table~12 (compact Q\&A summary), main Table~11
    (Cu/large-pore/OMS case-study compact), main Sec.~3.10 (case study)
    and Sec.~3.9 / Tables~9--10 (extended benchmark-v3) rather than the
    obsolete numbering.
  - Added method abbreviations (cH / H / V) and an explicit bootstrap-CI
    footnote to Tables~S2--S3.

### New tables
- `manuscript/tables/table_main_benchmark_v3.tex`
- `manuscript/tables/table_main_v3_paired_deltas.tex`
- `manuscript/tables/table_main_claims_supported.tex`

### Modified tables
- `manuscript/tables/table_case_study_candidates_compact.tex`
  (renamed Graph $\to$ Graph propagation; added Local graph context column
  with audited neighbour counts; explanatory footnote;
  `\resizebox` to fit width).

### New scripts
- `scripts/audit_case_study_graph_scores.py`
- `scripts/build_query_benchmark_v3.py`
- `scripts/run_benchmark_v3.py`
- `scripts/run_bootstrap_v3.py`

### New outputs
- `outputs/benchmarks/forge_query_benchmark_v3.json` (148 task definitions)
- `outputs/benchmarks/forge_query_benchmark_v3.yaml`
- `outputs/benchmarks/v3/all_rankings.csv`
- `outputs/benchmarks/v3/metrics_by_task.csv`
- `outputs/benchmarks/v3/metrics_summary.csv`
- `outputs/reports/bootstrap_ci_benchmark_v3.csv`
- `outputs/reports/bootstrap_delta_ci_benchmark_v3.csv`
- `outputs/reports/bootstrap_v3_summary.md`
- `outputs/reports/case_study_graph_score_audit.md`
- `outputs/reports/case_study_graph_score_audit.csv`

## 2. Experiments rerun

| # | Experiment | Status |
|---|---|---|
| 1 | Case-study graph-score audit (offline) | rerun |
| 2 | Benchmark-v3 (148 tasks, 8 methods including a new seed-in-$\mathcal{C}(q)$ variant) | new, 47.6 s wall-clock, 135 scored tasks |
| 3 | Bootstrap CIs and paired deltas on benchmark-v3 (10{,}000 resamples) | new |
| 4 | Main manuscript and SI compile | rebuilt |

Benchmark-v2, the v2 bootstrap CIs, the v2 graph-contribution analysis,
the v2 faithfulness stress test, the v2 provenance/family-stratified
tables, and all v2-derived figures were **not** rerun and **no v2 numbers
were edited manually**; their reported values are unchanged.

## 3. New results produced

### Benchmark-v3 main numbers (135 scored tasks)

| Method | nDCG@10 [95\% CI] |
|---|---|
| cH MatBERT $\lambda{=}0.9$ | 0.235 [0.169, 0.304] |
| cH MatBERT, seed in $\mathcal{C}(q)$, $\lambda{=}0.9$ | 0.232 [0.166, 0.301] |
| H MatBERT $\lambda{=}0.7$ | 0.190 [0.129, 0.254] |
| Lexical BM25 | 0.186 [0.134, 0.239] |
| Descriptor filter | 0.180 [0.127, 0.236] |
| V MatBERT | 0.178 [0.120, 0.240] |
| H MatBERT $\lambda{=}0.9$ | 0.178 [0.119, 0.240] |
| V MiniLM | 0.033 [0.020, 0.047] |

### Paired-delta CIs for cH MatBERT $\lambda{=}0.9$

| Reference | $\Delta$nDCG@10 [95\% CI] | CI excludes zero? |
|---|---|---|
| Descriptor filter | $+0.055\,[+0.012,+0.102]$ | yes |
| V MatBERT | $+0.057\,[+0.022,+0.097]$ | yes |
| Lexical BM25 | $+0.050\,[+0.006,+0.097]$ | yes |
| H MatBERT $\lambda{=}0.9$ | $+0.057\,[+0.023,+0.097]$ | yes |
| cH, seed in $\mathcal{C}(q)$ | $+0.003\,[-0.001,+0.011]$ | no |

The benchmark-v2 finding (point estimate $\Delta=+0.036$, CI
$[-0.023,+0.120]$) is therefore corroborated and tightened at $4\times$
the sample size; the alternative seed-in-$\mathcal{C}(q)$ graph variant
does not improve over the standard rule (honest negative result).

### Case-study graph-score audit

- All ten top candidates in the Cu/large-pore/OMS case study exist as
  nodes in the sparse graph and have between $11$ and $127$ HNSW
  neighbours.
- The top-5 semantic seeds (VOLPET, ATOWOW, ZARLIP, DUPVER, FUVFUZ) are
  themselves descriptor-inconsistent (not Cu/large-pore/OMS) and are
  excluded by the hard filter; none is a direct HNSW neighbour of any
  top-10 candidate, so the max-neighbour propagation score is correctly
  zero. **No code fix required.** Manuscript table and text updated to
  reflect this transparently.

## 4. Benchmark-v3 status

Benchmark-v3 was created and run end-to-end:
- $148$ programmatically generated task definitions across
  8 query families (`metal_pore` 32, `metal_oms` 16, `pore_oms` 8,
  `surface_void` 36, `mixed` 45, `pore_constrained` 4, `broad_semantic` 4,
  `adversarial` 3).
- $135$ scored tasks; $13$ zero-relevance task definitions are kept in
  the task list and reported as such (mostly `nonporous`-class
  combinations and the three adversarial probes).
- $8$ retrieval methods evaluated per task, including a new
  ``constrained hybrid, seed within $\mathcal{C}(q)$'' variant.
- Bootstrap CIs and paired deltas computed with $10{,}000$ resamples,
  matching the v2 protocol.

## 5. External validation status

No real external validation data are present in the repository.
The file `data/external/external_validation_template.csv` contains only
the column header (`filename, MOF_name, CO2_uptake, Henry_CO2,
selectivity_CO2_N2`). The manuscript was **not** modified to claim any
adsorption, synthesis, DFT, or GCMC validation. The
external-validation template and a prospective evaluation plan are
documented in Supplementary Section~S8 and cross-referenced from the
Limitations paragraph and from the new ``Claims supported vs.\ not
supported'' main table (Table~14).

## 6. Graph zero-score behaviour: verified

Verified by `scripts/audit_case_study_graph_scores.py`; full diagnostic
in `outputs/reports/case_study_graph_score_audit.md`. The all-zero
graph-propagation scores in main Table~11 are correctly produced by the
implementation under the rule
$s_{\mathrm{graph}}(v,\mathcal{S}_q)=\max_{s\in\mathcal{S}_q} w_{sv}$
and are a direct consequence of the geometry of the embedding space
under tight descriptor constraints. They are not a bug.

## 7. Remaining blockers for a top-rank Nature-family submission

The following items remain open and would meaningfully strengthen a
top-tier submission. None of them was fabricated in the present
revision.

1. **External property validation.** Real CO\textsubscript{2}-uptake,
   GCMC, or synthesis data linking FORGE-prioritized candidates to
   downstream performance are still absent. A prospective evaluation
   joining the v2/v3 top-$k$ outputs with a published or in-house
   adsorption dataset (e.g.\ a CoRE-MOF-linked GCMC table) would convert
   the framework from descriptor-grounded triage to a property-validated
   ranker. The schema is already provided
   (`data/external/external_validation_template.csv`).
2. **Cross-encoder reranker baseline.** A reranker fine-tuned on
   descriptor labels (or a learned-to-rank model over the same evidence
   bundles) is the natural next baseline. It is not implemented in the
   current release; this is now explicitly stated as future work in the
   Limitations paragraph.
3. **Human-curated query set.** Benchmark-v2 and v3 are programmatic.
   An expert-curated query set with target candidates (e.g.\ from
   published MOF screening campaigns) would test the descriptor parser
   and applicability domain on realistic phrasings.
4. **Figures.** The two key conceptual figures (Fig.~1, Fig.~6) and the
   benchmark figures (Figs.~4--5, 7) are functional and informative but
   were not regenerated as vector-quality multi-panel layouts in this
   revision; their captions were polished and the panel-level
   interpretation was sharpened, but a dedicated figure pass with
   identical typography across all panels would further raise visual
   quality.
5. **Stronger formal LM safety claim.** The faithfulness contribution is
   restricted to the five claim categories of Sec.~S6; broader hallucination
   detection beyond the descriptor schema is out of scope.

## 8. Recommended target journal after revision

With the v3 corroboration, the new alternative-variant negative result,
the expanded SI, the clarified case-study audit, and the polished
Discussion and Conclusion, the manuscript is in a state appropriate for:

- **First choice (after item 1 above is addressed):** Nature Machine
  Intelligence, *npj Computational Materials*, or *Nature Communications*.
  The descriptor-grounded retrieval-quality result with bootstrap-CI
  statistical control is competitive, but a top-tier acceptance is more
  likely after a prospective external-validation analysis is added.
- **Current state (without external validation):** *npj Computational
  Materials*, *Digital Discovery* (Royal Society of Chemistry),
  *Journal of Chemical Information and Modelling*, or *Patterns* (Cell
  Press). These venues evaluate methodological GraphRAG and
  retrieval-system contributions on their own terms and accept the
  ``hypothesis prioritization for follow-up screening'' framing
  directly.

The manuscript is **preprint-ready and specialist-journal-ready** at
its current state. Promotion to a high-rank Nature-family submission
is contingent primarily on item 1 (real external validation data) and,
to a lesser extent, on items 2 and 4 (cross-encoder reranker baseline
and a dedicated figure pass).

## 9. Final compile status

- `manuscript/main.pdf`: **42 pages**, no errors, no undefined
  references, no missing citations. All remaining `Overfull \hbox`
  warnings are $\le 48$\,pt and predate this revision (long file paths
  and URLs handled by `\path`).
- `manuscript/supplementary/Supplementary_Information.pdf`: **11 pages**,
  no errors, no undefined references.

All numerical values quoted in the new sections are read from
config-controlled, persisted artifacts and are not edited manually.
