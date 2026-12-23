# Case-study graph-score audit

## Setup

- Query: `Find copper-based MOFs with large pores and open metal sites suitable for CO2 capture screening`
- Sparse graph: `outputs/graph/matbert/edges_topk_hnsw.csv` (105869 undirected edges across 12020 nodes)
- Top-K semantic seeds (full-corpus, unconstrained), top-5:
  - `VOLPET_clean` (raw semantic = 0.8787; in graph; 58 neighbors)
  - `ATOWOW_clean` (raw semantic = 0.8780; in graph; 154 neighbors)
  - `ZARLIP_clean` (raw semantic = 0.8780; in graph; 61 neighbors)
  - `DUPVER_clean` (raw semantic = 0.8780; in graph; 164 neighbors)
  - `FUVFUZ_clean` (raw semantic = 0.8780; in graph; 155 neighbors)

## Per-candidate diagnostic (top 10 constrained candidates)

| Rank | MOF | In graph | # neighbors | Top neighbor (sim) | Is also a seed? | Seed neighbors (intersection with top-5 seeds) | max w_sv from seed | Recorded graph_score | Semantic score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | AFEKAX | True | 68 | GUJREK01_clean:0.853 | False | - | 0.000 | 0.000 | 0.967 |
| 2 | ONIXOZ | True | 12 | ITIPOS_clean:0.706 | False | - | 0.000 | 0.000 | 0.966 |
| 3 | FASVIH | True | 71 | WURNOO_clean:0.859 | False | - | 0.000 | 0.000 | 0.966 |
| 4 | AFOYIE | True | 20 | QIWCOQ_clean:0.798 | False | - | 0.000 | 0.000 | 0.966 |
| 5 | COTYIV | True | 83 | GERPUP_clean:1.038 | False | - | 0.000 | 0.000 | 0.966 |
| 6 | PETWES | True | 84 | GERPUP_clean:1.039 | False | - | 0.000 | 0.000 | 0.966 |
| 7 | YOLGUB | True | 123 | XANZAQ06_clean:1.051 | False | - | 0.000 | 0.000 | 0.965 |
| 8 | CETHEQ | True | 127 | XANZAQ06_clean:1.051 | False | - | 0.000 | 0.000 | 0.965 |
| 9 | EMUBOF | True | 21 | QIWCOQ_clean:0.799 | False | - | 0.000 | 0.000 | 0.965 |
| 10 | ASIQEA | True | 11 | HOZTOG_clean:0.698 | False | - | 0.000 | 0.000 | 0.965 |

## Summary

- All top-10 candidates exist as graph nodes: **True**
- All top-10 candidates have at least one HNSW neighbor: **True**
- At least one of the 5 semantic seeds is a direct HNSW neighbor of any top-10 candidate: **False**
- All recorded `graph_score` values for the top-10 candidates are zero: **True**

## Verdict

**Expected, not a bug.** The propagation score $s_{\mathrm{graph}}(v,\mathcal{S}_q)=\max_{s\in \mathcal{S}_q} w_{sv}$ is zero for the top-10 constrained candidates because none of the top-5 semantic seeds (selected over the full corpus) appears as a direct HNSW neighbor of any top-10 candidate. The candidates themselves are present in the sparse graph and each has a populated HNSW neighborhood (between 11 and 127 direct neighbors at $k{=}10$); this neighborhood remains available as provenance context (column `top_graph_neighbors` in the case-study CSV).

Mechanistically, the top-5 semantic seeds (VOLPET, ATOWOW, ZARLIP, DUPVER, FUVFUZ) are MOFs whose embeddings are closest to the raw query text *over the full corpus*, and they are themselves descriptor-inconsistent with respect to the parsed Cu/large-pore/OMS constraints. These seeds are therefore excluded from the applicability domain $\mathcal{C}(q)$ by the hard filter. Their HNSW neighborhoods, built from global embedding similarity, do not intersect the constrained top-10 subset either. The hard descriptor filter therefore leaves no room for max-neighbor seed propagation to alter the top-$k$ order in this tightly constrained case study, consistent with the family-conditioned bootstrap result reported in Sec.~3.8.

No code fix is required. The behavior is a direct consequence of (i) the FORGE scoring rule (max-neighbor propagation from semantic seeds, with $w_{sv}{=}0$ for non-edges), (ii) the hard descriptor filter applied to the corpus before ranking, and (iii) the geometry of the embedding space for narrow chemistry constraints. Manuscript Table~\ref{tab:case_compact} is updated to rename the column ``Graph'' to ``Graph propagation'' and to expose local-graph-context neighbor counts so that provenance availability is visible alongside the zero propagation score.

## Audited checks (item-by-item)

1. **Identifier consistency.** Semantic seeds, node IDs in the graph, and
   candidate rows share the `filename` field (e.g. `AFEKAX_clean`). The same
   key is used to (i) index the embedding matrix `outputs/embeddings/matbert/mof_embeddings.npy`
   via `outputs/embeddings/matbert/mof_embeddings_index.csv`, (ii) index edges
   in `outputs/graph/matbert/edges_topk_hnsw.csv` (`source`,`target` columns),
   and (iii) join descriptors from `outputs/data/mof_nodes.csv`. No identifier
   mismatch was found.

2. **Graph-score definition.** In `src/forge/retrieval/retrieval_methods.py`,
   `_graph_seed_scores` implements
   $\mathrm{scores}[v] = \max_{s\in\mathcal{S}_q}\, w_{sv}$ over the union of
   neighbor edges of each seed, with $w_{sv}=0$ if $(s,v)$ is not an edge in
   the sparse graph. Self-seed contribution arises only if a seed is itself a
   neighbor of another seed; seed nodes do not self-score. Hard descriptor
   filtering happens in `constrained_hybrid_graphrag` *after* semantic and
   graph scores are computed on the full corpus, by masking the output rows
   with `constraint_mask`. This ordering is correct: it preserves the full
   semantic top-K used to seed graph propagation, then restricts ranking to
   the applicability domain $\mathcal{C}(q)$.

3. **Edge availability.** All ten top candidates are present as nodes in the
   sparse HNSW graph, with non-empty neighborhoods (see the per-candidate
   diagnostic table above). The graph itself contains $\approx 1.06\times10^5$
   undirected edges across $12{,}020$ nodes.

4. **Score normalization.** Graph scores are min--max normalized in
   `_graph_seed_scores` output via `_normalize` (line 177 of
   `retrieval_methods.py`) on the same scale as the normalized semantic
   similarities. Zero values are not artificially thresholded or clipped: a
   zero arises only when no seed--candidate edge exists. We verified that
   `graph_score` is not overwritten downstream in the constrained pipeline.

## Why the seeds do not propagate in this query

The top-5 semantic seeds for the natural-language query
*"Find copper-based MOFs with large pores and open metal sites suitable for
CO\textsubscript{2} capture screening"* are MOFs whose MatBERT embeddings are
closest to the raw query text over the full corpus. They are
`VOLPET`, `ATOWOW`, `ZARLIP`, `DUPVER` and `FUVFUZ`. None of these is a
Cu/large-pore/OMS-positive MOF in the curated CoRE export, so the hard
descriptor filter $\mathcal{C}(q)$ removes them from the candidate set
*before* the top-10 are determined. The remaining Cu/large-pore/OMS-positive
candidates are not direct HNSW neighbors of any of the five seeds, so
$\max_{s\in\mathcal{S}_q} w_{sv}=0$ for every top-10 candidate. This is a
property of the embedding geometry under a narrow chemistry constraint, not
a defect of the implementation.

## Manuscript actions taken

- Renamed the column ``Graph'' to ``Graph propagation'' in
  `manuscript/tables/table_case_study_candidates_compact.tex`.
- Added a ``Local graph context'' column with the audited neighbor count
  $|\mathcal{N}_G(v)|$ for each candidate (range 11--127, median $\sim$70).
- Wrapped the table in `\resizebox{\linewidth}{!}{...}` to remove a 136pt
  overfull-hbox warning.
- Added an explanatory footnote below the table clarifying that a zero
  propagation score does not indicate the absence of graph neighbors.
- Updated the Table 9 caption to the form requested in the audit prompt.
- Rewrote Section 3.9 ``Case study: constrained Cu/large-pore/OMS retrieval''
  with the non-defensive framing requested in the audit prompt and added a
  forward pointer to Section 3.8 (graph-neighbor contribution beyond
  vector-only retrieval).
- Updated the Figure 6 caption so that panel **b** (ranking scores, including
  graph-propagation column) and panel **c** (local graph-neighbor provenance)
  are clearly distinguished.
- Updated the Discussion ``Provenance contribution'' paragraph to use the
  ``graph-propagation score'' wording and to point at Table 9 for the
  retained local provenance.

## Files modified

- `manuscript/main.tex` (Section 3.9, Table 9 caption, Figure 6 caption,
  Discussion provenance paragraph).
- `manuscript/tables/table_case_study_candidates_compact.tex` (new column,
  footnote, resize).
- `scripts/audit_case_study_graph_scores.py` (new diagnostic script).
- `outputs/reports/case_study_graph_score_audit.md` (this report).
- `outputs/reports/case_study_graph_score_audit.csv` (per-candidate audit).

## Scripts rerun

- `scripts/audit_case_study_graph_scores.py` (offline audit; reads existing
  case-study CSV, edges file, and embedding artifacts; no recomputation of
  embeddings or graph required).
- `latexmk -pdf manuscript/main.tex` (clean rebuild).

## Compile status

- `manuscript/main.pdf` compiles to 38 pages with no errors, no undefined
  references, and no undefined citations.
- All remaining `Overfull \hbox` warnings are $\le 48$pt and are unchanged
  from before the audit (long file paths and URLs handled by `\path`).
- Table 9 in the compiled PDF renders the new columns and footnote correctly
  on page 25 (verified by `pdfplumber` text extraction).
