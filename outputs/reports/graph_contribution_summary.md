# Graph-neighbor contribution beyond vector-only retrieval

Paired per-task comparisons of methods that combine semantic and graph-neighbor scoring against vector-only MatBERT, over the same 32 scored benchmark-v2 tasks. Paired-bootstrap CIs use 10,000 resamples (seed 43).

## Aggregate deltas vs vector-only MatBERT

| Method | metric | delta_mean | 95% CI | tasks (+ / - / =) |
|---|---|---|---|---|
| constrained_hybrid_matbert_lambda_0.9 | nDCG@10 | +0.036 | [-0.023, +0.120] | 3 / 5 / 24 |
| constrained_hybrid_matbert_lambda_0.9 | Hit@10 | +0.031 | [-0.094, +0.156] | 3 / 2 / 27 |
| constrained_hybrid_matbert_lambda_0.9 | Precision@10 | +0.047 | [-0.012, +0.131] | 3 / 3 / 26 |
| hybrid_matbert_lambda_0.9 | nDCG@10 | -0.003 | [-0.007, +0.000] | 0 / 3 / 29 |
| hybrid_matbert_lambda_0.9 | Hit@10 | +0.000 | [+0.000, +0.000] | 0 / 0 / 32 |
| hybrid_matbert_lambda_0.9 | Precision@10 | -0.003 | [-0.009, +0.000] | 0 / 1 / 31 |
| hybrid_matbert_lambda_0.7 | nDCG@10 | -0.006 | [-0.103, +0.095] | 6 / 6 / 20 |
| hybrid_matbert_lambda_0.7 | Hit@10 | +0.031 | [+0.000, +0.094] | 1 / 0 / 31 |
| hybrid_matbert_lambda_0.7 | Precision@10 | +0.019 | [-0.075, +0.122] | 6 / 4 / 22 |

## Per-family delta nDCG@10 (vs vector-only MatBERT)

| Method | Family | n | mean delta nDCG@10 | median | tasks(+) | tasks(-) |
|---|---|---|---|---|---|---|
| constrained_hybrid_matbert_lambda_0.9 | metal_oms | 5 | -0.014 | +0.000 | 0 | 1 |
| constrained_hybrid_matbert_lambda_0.9 | metal_pore | 5 | +0.000 | +0.000 | 0 | 0 |
| constrained_hybrid_matbert_lambda_0.9 | mixed | 9 | +0.178 | +0.000 | 2 | 0 |
| constrained_hybrid_matbert_lambda_0.9 | pore_constrained | 2 | -0.110 | -0.110 | 0 | 1 |
| constrained_hybrid_matbert_lambda_0.9 | pore_oms | 6 | -0.037 | +0.000 | 0 | 1 |
| constrained_hybrid_matbert_lambda_0.9 | surface_void | 5 | +0.012 | +0.000 | 1 | 2 |
| hybrid_matbert_lambda_0.9 | metal_oms | 5 | -0.014 | +0.000 | 0 | 1 |
| hybrid_matbert_lambda_0.9 | metal_pore | 5 | +0.000 | +0.000 | 0 | 0 |
| hybrid_matbert_lambda_0.9 | mixed | 9 | +0.000 | +0.000 | 0 | 0 |
| hybrid_matbert_lambda_0.9 | pore_constrained | 2 | +0.000 | +0.000 | 0 | 0 |
| hybrid_matbert_lambda_0.9 | pore_oms | 6 | +0.000 | +0.000 | 0 | 0 |
| hybrid_matbert_lambda_0.9 | surface_void | 5 | -0.002 | +0.000 | 0 | 2 |
| hybrid_matbert_lambda_0.7 | metal_oms | 5 | -0.187 | +0.000 | 0 | 2 |
| hybrid_matbert_lambda_0.7 | metal_pore | 5 | -0.243 | +0.000 | 0 | 2 |
| hybrid_matbert_lambda_0.7 | mixed | 9 | +0.012 | +0.000 | 1 | 1 |
| hybrid_matbert_lambda_0.7 | pore_constrained | 2 | +0.390 | +0.390 | 1 | 0 |
| hybrid_matbert_lambda_0.7 | pore_oms | 6 | +0.130 | +0.000 | 1 | 0 |
| hybrid_matbert_lambda_0.7 | surface_void | 5 | +0.055 | +0.066 | 3 | 1 |

## Family-level provenance coverage and mean neighbors

| Family | ProvenanceCoverage@10 | MeanNeighbors@10 |
|---|---|---|
| metal_oms | 1.000 | 27.760 |
| metal_pore | 1.000 | 15.620 |
| mixed | 1.000 | 17.478 |
| pore_constrained | 1.000 | 22.100 |
| pore_oms | 1.000 | 21.033 |
| surface_void | 1.000 | 13.220 |
