# Bootstrap confidence intervals (benchmark-v2)

Task-level bootstrap with 10,000 resamples, seed 42, 95% percentile intervals. Bootstrap is performed over the 32 scored benchmark-v2 tasks (the 34 task definitions include 2 nonporous-OMS tasks with no relevant items, which contribute zero metric mass to all methods).

## Main methods

| Method | P@10 [95% CI] | nDCG@10 [95% CI] | Hit@10 [95% CI] | Latency (s) [95% CI] |
|---|---|---|---|---|
| constrained_hybrid_matbert_lambda_0.9 | 0.631 [0.472, 0.784] | 0.632 [0.471, 0.783] | 0.719 [0.562, 0.875] | 2.115 [2.082, 2.152] |
| vector_only_matbert | 0.584 [0.416, 0.741] | 0.596 [0.433, 0.756] | 0.688 [0.531, 0.844] | 0.101 [0.097, 0.105] |
| hybrid_matbert_lambda_0.9 | 0.581 [0.416, 0.738] | 0.593 [0.431, 0.747] | 0.688 [0.531, 0.844] | 2.263 [2.224, 2.301] |
| lexical_bm25 | 0.575 [0.438, 0.709] | 0.591 [0.454, 0.722] | 0.812 [0.656, 0.938] | 0.163 [0.161, 0.165] |
| descriptor_filter_baseline | 0.381 [0.244, 0.528] | 0.381 [0.244, 0.528] | 0.594 [0.438, 0.750] | 0.007 [0.006, 0.007] |
| constrained_hybrid_minilm_lambda_0.7 | 0.316 [0.181, 0.453] | 0.317 [0.183, 0.461] | 0.500 [0.344, 0.656] | 2.126 [2.090, 2.162] |

## Paired bootstrap deltas (a - b)

| A vs B | metric | delta [95% CI] |
|---|---|---|
| constrained_hybrid_matbert_lambda_0.9 vs vector_only_matbert | Precision@10 | 0.047 [-0.013, 0.131] |
| constrained_hybrid_matbert_lambda_0.9 vs descriptor_filter_baseline | Precision@10 | 0.250 [0.097, 0.409] |
| constrained_hybrid_matbert_lambda_0.9 vs lexical_bm25 | Precision@10 | 0.056 [-0.041, 0.163] |
| hybrid_matbert_lambda_0.9 vs vector_only_matbert | Precision@10 | -0.003 [-0.009, 0.000] |
| constrained_hybrid_matbert_lambda_0.9 vs hybrid_matbert_lambda_0.9 | Precision@10 | 0.050 [-0.009, 0.134] |
| constrained_hybrid_matbert_lambda_0.9 vs vector_only_matbert | nDCG@10 | 0.036 [-0.023, 0.119] |
| constrained_hybrid_matbert_lambda_0.9 vs descriptor_filter_baseline | nDCG@10 | 0.251 [0.101, 0.404] |
| constrained_hybrid_matbert_lambda_0.9 vs lexical_bm25 | nDCG@10 | 0.041 [-0.060, 0.150] |
| hybrid_matbert_lambda_0.9 vs vector_only_matbert | nDCG@10 | -0.003 [-0.007, 0.000] |
| constrained_hybrid_matbert_lambda_0.9 vs hybrid_matbert_lambda_0.9 | nDCG@10 | 0.039 [-0.021, 0.123] |
| constrained_hybrid_matbert_lambda_0.9 vs vector_only_matbert | Hit@10 | 0.031 [-0.094, 0.156] |
| constrained_hybrid_matbert_lambda_0.9 vs descriptor_filter_baseline | Hit@10 | 0.125 [0.031, 0.250] |
| constrained_hybrid_matbert_lambda_0.9 vs lexical_bm25 | Hit@10 | -0.094 [-0.250, 0.062] |
| hybrid_matbert_lambda_0.9 vs vector_only_matbert | Hit@10 | 0.000 [0.000, 0.000] |
| constrained_hybrid_matbert_lambda_0.9 vs hybrid_matbert_lambda_0.9 | Hit@10 | 0.031 [-0.094, 0.156] |
| constrained_hybrid_matbert_lambda_0.9 vs vector_only_matbert | latency_seconds | 2.014 [1.980, 2.049] |
| constrained_hybrid_matbert_lambda_0.9 vs descriptor_filter_baseline | latency_seconds | 2.109 [2.074, 2.143] |
| constrained_hybrid_matbert_lambda_0.9 vs lexical_bm25 | latency_seconds | 1.952 [1.919, 1.986] |
| hybrid_matbert_lambda_0.9 vs vector_only_matbert | latency_seconds | 2.162 [2.124, 2.200] |
| constrained_hybrid_matbert_lambda_0.9 vs hybrid_matbert_lambda_0.9 | latency_seconds | -0.148 [-0.171, -0.123] |
