# Benchmark-v3 bootstrap summary

- 10000 task-level bootstrap resamples per (method, metric).
- Seeds: mean = 42, paired delta = 43.
- Scored tasks: 135.

## Mean nDCG@10 (95% CI)

- `constrained_hybrid_matbert_lambda_0.9`: 0.235 [0.169, 0.304] (n=135)
- `constrained_hybrid_matbert_seedinC_lambda_0.9`: 0.232 [0.166, 0.301] (n=135)
- `hybrid_matbert_lambda_0.7`: 0.190 [0.129, 0.254] (n=135)
- `lexical_bm25`: 0.186 [0.134, 0.239] (n=135)
- `descriptor_filter_baseline`: 0.180 [0.127, 0.236] (n=135)
- `vector_only_matbert`: 0.178 [0.120, 0.240] (n=135)
- `hybrid_matbert_lambda_0.9`: 0.178 [0.119, 0.240] (n=135)
- `vector_only_minilm`: 0.033 [0.020, 0.047] (n=135)

## Paired-delta nDCG@10 vs reference (95% CI)

- `constrained_hybrid_matbert_lambda_0.9` vs `descriptor_filter_baseline`: Δ=+0.055 [+0.012, +0.102] (n_pairs=135, +25/-18/=92)
- `constrained_hybrid_matbert_lambda_0.9` vs `vector_only_matbert`: Δ=+0.057 [+0.022, +0.097] (n_pairs=135, +18/-7/=110)
- `constrained_hybrid_matbert_lambda_0.9` vs `lexical_bm25`: Δ=+0.050 [+0.006, +0.097] (n_pairs=135, +27/-25/=83)
- `constrained_hybrid_matbert_lambda_0.9` vs `hybrid_matbert_lambda_0.9`: Δ=+0.057 [+0.023, +0.097] (n_pairs=135, +17/-2/=116)
- `constrained_hybrid_matbert_lambda_0.9` vs `constrained_hybrid_matbert_seedinC_lambda_0.9`: Δ=+0.003 [-0.001, +0.011] (n_pairs=135, +2/-2/=131)
- `hybrid_matbert_lambda_0.7` vs `vector_only_matbert`: Δ=+0.011 [-0.012, +0.037] (n_pairs=135, +15/-7/=113)
- `hybrid_matbert_lambda_0.9` vs `vector_only_matbert`: Δ=-0.000 [-0.005, +0.002] (n_pairs=135, +3/-7/=125)
