# Benchmark Summary

Descriptor-relevance benchmarks were used; these are not experimental adsorption validation tasks.

Top methods by mean nDCG@10:
| method_name                           |   nDCG@10 |   Precision@10 |   Recall@10 |
|:--------------------------------------|----------:|---------------:|------------:|
| constrained_hybrid_matbert_lambda_0.9 | 0.631746  |       0.63125  | 0.018505    |
| vector_only_matbert                   | 0.595645  |       0.584375 | 0.0176462   |
| hybrid_matbert_lambda_0.9             | 0.593137  |       0.58125  | 0.0174392   |
| lexical_bm25                          | 0.591058  |       0.575    | 0.0162613   |
| hybrid_matbert_lambda_0.7             | 0.589384  |       0.603125 | 0.0158874   |
| descriptor_filter_baseline            | 0.381215  |       0.38125  | 0.00483175  |
| constrained_hybrid_minilm_lambda_0.7  | 0.317385  |       0.315625 | 0.00363902  |
| constrained_hybrid_minilm_lambda_0.9  | 0.30976   |       0.3125   | 0.00375835  |
| hybrid_minilm_lambda_0.5              | 0.0664219 |       0.065625 | 0.000274933 |
| hybrid_minilm_lambda_0.3              | 0.0575759 |       0.059375 | 0.000299363 |
| graph_only_minilm                     | 0.0563647 |       0.065625 | 0.000350611 |
| hybrid_minilm_lambda_0.7              | 0.04781   |       0.04375  | 0.000146259 |

external validation not run because no external adsorption dataset was provided.