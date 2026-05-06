# Benchmark Summary

Descriptor-relevance benchmarks were used; these are not experimental adsorption validation tasks.

Top methods by mean nDCG@10:
| method_name                           |   nDCG@10 |   Precision@10 |   Recall@10 |
|:--------------------------------------|----------:|---------------:|------------:|
| constrained_hybrid_minilm_lambda_0.9  |  0.646989 |       0.622222 |  0.0141613  |
| constrained_hybrid_minilm_lambda_0.7  |  0.616211 |       0.6      |  0.0229842  |
| constrained_hybrid_matbert_lambda_0.9 |  0.613912 |       0.622222 |  0.00986452 |
| descriptor_filter_baseline            |  0.597388 |       0.611111 |  0.00809495 |
| hybrid_matbert_lambda_0.7             |  0.530001 |       0.533333 |  0.0106405  |
| hybrid_minilm_lambda_0.9              |  0.450215 |       0.433333 |  0.0103267  |
| vector_only_minilm                    |  0.450215 |       0.433333 |  0.0103267  |
| vector_only_matbert                   |  0.445758 |       0.422222 |  0.00578893 |
| hybrid_matbert_lambda_0.9             |  0.445112 |       0.422222 |  0.00578893 |
| hybrid_minilm_lambda_0.7              |  0.426797 |       0.455556 |  0.0187825  |
| lexical_bm25                          |  0.421775 |       0.411111 |  0.00456517 |
| graph_only_minilm                     |  0.265573 |       0.311111 |  0.00342376 |

external validation not run because no external adsorption dataset was provided.