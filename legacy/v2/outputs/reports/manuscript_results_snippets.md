# Manuscript Results Snippets

## A. Dataset curation
Total rows: 12020
Row loss: 0

## B. Sparse graph construction
Backend: hnsw (approximate kNN)
Density: 0.001450
Mean degree: 17.429
Connected components: 6

## C. Retrieval benchmark
Descriptor-relevance benchmarks (programmatic) were used.
Best method by nDCG@10: descriptor_filter_baseline (0.611).

## D. Lambda ablation
Best lambda setting: hybrid_minilm_lambda_0.9 (nDCG@10=0.450).

## E. Embedding comparison
| method_name              |   nDCG@10 |
|:-------------------------|----------:|
| hybrid_minilm_lambda_0.9 |  0.450215 |
| vector_only_minilm       |  0.450215 |
| hybrid_minilm_lambda_0.7 |  0.426797 |
| graph_only_minilm        |  0.265573 |
| hybrid_minilm_lambda_0.3 |  0.238564 |
| hybrid_minilm_lambda_0.5 |  0.211286 |

## F. LLM faithfulness
# LLM Faithfulness Summary

- Candidate existence rate: 1.000
- Unsupported claim rate: 1.000
- Evidence coverage (>=3 fields): 1.000


## G. External validation
No external adsorption/synthesis validation dataset was provided; therefore, the present results should be interpreted as retrieval and descriptor-relevance validation rather than experimental materials validation.