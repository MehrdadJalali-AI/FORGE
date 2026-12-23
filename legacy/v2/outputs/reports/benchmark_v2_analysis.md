# Benchmark v2 analysis

- Primary method for analysis: `constrained_hybrid_minilm_lambda_0.9`
- Number of benchmark tasks: 34

## Query-family stratified metrics
| family           |   Precision@10 |   nDCG@10 |   Hit@10 |   Latency_s |
|:-----------------|---------------:|----------:|---------:|------------:|
| pore_constrained |       0.5      |  0.5      | 0.5      |     2.20226 |
| metal_oms        |       0.34     |  0.352802 | 0.6      |     2.06742 |
| metal_pore       |       0.34     |  0.323273 | 0.4      |     2.15224 |
| pore_oms         |       0.333333 |  0.30607  | 0.5      |     2.04782 |
| mixed            |       0.288889 |  0.294969 | 0.444444 |     2.12711 |
| surface_void     |       0.2      |  0.20816  | 0.8      |     2.15515 |

## Constraint and descriptor consistency metrics (@10)
| family           |   ConstraintSatisfaction@10 |   ConstraintViolation@10 |   DescriptorConsistency@10 |
|:-----------------|----------------------------:|-------------------------:|---------------------------:|
| metal_oms        |                    0.34     |                 0.66     |                   0.34     |
| metal_pore       |                    0.34     |                 0.66     |                   0.34     |
| mixed            |                    0.455556 |                 0.544444 |                   0.455556 |
| pore_constrained |                    0.5      |                 0.5      |                   0.5      |
| pore_oms         |                    0.333333 |                 0.666667 |                   0.333333 |
| surface_void     |                    0.58     |                 0.42     |                   0.58     |

## Provenance and evidence metrics (@10)
| family           |   ProvenanceCoverage@10 |   MeanNeighbors@10 |   DescriptorConsistentNeighbors@10 |   EvidenceFieldCoverage@10 |
|:-----------------|------------------------:|-------------------:|-----------------------------------:|---------------------------:|
| metal_oms        |                       1 |            27.76   |                           0.336288 |                   0.857143 |
| metal_pore       |                       1 |            15.62   |                           0.311247 |                   0.857143 |
| mixed            |                       1 |            17.4778 |                           0.241179 |                   0.857143 |
| pore_constrained |                       1 |            22.1    |                           0.477273 |                   0.857143 |
| pore_oms         |                       1 |            21.0333 |                           0.316524 |                   0.857143 |
| surface_void     |                       1 |            13.22   |                           0.206348 |                   0.857143 |