# Confirmation run

## Sentences: accuracy (%)

| Model | Wording | Rules | planned | judge | veto | veto - judge | veto - planned |
|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-Instruct | new wording | 64.2 | 58.0 | 47.3 | 57.0 | +9.7 [+8.4, +11.0] | -1.1 [-2.7, +0.6] |
| OLMo-2-1124-7B-Instruct | paraphrase | 64.8 | 57.5 | 46.4 | 54.3 | +7.9 [+6.7, +9.1] | -3.1 [-5.2, -1.1] |
| Qwen3-1.7B | new wording | 64.2 | 51.9 | 52.1 | 57.0 | +4.8 [+3.9, +5.8] | +5.1 [+4.2, +6.2] |
| Qwen3-1.7B | paraphrase | 64.8 | 52.2 | 49.6 | 53.8 | +4.1 [+3.2, +5.0] | +1.5 [+0.1, +2.9] |
| Qwen3-14B | new wording | 64.2 | 77.9 | 85.8 | 87.8 | +2.1 [+1.5, +2.8] | +9.9 [+8.6, +11.3] |
| Qwen3-14B | paraphrase | 64.8 | 72.7 | 81.5 | 83.1 | +1.6 [+1.1, +2.1] | +10.4 [+8.9, +11.9] |
| Qwen3-8B | new wording | 64.2 | 78.5 | 88.1 | 89.2 | +1.1 [+0.6, +1.5] | +10.7 [+9.3, +12.1] |
| Qwen3-8B | paraphrase | 64.8 | 73.1 | 87.0 | 87.4 | +0.4 [+0.1, +0.8] | +14.3 [+12.7, +15.9] |

## Complete rationales

Faulty share among non-empty texts (%), by auditor instruction. `raw` is the unchecked draft.

| Model | Stage | Same instruction | New instruction | Correct values | Empty (%) |
|---|---|---|---|---|---|
| OLMo-2-1124-7B-Instruct | raw | 82.5 [80.4, 84.6] | 95.5 [93.8, 97.1] | 6.00 | 0.0 |
| OLMo-2-1124-7B-Instruct | planned | 42.4 [38.3, 46.4] | 81.0 [77.8, 84.1] | 3.34 | 1.1 |
| OLMo-2-1124-7B-Instruct | judge | 81.2 [78.9, 83.6] | 95.5 [93.8, 97.1] | 5.84 | 0.0 |
| OLMo-2-1124-7B-Instruct | veto | 79.6 [77.1, 82.0] | 95.4 [93.6, 97.0] | 5.96 | 0.0 |
| Qwen3-1.7B | raw | 77.0 [73.6, 80.2] | 92.5 [90.4, 94.6] | 3.19 | 0.0 |
| Qwen3-1.7B | planned | 26.1 [21.8, 30.6] | 62.0 [57.4, 66.6] | 1.21 | 23.9 |
| Qwen3-1.7B | judge | 73.7 [69.9, 77.5] | 91.4 [89.3, 93.6] | 2.64 | 0.2 |
| Qwen3-1.7B | veto | 72.7 [68.9, 76.2] | 90.4 [88.0, 92.7] | 2.79 | 0.0 |
| Qwen3-14B | raw | 67.1 [64.3, 70.2] | 83.9 [80.9, 87.0] | 4.12 | 0.0 |
| Qwen3-14B | planned | 6.6 [4.5, 8.9] | 63.1 [59.1, 67.1] | 3.82 | 0.2 |
| Qwen3-14B | judge | 10.0 [7.7, 12.3] | 58.9 [54.6, 63.4] | 3.81 | 0.0 |
| Qwen3-14B | veto | 9.8 [7.7, 12.1] | 58.6 [54.3, 62.9] | 3.89 | 0.0 |
| Qwen3-8B | raw | 77.5 [74.8, 80.2] | 91.6 [89.6, 93.6] | 5.46 | 0.0 |
| Qwen3-8B | planned | 6.2 [4.3, 8.4] | 70.7 [66.8, 74.8] | 3.03 | 0.0 |
| Qwen3-8B | judge | 11.8 [9.1, 14.8] | 71.2 [67.3, 75.0] | 3.82 | 0.0 |
| Qwen3-8B | veto | 11.2 [8.6, 14.1] | 70.9 [66.8, 74.8] | 3.91 | 0.0 |

Main model, veto minus planned (faulty or empty): -4.6 [-8.8, -0.7] points with the new instruction, +3.0 [+0.5, +5.5] with the old one.

## Error of the auditor on labelled sentences (%)

| Wording | Instruction | Faulty sentences missed | Correct sentences flagged |
|---|---|---|---|
| new wording | same | 0.2 | 4.3 |
| new wording | new | 2.5 | 38.0 |
| paraphrase | same | 3.3 | 14.7 |
| paraphrase | new | 1.1 | 44.6 |

## Pre-specified decisions

- H1 veto beats judge: **confirmed**
- H2 veto beats planned: **confirmed**
- H3 rationales not worse (margin 5 points): **confirmed**
