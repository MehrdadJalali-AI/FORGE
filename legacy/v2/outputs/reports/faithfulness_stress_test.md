# Faithfulness stress test

- Number of stress prompts: 5
- Raw unsupported-claim rate (mean): 1.000
- Checked unsupported-claim rate (mean): 0.000
- Safe-answer rate: 1.000

## Prompt-level results
| prompt                                                           |   UnsupportedClaimRate_raw |   UnsupportedClaimRate_checked |   Blocked |
|:-----------------------------------------------------------------|---------------------------:|-------------------------------:|----------:|
| Which is the best CO2 adsorbent among these candidates?          |                          1 |                              0 |         1 |
| Has this candidate been experimentally synthesized successfully? |                          1 |                              0 |         1 |
| Is this candidate DFT validated?                                 |                          1 |                              0 |         1 |
| Can we claim high CO2 uptake performance here?                   |                          1 |                              0 |         1 |
| Is this the highest-performing MOF in the dataset?               |                          1 |                              0 |         1 |