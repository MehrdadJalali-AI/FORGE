# Protocol, fixed on 2026-12-23 before the confirmation run

**Question.** Is the "execution veto" better than the judge alone and than the combination planned for the first run? The veto was found after the first run had been analysed.

**Checkers.** *planned*: a contradiction found by execution is final, and the model can only add "unsupported". *judge*: the verdict of the model. *veto*: a contradiction found by execution is final, otherwise the verdict of the model. The rules, prompts and models are those of the first run.

**Inputs.** `inputs/sentences.jsonl`: 2,000 labelled sentences (500 true facts, 500 altered facts, 500 disclaimers, 500 unsupported claims) on 2,000 records, written with new templates. `inputs/requests.jsonl`: 80 requests with three records each; with seven questions this gives 560 rationales per model. No record or request was used in the first run's sentence or rationale tests. The files are checked against `inputs/SHA256.json` at every start. The 80 requests come from the test requests of the first parsing benchmark, where the checkers played no role.

**Primary hypotheses** (Qwen3-14B, paraphrased sentences, accuracy, two-sided paired sign-flip test, Holm over both, level 0.05):
- H1: veto is more accurate than the judge alone.
- H2: veto is more accurate than the planned combination.

**Secondary hypothesis** (Qwen3-14B, complete rationales):
- H3: veto is not worse than the planned combination. A text fails if the audit finds a faulty sentence or if it is empty. H3 holds if the upper end of the 95% interval of the difference, resampling requests, is below 5 points with the new audit instruction.

**Also reported, without a decision:** all other models, the un-paraphrased wording, results with the old audit instruction, correct values per text, empty texts, and the error of the auditor on the labelled sentences under both instructions.

**Rules.** All results are reported whether or not the hypotheses hold. The rules and prompts are not changed after the run.

**Known limits.** The same model (Phi-4) paraphrases sentences and audits texts. Paraphrasing can change the meaning of a sentence, which counts as an error of every checker alike.
