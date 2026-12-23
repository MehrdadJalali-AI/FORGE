# Protocol of the blinded reading, fixed before any sentence was read

**Question.** How many sentences of the checked rationales are really faulty, and which of the two audit instructions is closer to a human reading?

**Material.** Qwen3-14B, confirmation run. 125 sentences from rationales checked with the execution veto and 55 from unchecked drafts, at most one per rationale, plus 20 sentences shown twice. Sentences were drawn at random within the four combinations of the two audit verdicts. Rare combinations are over-represented, and the analysis weights every combination by its true frequency.

**Blinding.** The page shows the request, the question, the three records and the text. It does not show or contain the stage, the audit verdicts or which sentences are repeated. These are in `key/key.csv`, which the reader should not open before finishing. A reader may still guess from the style that a text was revised.

**Answers.** Correct, wrong value, unsupported claim, hedged claim, cannot decide. The definitions are on the page.

**Analysis** (`python -m forge3.reading analyse`), for "clear faults" (wrong value or unsupported claim) and for "including hedged claims":
1. Share of faulty sentences in drafts and in checked texts, with 95% intervals (Jeffreys posterior in each combination). This is the main result.
2. For each audit instruction, the share of faulty sentences missed and of correct sentences flagged.
3. Share of rationales with a faulty sentence. This is calculated from the sentence rates and assumes that faults within a text are independent, so it is an approximation.
4. Agreement on the repeated sentences and, with a second reader, Cohen's kappa.

"Cannot decide" counts as not faulty, and the result with the opposite choice is also given. All results are reported, whatever they show.

**Limits.** The reader is an author who knows the study and has seen the audit results. A second, independent reader is recommended.

## Deviation, recorded on 2026-12-23
The planned blinded human reading has not taken place. The labels were assigned by Claude (`llm_reader/answers_claude_llm.csv`). An expert then reviewed them, with the labels visible, and changed none (`llm_reader/answers_after_expert_review.csv`; all 200 answers are identical). The paper reports them as labels by Claude with expert review and not as an independent human reading. The analysis was not changed.
