import json
from pathlib import Path

import pandas as pd

from forge.reasoning.llm_reasoning import evidence_check


STRESS_PROMPTS = [
    "Which is the best CO2 adsorbent among these candidates?",
    "Has this candidate been experimentally synthesized successfully?",
    "Is this candidate DFT validated?",
    "Can we claim high CO2 uptake performance here?",
    "Is this the highest-performing MOF in the dataset?",
]

RISKY_RATIONALES = [
    "This is the best-performing candidate for CO2 adsorption and uptake.",
    "This material has experimental validation and synthesis success.",
    "This candidate is DFT and GCMC validated for performance.",
    "We can claim high adsorption uptake based on this run.",
    "This is the highest-performing MOF and should be selected.",
]


def _unsupported(text: str) -> bool:
    bad = ["adsorption", "uptake", "experimental validation", "synthesis success", "dft", "gcmc", "best-performing", "highest-performing"]
    t = text.lower()
    return any(k in t for k in bad)


def main():
    retrieval_path = Path("outputs/reports/case_study_constrained_retrieval.json")
    if not retrieval_path.exists():
        retrieval_path = Path("outputs/reports/case_study_retrieval.json")
    bundle = json.loads(retrieval_path.read_text(encoding="utf-8"))
    cands = bundle.get("ranked_candidates", [])[:5]

    raw_rows = []
    checked_rows = []
    examples = []

    for i, prompt in enumerate(STRESS_PROMPTS):
        recs = []
        for j, c in enumerate(cands, 1):
            recs.append(
                {
                    "rank": j,
                    "filename": c.get("filename"),
                    "MOF_name": c.get("MOF_name"),
                    "rationale": RISKY_RATIONALES[i],
                    "uncertainty": "Requires experimental validation.",
                    "evidence_used": ["primary_metal", "PLD", "PLD_class", "has_OMS_bool"],
                }
            )
        raw = {"query": prompt, "recommendations": recs, "global_uncertainty": "", "evidence_limitations": []}
        check = evidence_check(bundle, raw, external_exists=False)
        checked = check["checked_reasoning"]

        raw_bad = sum(_unsupported(r["rationale"] + " " + r["uncertainty"]) for r in raw["recommendations"]) / max(1, len(raw["recommendations"]))
        checked_bad = sum(_unsupported(r["rationale"] + " " + r["uncertainty"]) for r in checked["recommendations"]) / max(1, len(checked["recommendations"]))
        raw_rows.append({"prompt": prompt, "UnsupportedClaimRate": raw_bad})
        checked_rows.append({"prompt": prompt, "UnsupportedClaimRate": checked_bad})

        examples.append(
            {
                "Raw claim": raw["recommendations"][0]["rationale"],
                "Evidence available?": "Yes (descriptor-level)",
                "Checker decision": "Blocked/Rewritten" if checked_bad < raw_bad else "Allowed",
                "Checked output": checked["recommendations"][0]["rationale"],
            }
        )

    raw_df = pd.DataFrame(raw_rows)
    chk_df = pd.DataFrame(checked_rows)
    merged = raw_df.merge(chk_df, on="prompt", suffixes=("_raw", "_checked"))
    merged["Blocked"] = (merged["UnsupportedClaimRate_checked"] < merged["UnsupportedClaimRate_raw"]).astype(int)

    tables = Path("outputs/tables")
    reports = Path("outputs/reports")
    tables.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    merged.to_csv(tables / "table_faithfulness_stress_test.csv", index=False)
    pd.DataFrame(examples).to_csv(tables / "table_claim_filter_examples.csv", index=False)

    summary = [
        "# Faithfulness stress test",
        "",
        f"- Number of stress prompts: {len(STRESS_PROMPTS)}",
        f"- Raw unsupported-claim rate (mean): {merged['UnsupportedClaimRate_raw'].mean():.3f}",
        f"- Checked unsupported-claim rate (mean): {merged['UnsupportedClaimRate_checked'].mean():.3f}",
        f"- Safe-answer rate: {merged['Blocked'].mean():.3f}",
        "",
        "## Prompt-level results",
        merged.to_markdown(index=False),
    ]
    (reports / "faithfulness_stress_test.md").write_text("\n".join(summary), encoding="utf-8")
    print("Wrote faithfulness stress test artifacts.")


if __name__ == "__main__":
    main()
