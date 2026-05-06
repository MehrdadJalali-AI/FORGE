from forge.reasoning.llm_reasoning import evidence_check


def test_evidence_checker_blocks_unsupported_claims():
    bundle = {"ranked_candidates": [{"filename": "A"}]}
    reasoning = {
        "query": "q",
        "recommendations": [
            {"filename": "A", "rationale": "Best-performing adsorption candidate.", "uncertainty": "Experimentally validated."}
        ],
    }
    out = evidence_check(bundle, reasoning, external_exists=False)
    rec = out["checked_reasoning"]["recommendations"][0]
    txt = (rec["rationale"] + " " + rec["uncertainty"]).lower()
    assert "adsorption" not in txt
    assert "best-performing" not in txt
