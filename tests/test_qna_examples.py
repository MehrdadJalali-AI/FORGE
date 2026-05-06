from pathlib import Path
import json

import pytest


FORBIDDEN_PHRASES = ["experimentally validated", "highest-performing"]
REQUIRED_DISCLAIMER_TERMS = ["prioritized hypothesis", "not validated", "descriptor"]


def test_qna_outputs_do_not_contain_unsupported_validation_claims():
    p = Path("outputs/reports/forge_qna_examples.json")
    if not p.exists():
        pytest.skip("Q&A examples not generated yet")
    rows = json.loads(p.read_text(encoding="utf-8"))
    for row in rows:
        text = str(row.get("checked_answer", "")).lower()
        assert not any(k in text for k in FORBIDDEN_PHRASES)
        assert any(k in text for k in REQUIRED_DISCLAIMER_TERMS)
