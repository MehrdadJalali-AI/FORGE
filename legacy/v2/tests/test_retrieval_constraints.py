from pathlib import Path

import pandas as pd
import pytest


def test_constrained_top5_respects_cu_large_pore_oms():
    p = Path("outputs/reports/case_study_constrained_retrieval.csv")
    if not p.exists():
        pytest.skip("Constrained retrieval output not generated yet")
    df = pd.read_csv(p).head(5)
    assert len(df) > 0
    for _, row in df.iterrows():
        metal_ok = str(row.get("primary_metal", "")).strip().lower() == "cu" or "cu" in str(row.get("All_Metals", "")).lower()
        pore_ok = str(row.get("PLD_class", "")).strip() == "large-pore"
        oms_ok = bool(row.get("has_OMS_bool", False))
        assert metal_ok and pore_ok and oms_ok
