from pathlib import Path

import pandas as pd
import pytest


def test_raw_data_exists():
    assert Path("data/raw/2019-ASR.csv").exists()


def test_enriched_data_row_count_and_loss():
    enriched = Path("data/processed/2019-ASR_with_names.csv")
    report = Path("outputs/data/enrichment_quality_report.json")
    if not enriched.exists():
        pytest.skip("Enriched data not generated yet")
    df = pd.read_csv(enriched)
    assert len(df) == 12020
    if report.exists():
        import json

        payload = json.loads(report.read_text(encoding="utf-8"))
        assert int(payload.get("row_loss", -1)) == 0
