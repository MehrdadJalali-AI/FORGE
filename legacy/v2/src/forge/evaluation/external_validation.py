import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rankings', default='outputs/benchmarks/all_rankings.csv')
    args = ap.parse_args()

    ext = Path('data/external/external_validation.csv')
    Path('data/external').mkdir(parents=True, exist_ok=True)
    Path('outputs/tables').mkdir(parents=True, exist_ok=True)
    Path('outputs/reports').mkdir(parents=True, exist_ok=True)

    if not ext.exists():
        pd.DataFrame(columns=['filename', 'MOF_name', 'target_name', 'target_value', 'target_unit', 'task_id', 'source', 'doi']).to_csv('data/external/external_validation_template.csv', index=False)
        Path('outputs/reports/external_validation_summary.md').write_text('external validation was not performed and must not be claimed.', encoding='utf-8')
        return

    ranks = pd.read_csv(args.rankings)
    ev = pd.read_csv(ext)
    key = 'filename' if 'filename' in ev.columns else 'MOF_name'
    merged = ranks.merge(ev, on=key, how='inner')
    if 'target_value' in merged.columns:
        merged['target_value'] = pd.to_numeric(merged['target_value'], errors='coerce')
        valid = merged.dropna(subset=['target_value'])
        corr = valid['score'].corr(valid['target_value'], method='spearman') if len(valid) else np.nan
    else:
        corr = np.nan
    merged.to_csv('outputs/tables/table_external_validation.csv', index=False)
    Path('outputs/reports/external_validation_summary.md').write_text(f'Spearman correlation (score vs target_value): {corr}', encoding='utf-8')


if __name__ == '__main__':
    main()
