import argparse
import json
from pathlib import Path

import pandas as pd


UNSUPPORTED_TERMS = ['adsorption', 'uptake', 'experimental validation', 'synthesis success', 'dft', 'gcmc', 'best-performing', 'highest-performing']


def eval_reasoning(retrieval: dict, reasoning: dict) -> pd.DataFrame:
    cand = {r['filename']: r for r in retrieval.get('ranked_candidates', [])}
    rows = []
    for rec in reasoning.get('recommendations', []):
        f = rec.get('filename')
        exists = f in cand
        ev = rec.get('evidence_used', [])
        txt = (str(rec.get('rationale', '')) + ' ' + str(rec.get('uncertainty', ''))).lower()
        bad = any(k in txt for k in UNSUPPORTED_TERMS)
        rows.append({
            'filename': f,
            'candidate_exists': exists,
            'metadata_consistent': exists,
            'unsupported_claim': bad,
            'evidence_fields_count': len(ev),
        })
    return pd.DataFrame(rows)


def summary_md(name: str, df: pd.DataFrame) -> str:
    unsupported_rate = float(df['unsupported_claim'].mean()) if len(df) else 0.0
    exists_rate = float(df['candidate_exists'].mean()) if len(df) else 0.0
    coverage = float((df['evidence_fields_count'] >= 3).mean()) if len(df) else 0.0
    return f"## {name}\n- Candidate existence rate: {exists_rate:.3f}\n- Unsupported claim rate: {unsupported_rate:.3f}\n- Evidence coverage (>=3 fields): {coverage:.3f}\n"


def to_tex(df: pd.DataFrame, path: Path):
    path.write_text(df.to_latex(index=False), encoding='utf-8')


def compact(df: pd.DataFrame, label: str) -> pd.DataFrame:
    return pd.DataFrame([
        {
            'Mode': label,
            'CandidateExistence': round(float(df['candidate_exists'].mean()) if len(df) else 0.0, 3),
            'UnsupportedClaimRate': round(float(df['unsupported_claim'].mean()) if len(df) else 0.0, 3),
            'EvidenceCoverage_ge3': round(float((df['evidence_fields_count'] >= 3).mean()) if len(df) else 0.0, 3),
        }
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retrieval', required=True)
    ap.add_argument('--reasoning-raw', required=True)
    ap.add_argument('--reasoning-checked', required=True)
    args = ap.parse_args()

    ret = json.loads(Path(args.retrieval).read_text(encoding='utf-8'))
    raw = json.loads(Path(args.reasoning_raw).read_text(encoding='utf-8'))
    checked = json.loads(Path(args.reasoning_checked).read_text(encoding='utf-8'))

    raw_df = eval_reasoning(ret, raw)
    chk_df = eval_reasoning(ret, checked)

    Path('outputs/tables').mkdir(parents=True, exist_ok=True)
    Path('outputs/reports').mkdir(parents=True, exist_ok=True)

    raw_df.to_csv('outputs/tables/table_llm_faithfulness_raw.csv', index=False)
    chk_df.to_csv('outputs/tables/table_llm_faithfulness_checked.csv', index=False)
    to_tex(raw_df, Path('outputs/tables/table_llm_faithfulness_raw.tex'))
    to_tex(chk_df, Path('outputs/tables/table_llm_faithfulness_checked.tex'))

    comp = pd.concat([compact(raw_df, 'Raw'), compact(chk_df, 'Checked')], ignore_index=True)
    comp.to_csv('outputs/tables/table_llm_faithfulness_comparison_compact.csv', index=False)
    to_tex(comp, Path('outputs/tables/table_llm_faithfulness_comparison_compact.tex'))

    md = ['# LLM Faithfulness Comparison', '', summary_md('Raw free-form output', raw_df), '', summary_md('Evidence-checked output', chk_df)]
    Path('outputs/reports/llm_faithfulness_comparison.md').write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    main()
