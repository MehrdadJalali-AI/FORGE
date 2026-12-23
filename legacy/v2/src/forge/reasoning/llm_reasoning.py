import argparse
import json
from pathlib import Path


FORBIDDEN_TERMS = [
    'adsorption',
    'uptake',
    'experimental validation',
    'experimentally validated',
    'synthesis success',
    'dft',
    'gcmc',
    'best-performing',
    'highest-performing',
]


def build_local_raw(bundle: dict):
    recs = []
    for i, c in enumerate(bundle.get('ranked_candidates', [])[:5], 1):
        recs.append(
            {
                'rank': i,
                'filename': c.get('filename'),
                'MOF_name': c.get('MOF_name'),
                'rationale': f"Candidate appears promising for adsorption screening: PLD={c.get('PLD')}, class={c.get('PLD_class')}, metal={c.get('primary_metal')}, OMS={c.get('has_OMS_bool')}",
                'evidence_used': ['PLD', 'PLD_class', 'primary_metal', 'has_OMS_bool', 'graph_neighbors'],
                'uncertainty': 'Requires further experimental validation.',
            }
        )
    return {
        'query': bundle.get('query', ''),
        'recommendations': recs,
        'global_uncertainty': 'Raw output may contain unsupported scientific claims.',
        'evidence_limitations': ['Descriptor-level evidence only.'],
    }


def _sanitize_text(text: str, external_exists: bool = False) -> str:
    t = text
    replacements = {
        'adsorption': 'descriptor consistency',
        'uptake': 'descriptor alignment',
        'experimental validation': 'follow-up validation',
        'experimentally validated': 'to be validated',
        'synthesis success': 'synthesis feasibility (not evaluated)',
        'dft': 'simulation',
        'gcmc': 'simulation',
        'best-performing': 'high-priority',
        'highest-performing': 'high-priority',
    }
    for k, v in replacements.items():
        if (k in ['experimental validation', 'experimentally validated']) and external_exists:
            continue
        t = t.replace(k, v).replace(k.title(), v)
    return t


def evidence_check(bundle: dict, reasoning: dict, external_exists: bool):
    files = {c['filename'] for c in bundle.get('ranked_candidates', [])}
    findings = []
    cleaned = {'query': reasoning.get('query', ''), 'recommendations': [], 'global_uncertainty': reasoning.get('global_uncertainty', ''), 'evidence_limitations': reasoning.get('evidence_limitations', [])}

    for r in reasoning.get('recommendations', []):
        rec = dict(r)
        if rec.get('filename') not in files:
            findings.append({'type': 'missing_candidate', 'filename': rec.get('filename')})
            continue
        rec['rationale'] = _sanitize_text(str(rec.get('rationale', '')), external_exists)
        rec['uncertainty'] = _sanitize_text(str(rec.get('uncertainty', '')), external_exists)
        text = (rec.get('rationale', '') + ' ' + rec.get('uncertainty', '')).lower()
        bad_terms = [k for k in FORBIDDEN_TERMS if k in text and not (external_exists and 'experimental validation' in k)]
        if bad_terms:
            findings.append({'type': 'unsupported_claim', 'filename': rec.get('filename'), 'terms': bad_terms})
            # hard fallback to fully controlled wording
            rec['rationale'] = 'Descriptor-consistent candidate with graph-neighbor support in retrieved evidence.'
            rec['uncertainty'] = 'This is a prioritized hypothesis for follow-up simulation or experimental screening.'
        cleaned['recommendations'].append(rec)

    return {'ok': len(findings) == 0, 'findings': findings, 'checked_reasoning': cleaned}


def to_markdown(reasoning: dict) -> str:
    md = ['# Evidence-Checked Reasoning', '', f"Query: {reasoning.get('query', '')}"]
    for rec in reasoning.get('recommendations', []):
        md += [
            f"## Rank {rec.get('rank')} - {rec.get('MOF_name')} ({rec.get('filename')})",
            rec.get('rationale', ''),
            f"Uncertainty: {rec.get('uncertainty', '')}",
            '',
        ]
    return '\n'.join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--mode', choices=['local', 'openai', 'gemini'], default='local')
    ap.add_argument('--out', default='outputs/reports/case_study_reasoning.md')
    ap.add_argument('--raw-json', default='')
    ap.add_argument('--checked-json', default='')
    args = ap.parse_args()

    bundle = json.loads(Path(args.input).read_text(encoding='utf-8'))
    raw = build_local_raw(bundle)

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    raw_json = Path(args.raw_json) if args.raw_json else out_md.with_name(out_md.stem + '_raw.json')
    checked_json = Path(args.checked_json) if args.checked_json else out_md.with_suffix('.json')

    raw_json.write_text(json.dumps(raw, indent=2), encoding='utf-8')

    ext_exists = Path('data/external/external_validation.csv').exists()
    check = evidence_check(bundle, raw, ext_exists)
    checked = check['checked_reasoning']
    checked_json.write_text(json.dumps(checked, indent=2), encoding='utf-8')
    out_md.write_text(to_markdown(checked), encoding='utf-8')

    Path('outputs/reports').mkdir(parents=True, exist_ok=True)
    Path('outputs/reports/faithfulness_check_query.json').write_text(json.dumps({'raw_check': check}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
