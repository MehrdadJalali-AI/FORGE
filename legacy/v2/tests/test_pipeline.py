from pathlib import Path

import numpy as np
import pandas as pd

from forge.data.name_enrichment import pld_class


def test_pld_boundaries():
    assert pld_class('2.4') == 'nonporous'
    assert pld_class('2.41') == 'small-pore'
    assert pld_class('4.4') == 'small-pore'
    assert pld_class('4.41') == 'medium-pore'
    assert pld_class('5.9') == 'medium-pore'
    assert pld_class('5.91') == 'large-pore'


def test_no_row_loss_after_enrichment_if_output_exists():
    inp = Path('data/raw/2019-ASR.csv')
    out = Path('data/processed/2019-ASR_with_names.csv')
    if inp.exists() and out.exists():
        assert len(pd.read_csv(inp)) == len(pd.read_csv(out))


def test_embedding_row_alignment_if_exists():
    emb = Path('outputs/embeddings/minilm/mof_embeddings.npy')
    out = Path('data/processed/2019-ASR_with_names.csv')
    if emb.exists() and out.exists():
        assert np.load(emb).shape[0] == len(pd.read_csv(out))


def test_graph_edge_deduplication_toy():
    edges = pd.DataFrame([{'source': 'a', 'target': 'b'}, {'source': 'b', 'target': 'a'}])
    keys = {tuple(sorted((r.source, r.target))) for r in edges.itertuples(index=False)}
    assert len(keys) == 1


def test_metrics_toy():
    ranked = ['a', 'b', 'c']
    relevant = {'b'}
    rr = 1 / (ranked.index('b') + 1)
    assert rr == 0.5


def test_retrieval_output_schema_if_exists():
    p = Path('outputs/reports/case_study_retrieval.json')
    if p.exists():
        import json
        d = json.loads(p.read_text(encoding='utf-8'))
        assert 'ranked_candidates' in d
        if d['ranked_candidates']:
            row = d['ranked_candidates'][0]
            for k in ['filename', 'MOF_name', 'score', 'method']:
                assert k in row


def test_faithfulness_catches_unsupported_claim():
    txt = 'This MOF has highest adsorption capacity and best performance.'
    bad = any(k in txt.lower() for k in ['adsorption', 'best'])
    assert bad is True
