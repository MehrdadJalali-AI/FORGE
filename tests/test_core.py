import json
import numpy as np, pytest
from forge3 import benchmark as B, claims as C, dsl, graph as G, missing as M, parsing as P, retrieval as R, stats as S
from forge3.data import load, node_text

A = lambda f, o, v: {"field": f, "op": o, "value": v}
@pytest.fixture(scope="session")
def df(): return load()


def test_corpus(df):
    assert len(df) == 12020 and df["id"].is_unique and set(df["metals"].iloc[1]) == {"K", "Pb"}


def test_density_column_is_density():
    import pandas as pd
    from forge3.data import ROOT
    r = pd.read_csv(ROOT / "data/2019-ASR.csv", low_memory=False, encoding="utf-8-sig"); r = r[r.ASA_m2_g > 0]
    assert np.allclose(r.ASA_m2_cm3 / r.ASA_m2_g, r.cm3_g, rtol=1e-3)


def test_negation_is_not_inverted(df):
    """The released parser turned 'without open metal sites' into 'with open metal sites'."""
    q = "Find Cu MOFs without open metal sites."
    assert P.legacy_parse(q)["where"]["and"][1]["value"] is True          # documents the old defect
    assert not df["OMS"][dsl.execute(P.rule_parse(q)["where"], df)[0]].any()


def test_kleene_bounds_truth(df):
    r = np.random.default_rng(0); mask = {f: r.random(len(df)) < .4 for f in ("PLD", "OMS", "metals")}
    for q in B.build(df, 2, 2):
        w = q["program"]["where"]; t = dsl.execute(w, df)[0]; c, p = dsl.execute(w, df, mask); assert (c <= t).all() and (t <= p).all()


def test_double_negation(df):
    n = {"and": [A("metals", "contains", ["Zn"]), A("OMS", "==", True)]}
    for m in (None, {"OMS": np.arange(len(df)) % 3 == 0}):
        for a, b in zip(dsl.execute(n, df, m), dsl.execute({"not": {"not": n}}, df, m)): assert (a == b).all()


@pytest.mark.parametrize("bad", [{"where": A("CO2", ">", 1)}, {"where": A("PLD", "~", 1)}, {"where": A("OMS", "==", "yes")}, {"where": {"and": []}}, {"where": A("metals", "contains", ["Xx"])}, {"where": None, "unsupported": ["colour"]}, []])
def test_invalid_programs(bad):
    with pytest.raises(dsl.ProgramError): dsl.validate(bad)


def test_rules_solve_templates(df):
    assert np.mean([P.score(P.rule_parse(q["query"]), q["program"], df)["exact"] for q in B.build(df, 5, 5)]) > .95


def test_consensus_groups_by_answer(df):
    a = {"where": A("pore_class", "in", ["large"]), "order_by": None, "unsupported": []}; b = {"where": A("PLD", ">", 5.9), "order_by": None, "unsupported": []}; c = {"where": A("PLD", ">", 7), "order_by": None, "unsupported": []}
    p, conf = P.consensus([a, c, b, None], df); assert dsl.denotation(p, df) == dsl.denotation(a, df) and conf == .5


def test_refusal_scoring(df):
    g = {"where": None, "order_by": None, "unsupported": ["band_gap"]}; ok = {"where": A("OMS", "==", True), "order_by": None, "unsupported": []}
    assert P.score(ok, g, df)["unsafe"] == 1 and P.score(None, ok, df)["over_refusal"] == 1 and P.score(g, g, df)["exact"] == 1


def test_similarity_is_not_distance(df):
    X = G.descriptor_matrix(df.iloc[:500]); I, s = G.knn(X, 5); assert (np.diff(s, axis=1) <= 1e-6).all(); assert (I != np.arange(500)[:, None]).all()


def test_ablated_inputs_do_not_see_field(df):
    d2 = df.copy(); d2["OMS"] = ~d2["OMS"]
    assert np.array_equal(G.descriptor_matrix(df, ("OMS",)), G.descriptor_matrix(d2, ("OMS",))); assert node_text(next(df.itertuples()), ("OMS",)) == node_text(next(d2.itertuples()), ("OMS",))


def test_vote_excludes_self():
    import scipy.sparse as sp
    y = np.array([True, False, False]); w = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)); v = G.vote(w, y, np.array([True, True, True]), prior=.5); assert v[0] == .25


def test_fdr_control():
    r = np.random.default_rng(1); f = []
    for _ in range(300):
        y = r.random(1200) < .4; mu = y * .8 + r.normal(size=1200); s = M.bh(M.conformal_pvalues(mu[:800], y[:800], mu[800:]), .2); f.append((s & ~y[800:]).sum() / max(1, s.sum()))
    assert np.mean(f) < .22


def test_claim_checker(df):
    r = C.record(df.iloc[2]); n = "ACOCOM"; v = lambda s: C.check_sentence(s, [r], r)[0]
    assert v(f"{n} has a pore limiting diameter of 13.03 angstrom.") == "supported"; assert v(f"{n} has a pore limiting diameter of 1.303 nm.") == "supported"
    assert v(f"{n} has a pore limiting diameter of 9.1 angstrom.") == "contradicted"; assert v(f"{n} has no open metal sites.") == "contradicted"
    assert v(f"{n} is the best CO2 adsorbent.") == "unsupported"; assert v(f"{n} has not been validated by DFT.") == "supported"


def test_identifier_digits_are_not_values(df):
    r = C.record(df[df.id.str.startswith("DUXLUF01")].iloc[0]); assert C.check_sentence(f"The void fraction of DUXLUF01 is {r['VF']}.", [r], r)[0] == "supported"


def test_bm25_and_empty_pool():
    b = R.BM25(["copper large pore", "zinc small pore"]); s = b("zinc"); assert s[1] > s[0]; assert len(R.topk(s, 5, np.zeros(2, bool), np.random.default_rng(0))) == 0


def test_stats(): assert S.cp_upper(0, 45, .1) < .06 and S.sign_flip_p(np.ones(20)) < .001 and (S.holm([.01, .04, .03]) >= [.01, .04, .03]).all()


def test_execution_veto():
    from forge3.claims import combine, combine_veto
    assert combine_veto("contradicted", "supported") == "contradicted"
    assert combine_veto("unsupported", "supported") == "supported"
    assert combine_veto("supported", "contradicted") == "contradicted"
    assert combine("supported", "contradicted") == "supported"      # behaviour of the server run, kept for reproducibility
