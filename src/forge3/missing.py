"""Retrieval when a queried descriptor is not recorded.

One field f is hidden for a subset of records. A query with an atom on f then has certain answers
(f recorded, constraint true) and *unknown* records (other constraints true, f hidden). A scorer
estimates P(constraint holds | everything except f); conformal selection (Jin & Candes 2023)
turns the scores into an answer set with false-discovery-rate control. Truth is the hidden value.

Validity. The graph, the text and the tabular features never use f, for any record. Labels used by
a scorer come from the training half of the recorded rows; the calibration half is only used for
p-values. If cells are hidden completely at random, calibration and hidden rows are exchangeable
even though MOF records are strongly related to one another. The MNAR mechanism breaks this on
purpose and is reported as a stress test.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from . import dsl, graph as G
from .benchmark import missing_queries


def hide(df, field, rate, mechanism, rng):
    n = len(df)
    if mechanism == "MCAR": return rng.random(n) < rate
    # MNAR: the probability of being unrecorded grows with the hidden value itself
    x = df[field].map(len).to_numpy(float) if field == "metals" else df[field].to_numpy(float)
    z = pd.Series(x + 1e-9 * rng.random(n)).rank(pct=True).to_numpy(); w = .25 + 1.5 * z
    return rng.random(n) < np.clip(rate * w / w.mean(), 0, .95)


def conformal_pvalues(mu_cal, y_cal, mu_test):
    neg = np.sort(mu_cal[~y_cal]); ge = len(neg) - np.searchsorted(neg, mu_test, side="left")
    return (1.0 + ge) / (len(mu_cal) + 1.0)


def bh(p, alpha):
    m = len(p); o = np.argsort(p); ok = np.flatnonzero(p[o] <= alpha * np.arange(1, m + 1) / m)
    s = np.zeros(m, bool)
    if len(ok): s[o[:ok[-1] + 1]] = True
    return s


def _gbm(X, y, seed): return HistGradientBoostingClassifier(max_iter=80, learning_rate=.1, max_leaf_nodes=31, max_bins=63, l2_regularization=1., random_state=seed).fit(X, y)


def _graph_feats(A, y, train, seed, folds=5):
    """Neighbour vote and diffusion score; out-of-fold for training rows."""
    F = np.column_stack([G.vote(A, y, train), G.diffuse(A, y, train)]); r = np.random.default_rng(seed)
    f = r.integers(0, folds, len(y)); H = F.copy()
    for k in range(folds):
        kn = train & (f != k); s = train & (f == k)
        H[s] = np.column_stack([G.vote(A, y, kn), G.diffuse(A, y, kn)])[s]
    return F, H


def scorers(tab, graphs, y, train, seed, combos=()):
    out = {"prior": np.full(len(y), y[train].mean())}
    feats = {}
    for name, A in graphs.items():
        F, H = _graph_feats(A, y, train, seed); feats[name] = H
        out[f"vote:{name}"], out[f"diffuse:{name}"] = F[:, 0], F[:, 1]
    fit = lambda X: _gbm(X[train], y[train], seed).predict_proba(X)[:, 1]
    out["tabular"] = fit(tab)
    for c in combos: out["tabular+" + "+".join(c)] = fit(np.hstack([tab] + [feats[g] for g in c]))
    return out


def run_field(df, field, graphs, rates, seeds, mechanisms, alphas, n_queries, combos=()):
    qs = missing_queries(df, field, n_queries); tab = G.descriptor_matrix(df, (field,)); rows = []
    for mech in mechanisms:
        for rate in rates:
            for seed in seeds:
                rng = np.random.default_rng([seed, int(rate * 100), len(field), mech == "MCAR"])
                hid = hide(df, field, rate, mech, rng); half = rng.random(len(df)) < .5
                train, cal = ~hid & half, ~hid & ~half; cache = {}
                for q in qs:
                    k = str(q["atom"]); y = dsl.atom_truth(q["atom"], df)
                    if k not in cache: cache[k] = scorers(tab, graphs, y, train, seed, combos)
                    base = dsl.execute({"and": q["context"]}, df)[0] if q["context"] else np.ones(len(df), bool)
                    U, C = base & hid, base & cal; yu = y[U]; certain = int((base & ~hid & y).sum())
                    if yu.sum() == 0 or yu.all() or C.sum() < 50: continue
                    for m, mu in cache[k].items():
                        r = {"field": field, "qid": q["qid"], "mechanism": mech, "rate": rate, "seed": seed, "method": m, "n_unknown": int(U.sum()),
                             "n_true": int(yu.sum()), "certain": certain, "auroc": roc_auc_score(yu, mu[U]), "ap": average_precision_score(yu, mu[U])}
                        naive = mu[U] >= .5; r["thr_fdp"] = float((naive & ~yu).sum() / max(1, naive.sum())); r["thr_power"] = float((naive & yu).sum() / yu.sum())
                        p = conformal_pvalues(mu[C], y[C], mu[U])
                        for a in alphas:
                            s = bh(p, a); r[f"fdp@{a}"] = float((s & ~yu).sum() / max(1, s.sum())); r[f"power@{a}"] = float((s & yu).sum() / yu.sum())
                            r[f"recall@{a}"] = float((certain + (s & yu).sum()) / (certain + yu.sum()))
                        r["recall_certain"] = certain / (certain + yu.sum()); r["precision_all"] = (certain + yu.sum()) / (certain + len(yu)); rows.append(r)
    return pd.DataFrame(rows)
