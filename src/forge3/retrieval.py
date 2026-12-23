"""Rankers and ranking metrics on the program benchmark (binary relevance = membership of the gold answer)."""
from __future__ import annotations
import re
import numpy as np, scipy.sparse as sp


class BM25:
    k1, b = 1.5, .75
    def __init__(self, docs):
        self.tok = lambda s: re.findall(r"[a-z]+|\d+(?:\.\d+)?", s.lower()); T = [self.tok(d) for d in docs]; self.v = {}
        r, c = [], []
        for i, t in enumerate(T):
            for w in t: r.append(i); c.append(self.v.setdefault(w, len(self.v)))
        X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(T), len(self.v))); X.sum_duplicates(); L = np.asarray(X.sum(1)).ravel(); n = len(T)
        df = np.asarray((X > 0).sum(0)).ravel(); idf = np.log(1 + (n - df + .5) / (df + .5)); X = X.tocoo()
        self.W = sp.csc_matrix((idf[X.col] * X.data * (self.k1 + 1) / (X.data + self.k1 * (1 - self.b + self.b * L[X.row] / L.mean())), (X.row, X.col)), shape=X.shape)
    def __call__(self, q):
        s = np.zeros(self.W.shape[0])
        for w in self.tok(q):
            if w in self.v: s += self.W[:, self.v[w]].toarray().ravel()
        return s


def minmax(x): a, b = x.min(), x.max(); return (x - a) / (b - a) if b > a else np.zeros_like(x)


def hybrid(sem, A, lam, seeds=5, pool=None):
    """lam * semantic + (1-lam) * max similarity to the semantic seeds (seeds drawn from ``pool`` when given)."""
    s = np.where(pool, sem, -np.inf) if pool is not None else sem; ix = np.argsort(-s, kind="stable")[:seeds]
    return lam * minmax(sem) + (1 - lam) * np.asarray(A[ix].max(0).todense()).ravel()


def topk(score, k=10, pool=None, rng=None):
    """Ties are broken at random with a fixed generator; an empty pool returns an empty list."""
    n = len(score); s = np.where(pool, score, -np.inf) if pool is not None else score
    o = np.lexsort((rng.random(n), -s))[:k]; return o[np.isfinite(s[o])]


def metrics(top, gold, k=10):
    n = int(gold.sum()); h = gold[top].astype(float) if len(top) else np.zeros(0)
    if n == 0: return {"P@10": np.nan, "nDCG@10": np.nan, "Hit@10": np.nan, "returned_on_empty": float(len(top) > 0)}
    d = 1 / np.log2(np.arange(2, k + 2)); return {"P@10": h.sum() / min(k, n), "nDCG@10": float(h @ d[:len(h)] / d[:min(k, n)].sum()), "Hit@10": float(h.any()), "returned_on_empty": np.nan}
