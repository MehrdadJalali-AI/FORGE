"""Sparse similarity graphs. Similarity is always 'larger = closer' and never a distance."""
from __future__ import annotations
import numpy as np, scipy.sparse as sp
from .data import NUMERIC


def knn(X, k=10, block=2048, forbid=None):
    """Exact cosine kNN. ``forbid``: integer group labels; same-group pairs are not linked."""
    X = np.asarray(X, np.float32); X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    n = len(X); I = np.empty((n, k), np.int32); S = np.empty((n, k), np.float32)
    for a in range(0, n, block):
        s = X[a:a + block] @ X.T; rows = np.arange(len(s)); s[rows, a + rows] = -np.inf
        if forbid is not None: s[forbid[a:a + block, None] == forbid[None, :]] = -np.inf
        j = np.argpartition(-s, k, axis=1)[:, :k]; v = np.take_along_axis(s, j, 1); o = np.argsort(-v, axis=1, kind="stable")
        I[a:a + block] = np.take_along_axis(j, o, 1); S[a:a + block] = np.take_along_axis(v, o, 1)
    return I, S


def to_sparse(I, S):
    n, k = I.shape; w = np.clip(S.ravel(), 1e-6, None)
    A = sp.csr_matrix((w, (np.repeat(np.arange(n), k), I.ravel())), shape=(n, n)); return A.maximum(A.T).tocsr()


def descriptor_matrix(df, exclude=()):
    """Standardised geometry plus down-weighted metal identity, without the excluded fields."""
    cols = []
    for f in NUMERIC:
        if f in exclude: continue
        x = np.log1p(df[f].to_numpy(float)); cols.append((x - x.mean()) / x.std())
    if "OMS" not in exclude: cols.append((df["OMS"].to_numpy(float) - .5) * 1.5)
    X = np.stack(cols, 1)
    if "metals" not in exclude:
        vocab = sorted({m for t in df["metals"] for m in t}); ix = {m: i for i, m in enumerate(vocab)}
        M = np.zeros((len(df), len(vocab)))
        for i, t in enumerate(df["metals"]):
            for m in t: M[i, ix[m]] = 1.5 / np.sqrt(len(t))
        X = np.hstack([X, M])
    return X


def provenance(df, min_shared=4, drop_family=False, permute=None, max_group=60):
    """Provenance edges from CSD refcodes, without looking at any descriptor.

    Refcodes are assigned largely in sequence, so structures sharing leading letters often come from one
    study. Weight: 1 for a shared 4-letter stem, 2 for 5 letters, 4 for the same 6-letter family.
    ``permute`` (a seed) reassigns refcodes to rows at random: same topology, no information.
    """
    ref = df["refcode"].to_numpy(object)
    if permute is not None: ref = np.random.default_rng(permute).permutation(ref)
    n = len(ref); W = {}
    for L, w in ((4, 1.), (5, 2.), (6, 4.)):
        if L < min_shared: continue
        d = {}
        for i, r in enumerate(ref):
            if isinstance(r, str): d.setdefault(r[:L], []).append(i)
        for v in d.values():
            if 1 < len(v) <= max_group:
                for a in range(len(v)):
                    for b in range(a + 1, len(v)): W[v[a], v[b]] = max(w, W.get((v[a], v[b]), 0))
    if drop_family: W = {k: w for k, w in W.items() if ref[k[0]][:6] != ref[k[1]][:6]}
    if not W: return sp.csr_matrix((n, n))
    ij = np.array(list(W)); w = np.array(list(W.values())); A = sp.csr_matrix((w, (ij[:, 0], ij[:, 1])), shape=(n, n)); return (A + A.T).tocsr()


def vote(A, y, known, prior=None, smooth=1.0):
    """Similarity-weighted neighbour estimate of P(y=1) from ``known`` labels (self excluded)."""
    k = known.astype(float); prior = float(y[known].mean()) if prior is None else prior
    return (A @ (k * y) + smooth * prior) / (A @ k + smooth)


def diffuse(A, y, known, alpha=.85, iters=20):
    """Random walk with restart from labelled nodes: diffused positives / diffused labelled mass."""
    d = np.asarray(A.sum(1)).ravel(); P = sp.diags(1 / np.maximum(d, 1e-9)) @ A
    k = known.astype(float); b = k * y; prior = float(y[known].mean()); num, den = b.copy(), k.copy()
    for _ in range(iters): num, den = alpha * (P @ num) + (1 - alpha) * b, alpha * (P @ den) + (1 - alpha) * k
    return (num + 1e-3 * prior) / (den + 1e-3)


def stats(A):
    from scipy.sparse.csgraph import connected_components
    n = A.shape[0]; m = A.nnz // 2; deg = np.diff(A.indptr); nc, lab = connected_components(A, directed=False)
    return {"nodes": n, "edges": int(m), "density": 2 * m / (n * (n - 1)), "mean_degree": float(deg.mean()), "median_degree": float(np.median(deg)),
            "max_degree": int(deg.max()), "components": int(nc), "largest_component": float(np.bincount(lab).max() / n)}


def hnsw_audit(X, k=10, M=32, efc=80, efs=64):
    """Directed top-k recall of FAISS HNSW against exact search, with an explicit inner-product metric."""
    try: import faiss
    except ImportError: return None
    X = np.asarray(X, np.float32); X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    ix = faiss.IndexHNSWFlat(X.shape[1], M, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = efc; ix.hnsw.efSearch = efs; ix.add(X)
    J = ix.search(X, k + 1)[1]; I, S = knn(X, k); hit = 0
    for i in range(len(X)):
        cand = [j for j in J[i] if j != i and j >= 0][:k]
        hit += sum(float(X[i] @ X[j]) >= S[i, -1] - 1e-5 for j in cand)   # tie-tolerant
    return {"recall_at_k": hit / (len(X) * k), "k": k, "M": M, "efConstruction": efc, "efSearch": efs}
