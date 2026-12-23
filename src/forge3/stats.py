import numpy as np
from scipy.stats import beta


def boot_ci(x, B=10000, seed=0, groups=None):
    """Percentile bootstrap of the mean; with ``groups`` whole clusters are resampled."""
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    if len(x) == 0: return (np.nan,) * 3
    if groups is None: s, c = x, np.ones(len(x))
    else:
        _, g = np.unique(groups, return_inverse=True); s, c = np.bincount(g, x), np.bincount(g).astype(float)
    m = np.empty(B)
    for a in range(0, B, 1000):
        i = r.integers(0, len(s), (min(1000, B - a), len(s))); m[a:a + len(i)] = s[i].sum(1) / c[i].sum(1)
    return float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def sign_flip_p(d, B=20000, seed=0):
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0: return 1.0
    r = np.random.default_rng(seed); obs = abs(d.sum()); c = 0
    for a in range(0, B, 1000): c += int((np.abs(r.choice([-1., 1.], (1000, len(d))) @ d) >= obs - 1e-12).sum())
    return (c + 1) / (B + 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); a = np.empty(m); a[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); return a


def cp_upper(k, n, delta=.1):
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))
