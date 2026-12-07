import numpy as np

B = 5000
SEED = 20261015


def paired_boot(d, b=B, seed=SEED):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return dict(n=0, diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(b, n))
    m = d[idx].mean(axis=1)
    if np.all(d == 0):
        p = 1.0
    else:
        k = min((m <= 0).sum(), (m >= 0).sum())
        p = min(1.0, 2 * max(k, 1) / b)
    return dict(n=n, diff=d.mean(), lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5), p=p)


def holm(p, alpha=0.05):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj, adj <= alpha


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
