import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import key
from stats import holm

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = ["T_H", "recovery"]
B = 100_000
SEED = 20261015


def paired(ref, cmp_, metric):
    j = key(ref)[[metric]].join(key(cmp_)[[metric]], lsuffix="_r", rsuffix="_c", how="inner").dropna()
    return (j[f"{metric}_c"] - j[f"{metric}_r"]).values


def p_boot(d, rng):
    n = len(d)
    m = np.empty(B)
    for s in range(0, B, 10_000):
        idx = rng.integers(0, n, size=(min(10_000, B - s), n))
        m[s:s + len(idx)] = d[idx].mean(axis=1)
    if np.all(d == 0):
        return 1.0
    k = min((m <= 0).sum(), (m >= 0).sum())
    return min(1.0, 2 * max(k, 1) / B)


def p_perm(d, rng):
    if np.all(d == 0):
        return 1.0
    obs = abs(d.mean())
    hits = 0
    for s in range(0, B, 10_000):
        signs = rng.choice((-1.0, 1.0), size=(min(10_000, B - s), len(d)))
        hits += (np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum()
    return (hits + 1) / (B + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl")
    a = ap.parse_args()
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    c1 = c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]
    cond = {"C2": g[(g.group == "G2") & (g.coordinator == "C2")], "hybrid": g[g.group == "G3"],
            "no-delay": g[g.group == "G4"]}
    models = sorted(cond["C2"].llm_model.unique())
    fams = [("C2 - C0", "C2", c0), ("hybrid - C0", "hybrid", c0), ("no-delay - C0", "no-delay", c0),
            ("hybrid - C1", "hybrid", c1)]
    rng = np.random.default_rng(SEED)
    rows = []
    for fam, cname, ref in fams:
        for m in models:
            x = cond[cname][cond[cname].llm_model == m]
            for t in TIERS:
                for met in METRICS:
                    d = paired(ref[ref.tier == t], x[x.tier == t], met)
                    rows.append(dict(family=fam, model=m, tier=t, metric=met, n=len(d), diff=d.mean(),
                                     p_boot100k=p_boot(d, rng), p_perm=p_perm(d, rng)))
    for t in TIERS:
        for met in METRICS:
            d = paired(c0[c0.tier == t], c1[c1.tier == t], met)
            rows.append(dict(family="C1 - C0", model="C1 (auction)", tier=t, metric=met, n=len(d), diff=d.mean(),
                             p_boot100k=p_boot(d, rng), p_perm=p_perm(d, rng)))
    s = pd.DataFrame(rows)
    for col in ["p_boot100k", "p_perm"]:
        for fam, idx in s.groupby("family").groups.items():
            adj, rej = holm(s.loc[idx, col].values)
            s.loc[idx, col + "_holm"] = adj
            s.loc[idx, col + "_reject"] = rej
    prim = pd.read_csv(OUT / "primary.csv")[["family", "model", "tier", "metric", "p", "p_holm", "reject"]]
    s = s.merge(prim, on=["family", "model", "tier", "metric"], how="left")
    s.to_csv(OUT / "pvalue_sensitivity.csv", index=False)
    summ = s.groupby("family").agg(hypotheses=("reject", "size"), reject_5k=("reject", "sum"),
                                   reject_boot100k=("p_boot100k_reject", "sum"), reject_perm=("p_perm_reject", "sum"))
    print(summ.to_string())
    flips = s[(s.reject != s.p_boot100k_reject) | (s.reject != s.p_perm_reject)]
    print("decisions that differ from the primary analysis:")
    print(flips[["family", "model", "tier", "metric", "diff", "p", "p_holm", "p_boot100k_holm", "p_perm_holm", "reject",
                 "p_boot100k_reject", "p_perm_reject"]].round(4).to_string())


if __name__ == "__main__":
    main()
