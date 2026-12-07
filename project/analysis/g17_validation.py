import json
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import compare, key
from stats import holm

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]
DELTA = {"T_H": 5.0, "recovery": 10.0}
SEED = 20261116
SEEDS = set(range(530, 590))


def batch(path):
    return load._derive(pd.DataFrame(load._read(path)))


def hybrids():
    state = json.load(open(load.RUNS / "queue_g17" / "state.json"))["done"]
    h, c0 = [], None
    for job, v in state.items():
        m = next(x for x in MODELS if job == f"G17_{x.replace(':', '-')}_hyb_val")
        b = batch(v["batch"])
        if (b.coordinator == "C0").any():
            c0 = b[b.coordinator == "C0"]
        b = b[b.coordinator == "C2"].copy()
        b["llm_model"] = m
        h.append(b)
    return pd.concat(h), c0


def latest(glob, n, coordinator=None):
    for d in sorted(load.RUNS.glob(glob), reverse=True):
        if not (d / "batch.csv").exists():
            continue
        b = batch(d / "batch.csv")
        if coordinator is not None:
            b = b[b.coordinator == coordinator]
        if len(b) == n and set(b.seed.astype(int)) == SEEDS:
            return b
    raise SystemExit(f"no complete validation batch for {glob} {coordinator}")


def diffs(ref, cmp_, metric):
    j = key(ref)[[metric]].join(key(cmp_)[[metric]], lsuffix="_r", rsuffix="_c", how="inner").dropna()
    return (j[f"{metric}_c"] - j[f"{metric}_r"]).values


def main():
    h, c0 = hybrids()
    rnd = latest("2*_proposer_random", 180)
    loc = latest("2*_proposer_local", 180)
    c1s = latest("2*_exhaustive_c1star", 180, "exhaustive")
    c1 = latest("2*_exhaustive_c1star", 180, "auction")
    assert len(c0) == 180 and h.groupby("llm_model").size().eq(180).all(), h.groupby("llm_model").size()

    rng = np.random.default_rng(SEED)
    prim = []
    for m in MODELS:
        x = h[h.llm_model == m]
        for met, dl in DELTA.items():
            d = diffs(rnd, x, met)
            n = len(d)
            boot = d[rng.integers(0, n, size=(10_000, n))].mean(axis=1)
            p = max((boot <= -dl).mean(), 1e-4)
            z = d + dl
            flips = rng.choice([-1.0, 1.0], size=(100_000, n))
            p_perm = max(((flips * z).mean(axis=1) >= z.mean()).mean(), 1e-5)
            prim.append(dict(model=m, metric=met, delta=dl, n=n, diff=d.mean(), lo90=np.percentile(boot, 5),
                             hi90=np.percentile(boot, 95), p=p, p_perm=p_perm,
                             lo95=np.percentile(boot, 2.5), hi95=np.percentile(boot, 97.5),
                             p_two_sided=min(1.0, 2 * max(min((boot <= 0).mean(), (boot >= 0).mean()), 1e-4))))
    prim = pd.DataFrame(prim)
    for col in ["p", "p_perm"]:
        prim[col + "_holm"], prim[col + "_reject"] = holm(prim[col].values)

    sec = []
    def add(name, ref, cmp_, tiers=TIERS):
        for t in tiers:
            for met in DELTA:
                sec.append(dict(comparison=name, tier=t, metric=met, **compare(ref[ref.tier == t], cmp_[cmp_.tier == t], met)))
    for m in MODELS:
        x = h[h.llm_model == m]
        add(f"hybrid {m} - random + guard", rnd, x)
        add(f"hybrid {m} - C0", c0, x)
        add(f"local search + guard - hybrid {m}", x, loc)
    add("random + guard - C0", c0, rnd)
    add("local search + guard - C0", c0, loc)
    add("C1 - C0", c0, c1)
    add("C1* - C1", c1, c1s)
    sec = pd.DataFrame(sec)
    OUT.mkdir(exist_ok=True)
    prim.to_csv(OUT / "g17_primary.csv", index=False)
    sec.to_csv(OUT / "g17_secondary.csv", index=False)
    pd.set_option("display.width", 220)
    print(prim.round(4).to_string(index=False))
    print(sec[["comparison", "tier", "metric", "n", "diff", "lo", "hi"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
