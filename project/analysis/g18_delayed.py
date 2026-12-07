import json
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import compare
from g15_proposers import proposer_runs
from g17_validation import DELTA, SEED, SEEDS, diffs, hybrids, latest
from stats import holm, paired_boot

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
FAST = {"qwen3:8b": "qwen3-8b", "ministral-3:14b": "ministral-3-14b", "nemotron-3-nano:4b": "nemotron-3-nano-4b"}
ALL = ["qwen3-8b", "ministral-3-14b", "nemotron-3-nano-4b", "qwen3-14b", "gemma4-26b", "gemma4-12b", "qwen3.5-4b",
       "qwen3.5-9b", "deepseek-r1-8b", "phi4-reasoning-plus"]


def delayed(kind, model, split):
    n = 90 if split == "test" else 180
    for d in sorted(load.RUNS.glob(f"2*_delayed_{kind}_{model}_{split}"), reverse=True):
        if (d / "batch.csv").exists():
            b = load._derive(pd.DataFrame(load._read(d / "batch.csv")))
            if len(b) == n:
                meta = pd.DataFrame(json.loads((d / "batch.json").read_text()))
                return b, meta
    raise SystemExit(f"no complete batch for delayed {kind} {model} {split}")


def describe(name, b, meta):
    src, dec, fill = meta.source_decisions.sum(), meta.delayed_decisions.sum(), meta.filled_decisions.sum()
    return dict(condition=name, runs=len(b), complete=int(b.complete.sum()), source_decisions=int(src),
                delayed_decisions=int(dec), filled=int(fill), matched_share=round(1 - fill / dec, 3) if dec else None,
                stale=int(b.llm_stale.fillna(0).sum()), guard_rejected=int(b.llm_guard_rejected.fillna(0).sum()),
                missed=int(b.n_deadline_missed.fillna(0).sum()), hazard_entries=int(b.hazard_entries.fillna(0).sum()))


def main():
    g = load.gpu()
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    assert len(c0) == 90
    rnd_test, _ = proposer_runs("proposer_random")
    h_val, c0_val = hybrids()
    rnd_val = latest("2*_proposer_random", 180)
    rng = np.random.default_rng(SEED)
    prim, sec, desc = [], [], []

    def add(name, split, ref, cmp_):
        for t in TIERS:
            for met in DELTA:
                sec.append(dict(comparison=name, set=split, tier=t, metric=met,
                                **compare(ref[ref.tier == t], cmp_[cmp_.tier == t], met)))

    for m, mj in FAST.items():
        dv, mv = delayed("random", mj, "val")
        dt, mt = delayed("random", mj, "test")
        assert set(dv.seed) == SEEDS
        desc += [describe(f"delayed random ({m}) test", dt, mt), describe(f"delayed random ({m}) val", dv, mv)]
        x = h_val[h_val.llm_model == m]
        for met, dl in DELTA.items():
            d = diffs(dv, x, met)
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
        ht = g[(g.group == "G3") & (g.variant == mj)]
        add(f"hybrid {m} - delayed random", "test", dt, ht)
        add(f"hybrid {m} - delayed random", "val", dv, x)
        add(f"delayed random ({m}) - random", "test", rnd_test, dt)
        add(f"delayed random ({m}) - random", "val", rnd_val, dv)
        add(f"delayed random ({m}) - C0", "test", c0, dt)
        add(f"delayed random ({m}) - C0", "val", c0_val, dv)
    prim = pd.DataFrame(prim)
    for col in ["p", "p_perm"]:
        prim[col + "_holm"], prim[col + "_reject"] = holm(prim[col].values)

    share = []
    for mj in ALL:
        dc, mc = delayed("c0", mj, "test")
        desc.append(describe(f"delayed C0 ({mj}) test", dc, mc))
        c2 = g[(g.group == "G2") & (g.coordinator == "C2") & (g.variant == mj)]
        add(f"delayed C0 ({mj}) - C0", "test", c0, dc)
        add(f"C2 {mj} - delayed C0", "test", dc, c2)
        for met in DELTA:
            wait, total = diffs(c0, dc, met), diffs(c0, c2, met)
            tot = paired_boot(total)
            w, rest = paired_boot(wait), paired_boot(diffs(dc, c2, met))
            share.append(dict(model=mj, metric=met, wait_mean=wait.mean(), c2_minus_c0=total.mean(),
                              c2_lo=tot["lo"], c2_hi=tot["hi"], c2_ci_excludes_0=bool(tot["lo"] > 0 or tot["hi"] < 0),
                              share_explained=(wait.mean() / total.mean()) if (tot["lo"] > 0 or tot["hi"] < 0) else None,
                              wait_lo=w["lo"], wait_hi=w["hi"], c2_minus_delayed=rest["diff"],
                              c2d_lo=rest["lo"], c2d_hi=rest["hi"]))

    OUT.mkdir(exist_ok=True)
    sec, share, desc = pd.DataFrame(sec), pd.DataFrame(share), pd.DataFrame(desc)
    prim.to_csv(OUT / "g18_primary.csv", index=False)
    sec.to_csv(OUT / "g18_secondary.csv", index=False)
    share.to_csv(OUT / "g18_wait_share.csv", index=False)
    desc.to_csv(OUT / "g18_descriptive.csv", index=False)
    pd.set_option("display.width", 240)
    print(prim.round(4).to_string(index=False))
    print(sec[["comparison", "set", "tier", "metric", "n_pairs", "diff", "lo", "hi"]].round(1).to_string(index=False))
    print(share.round(2).to_string(index=False))
    print(desc.to_string(index=False))


if __name__ == "__main__":
    main()
