import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import compare, key
from pvalue_sensitivity import p_boot, p_perm, SEED
from stats import holm

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = ["T_H", "recovery"]
MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]


def g14_runs():
    state = json.load(open(load.RUNS / "queue_g14" / "state.json"))["done"]
    rows = []
    for job, v in state.items():
        model = next(m for m in MODELS if job == f"G14_{m.replace(':', '-')}_hyb_c1base")
        for x in load._read(v["batch"]):
            x.update(job=job, group="G14", llm_model=x.get("llm_model") or model)
            rows.append(x)
    return load._derive(pd.DataFrame(rows))


def paired(ref, cmp_, metric):
    j = key(ref)[[metric]].join(key(cmp_)[[metric]], lsuffix="_r", rsuffix="_c", how="inner").dropna()
    return (j[f"{metric}_c"] - j[f"{metric}_r"]).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl")
    a = ap.parse_args()
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    h1 = g14_runs()
    h1 = h1[h1.coordinator == "C2"]
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    c1 = c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]
    h0 = g[g.group == "G3"]

    rng = np.random.default_rng(SEED)
    prim = []
    for m in MODELS:
        x = h1[h1.llm_model == m]
        for t in TIERS:
            for met in METRICS:
                r = compare(c1[c1.tier == t], x[x.tier == t], met)
                d = paired(c1[c1.tier == t], x[x.tier == t], met)
                prim.append(dict(model=m, tier=t, metric=met, **r, p_boot100k=p_boot(d, rng), p_perm=p_perm(d, rng)))
    prim = pd.DataFrame(prim)
    for col in ["p", "p_boot100k", "p_perm"]:
        prim[col + "_holm"], prim[col + "_reject"] = holm(prim[col].values)

    sec = []
    for ref_name, ref_all in [("hybrid(C0)", h0), ("C0", c0)]:
        for m in MODELS:
            x = h1[h1.llm_model == m]
            ref = ref_all[ref_all.llm_model == m] if ref_name == "hybrid(C0)" else ref_all
            for t in TIERS:
                for met in METRICS:
                    sec.append(dict(comparison=f"hybrid(C1) - {ref_name}", model=m, tier=t, metric=met,
                                    **compare(ref[ref.tier == t], x[x.tier == t], met)))
    sec = pd.DataFrame(sec)

    cols = ["llm_decisions", "llm_calls", "llm_first_valid", "llm_repaired", "llm_fallbacks", "llm_guard_rejected",
            "llm_cache_hits", "n_deadline_missed", "hazard_entries"]
    desc = []
    for name, df in [("hybrid(C1)", h1), ("hybrid(C0)", h0[h0.llm_model.isin(MODELS)]), ("C1", c1), ("C0", c0)]:
        for m in (MODELS if name.startswith("hybrid") else [None]):
            x = df[df.llm_model == m] if m else df
            for t in TIERS:
                y = x[x.tier == t]
                s = y[[k for k in cols if k in y]].apply(pd.to_numeric, errors="coerce")
                row = dict(condition=name, model=m or "", tier=t, n=len(y), complete=y.complete.mean(),
                           missed_per_run=s.n_deadline_missed.mean(), hazard_entries_per_run=s.hazard_entries.mean())
                if name.startswith("hybrid"):
                    tot = s.sum()
                    row.update(decisions=tot.llm_decisions, first_valid_pct=100 * tot.llm_first_valid / tot.llm_decisions,
                               fallback_pct=100 * tot.llm_fallbacks / tot.llm_decisions,
                               guard_rejected_pct=100 * tot.llm_guard_rejected / tot.llm_decisions,
                               cache_pct=100 * tot.llm_cache_hits / tot.llm_calls)
                desc.append(row)
    desc = pd.DataFrame(desc)

    OUT.mkdir(exist_ok=True)
    prim.to_csv(OUT / "g14_primary.csv", index=False)
    sec.to_csv(OUT / "g14_secondary.csv", index=False)
    desc.to_csv(OUT / "g14_descriptive.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"G14 runs: {len(h1)} ({h1.groupby('llm_model').size().to_dict()})")
    print("\n(1) hybrid(C1) - C1, Holm within 18\n",
          prim[["model", "tier", "metric", "n", "diff", "lo", "hi", "p", "p_holm", "p_reject", "p_boot100k_reject",
                "p_perm_reject"]].round(3).to_string(index=False))
    print("\n(2) secondary\n", sec[["comparison", "model", "tier", "metric", "n", "diff", "lo", "hi"]].round(1)
          .to_string(index=False))
    print("\n(3) descriptive\n", desc.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
