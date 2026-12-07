from pathlib import Path

import numpy as np
import pandas as pd

import load
from stats import holm, paired_boot, wilson

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = {"T_H": "completion time T_H (s)", "recovery": "recovery time (s)"}
SECONDARY = ["n_deadline_missed", "total_path_m", "traffic_wait_s", "hazard_entries", "robot_robot_collisions"]


def key(df):
    return df.set_index(["tier", "seed"])


def compare(ref, cmp, metric):
    j = key(ref)[[metric]].join(key(cmp)[[metric]], lsuffix="_ref", rsuffix="_cmp", how="inner")
    both = j.dropna()
    r = paired_boot((both[f"{metric}_cmp"] - both[f"{metric}_ref"]).values)
    r.update(n_pairs=len(j), n_undefined=len(j) - len(both), mean_ref=both[f"{metric}_ref"].mean(),
             mean_cmp=both[f"{metric}_cmp"].mean())
    return r


def main():
    OUT.mkdir(exist_ok=True)
    g, c = load.gpu(), load.cpu()
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    c1 = c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]
    cond = {"C2": g[(g.group == "G2") & (g.coordinator == "C2")],
            "hybrid": g[g.group == "G3"], "no-delay": g[g.group == "G4"]}
    models = sorted(cond["C2"].llm_model.unique())

    rows = []
    fams = [("C2 - C0", "C2", c0), ("hybrid - C0", "hybrid", c0), ("no-delay - C0", "no-delay", c0),
            ("hybrid - C1", "hybrid", c1)]
    for fam, cname, ref in fams:
        for m in models:
            x = cond[cname][cond[cname].llm_model == m]
            for t in TIERS:
                for met in METRICS:
                    r = compare(ref[ref.tier == t], x[x.tier == t], met)
                    rows.append(dict(family=fam, model=m, tier=t, metric=met, **r))
    for t in TIERS:
        for met in METRICS:
            r = compare(c0[c0.tier == t], c1[c1.tier == t], met)
            rows.append(dict(family="C1 - C0", model="C1 (auction)", tier=t, metric=met, **r))
    prim = pd.DataFrame(rows)
    prim["p_holm"], prim["reject"] = np.nan, False
    for fam, idx in prim.groupby("family").groups.items():
        adj, rej = holm(prim.loc[idx, "p"].values)
        prim.loc[idx, "p_holm"], prim.loc[idx, "reject"] = adj, rej
    prim.to_csv(OUT / "primary.csv", index=False)

    allc = [("C0", "C0", c0), ("C1", "C1 (auction)", c1)] + [(k, m, v[v.llm_model == m]) for k, v in cond.items()
                                                             for m in models]
    desc = []
    for cname, m, x in allc:
        for t in TIERS:
            y = x[x.tier == t]
            k, n = int(y.complete.sum()), len(y)
            lo, hi = wilson(k, n)
            d = dict(condition=cname, model=m, tier=t, n=n, completed=k, completion=k / n, completion_lo=lo,
                     completion_hi=hi, T_H=y.T_H.mean(), makespan_cond=y.makespan.mean(),
                     recovery=y.recovery.mean(), recovery_undefined=int(y.recovery.isna().sum()))
            for s in SECONDARY:
                d[s] = y[s].mean()
            desc.append(d)
    pd.DataFrame(desc).to_csv(OUT / "descriptive.csv", index=False)

    sec = []
    for cname, m, x in allc[1:]:
        for t in TIERS:
            for s in SECONDARY + ["makespan"]:
                r = compare(c0[c0.tier == t], x[x.tier == t], s)
                sec.append(dict(condition=cname, model=m, tier=t, metric=s, **r))
    pd.DataFrame(sec).to_csv(OUT / "secondary_vs_c0.csv", index=False)

    llm = []
    for cname, v in cond.items():
        for m in models:
            y = v[v.llm_model == m]
            dec, calls = y.llm_decisions.sum(), y.llm_calls.sum()
            row = dict(condition=cname, model=m, runs=len(y), decisions=int(dec), calls=int(calls))
            for f in ["llm_first_valid", "llm_repaired", "llm_fallbacks", "llm_deadline_exceeded",
                      "llm_budget_exceeded", "llm_stale", "llm_guard_rejected"]:
                k = int(y[f].sum())
                row[f.replace("llm_", "")] = k
                row[f.replace("llm_", "") + "_share"] = k / dec if dec else np.nan
            row["fallback_lo"], row["fallback_hi"] = wilson(row["fallbacks"], dec)
            row["latency_mean_s"] = y.llm_latency_total_s.sum() / calls if calls else np.nan
            row["cache_hits"] = int(y.llm_cache_hits.sum())
            llm.append(row)
    pd.DataFrame(llm).to_csv(OUT / "llm_decisions.csv", index=False)

    sp = []
    g5 = g[g.group == "G5"]
    for m in sorted(g5.llm_model.unique()):
        for k in [1, 2, 5, 10]:
            x = cond["C2"][cond["C2"].llm_model == m] if k == 1 else g5[(g5.llm_model == m) & (g5.k == k)]
            for t in TIERS:
                y = x[x.tier == t]
                dec = y.llm_decisions.sum()
                lat_raw = x.llm_latency_total_s.sum() / x.llm_calls.sum()
                for met in METRICS:
                    r = compare(c0[c0.tier == t], y, met)
                    sp.append(dict(model=m, k=k, tier=t, metric=met, fallback_share=y.llm_fallbacks.sum() / dec,
                                   timeout_share=y.llm_deadline_exceeded.sum() / dec,
                                   latency_raw_s=lat_raw, latency_charged_s=lat_raw / k, **r))
    pd.DataFrame(sp).to_csv(OUT / "speedup.csv", index=False)

    tw = []
    for s in ["generator", "fixed", "stress_gen", "stress_fixed"]:
        base = c[(c.set == s) & (c.coordinator == "rule") & (c.p == 0)]
        for t in TIERS:
            b = base[base.tier == t]
            if b.empty:
                continue
            cells = {cn: b[b.condition == cn].set_index("seed") for cn in ["full", "spare", "rescuer", "rescuer_spare"]}
            for met in ["T_H", "complete", "recovery", "n_deadline_missed"]:
                v = {cn: cells[cn][met].astype(float) for cn in cells}
                full, ns, nr, nb = v["full"], v["spare"], v["rescuer"], v["rescuer_spare"]
                eff = {"no spare - full": ns - full, "no rescuer - full": nr - full,
                       "neither - full": nb - full, "interaction": (nb - nr) - (ns - full)}
                for name, d in eff.items():
                    r = paired_boot(d.dropna().values)
                    tw.append(dict(set=s, tier=t, metric=met, effect=name, mean_full=full.mean(),
                                   mean_no_spare=ns.mean(), mean_no_rescuer=nr.mean(), mean_neither=nb.mean(), **r))
    pd.DataFrame(tw).to_csv(OUT / "spare_rescuer_2x2.csv", index=False)

    g12 = []
    for m in sorted(g[g.group == "G12"].llm_model.unique()):
        cells = {("v4", "off"): g[(g.job == f"G12_{m.replace(':', '-')}_v4")],
                 ("v4", "on"): cond["hybrid"][cond["hybrid"].llm_model == m],
                 ("v5", "off"): g[(g.job == f"G12_{m.replace(':', '-')}_v5")],
                 ("v5", "on"): g[(g.job == f"G12_{m.replace(':', '-')}_v5_guard")]}
        assert all(len(v) == 90 for v in cells.values()), m
        for t in TIERS:
            ref = c0[c0.tier == t]
            ct = {k: key(v[v.tier == t]) for k, v in cells.items()}
            for met in METRICS:
                for (pv, gd), v in ct.items():
                    r = compare(ref, v.reset_index(), met)
                    dec = v.llm_decisions.sum()
                    g12.append(dict(model=m, tier=t, metric=met, effect=f"{pv} guard {gd} - C0", completed=int(v.complete.sum()),
                                    guard_rejected_share=v.llm_guard_rejected.sum() / dec if dec else np.nan, **r))
                d = {k: v[met] for k, v in ct.items()}
                eff = {"guard (v4)": d[("v4", "on")] - d[("v4", "off")], "guard (v5)": d[("v5", "on")] - d[("v5", "off")],
                       "information (no guard)": d[("v5", "off")] - d[("v4", "off")],
                       "information (guard)": d[("v5", "on")] - d[("v4", "on")],
                       "interaction": (d[("v5", "on")] - d[("v5", "off")]) - (d[("v4", "on")] - d[("v4", "off")])}
                for name, x in eff.items():
                    g12.append(dict(model=m, tier=t, metric=met, effect=name, **paired_boot(x.dropna().values)))
    pd.DataFrame(g12).to_csv(OUT / "g12_guard.csv", index=False)

    summary(prim, pd.DataFrame(desc), pd.DataFrame(llm), pd.DataFrame(sp), pd.DataFrame(tw), g)


def fmt(r):
    star = "*" if r.reject else ""
    return f"{r['diff']:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]{star}"


def summary(prim, desc, llm, sp, tw, g):
    L = ["# Main analysis summary (written by analyze_main.py)", "",
         "Bootstrap 5000 resamples, seed 20261015. "
         "Cell: mean paired difference [95% CI], * = significant after Holm correction (alpha 0.05 within the family). "
         "Negative = the compared condition is faster.", ""]
    for fam in ["C1 - C0", "C2 - C0", "hybrid - C0", "no-delay - C0", "hybrid - C1"]:
        f = prim[prim.family == fam]
        L += [f"## {fam}  (significant: {int(f.reject.sum())}/{len(f)})", ""]
        for met in METRICS:
            L += [f"**{METRICS[met]}**", "", "| model | easy | medium | hard |", "|---|---|---|---|"]
            for m in f.model.unique():
                cells = [fmt(f[(f.model == m) & (f.tier == t) & (f.metric == met)].iloc[0]) for t in TIERS]
                L.append(f"| {m} | " + " | ".join(cells) + " |")
            und = int(f[f.metric == met].n_undefined.sum())
            if und:
                L.append(f"\n(undefined pairs: {und})")
            L.append("")
    L += ["## Completion (completed / runs)", "", "| condition | model | easy | medium | hard |", "|---|---|---|---|---|"]
    for (cn, m), d in desc.groupby(["condition", "model"], sort=False):
        L.append(f"| {cn} | {m} | " + " | ".join(f"{int(d[d.tier == t].completed.iloc[0])}/{int(d[d.tier == t].n.iloc[0])}"
                                                   for t in TIERS) + " |")
    L += ["", "## LLM decisions (all tiers)", "",
          "| condition | model | decisions | calls | valid first % | fallback (C0) % | time limit % | budget % | guard rejected % | mean call s |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in llm.iterrows():
        L.append(f"| {r.condition} | {r.model} | {r.decisions} | {r.calls} | {100*r.first_valid_share:.0f} | "
                 f"{100*r.fallbacks_share:.0f} | {100*r.deadline_exceeded_share:.0f} | {100*r.budget_exceeded_share:.0f} | "
                 f"{100*r.guard_rejected_share:.0f} | {r.latency_mean_s:.1f} |")
    L += ["", "## Speed-up: C2 − C0, T_H (s), per tier; k = 1, main runs", "",
          "| model | tier | k=1 | k=2 | k=5 | k=10 | fallback % (k=1→10) |", "|---|---|---|---|---|---|---|"]
    s = sp[sp.metric == "T_H"]
    for (m, t), d in s.groupby(["model", "tier"]):
        d = d.set_index("k")
        L.append(f"| {m} | {t} | " + " | ".join(f"{d.loc[k, 'diff']:+.1f}" for k in [1, 2, 5, 10]) +
                 f" | {100*d.loc[1,'fallback_share']:.0f}→{100*d.loc[10,'fallback_share']:.0f} |")
    L += ["", "## 2×2 spare × rescuer (C0), effect [95% CI]", "",
          "| set | tier | outcome | no spare | no rescuer | neither | interaction |", "|---|---|---|---|---|---|---|"]
    for (s_, t, met), d in tw.groupby(["set", "tier", "metric"], sort=False):
        d = d.set_index("effect")
        cells = [f"{d.loc[e,'diff']:+.2f} [{d.loc[e,'lo']:+.2f}, {d.loc[e,'hi']:+.2f}]"
                 for e in ["no spare - full", "no rescuer - full", "neither - full", "interaction"]]
        L.append(f"| {s_} | {t} | {met} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
