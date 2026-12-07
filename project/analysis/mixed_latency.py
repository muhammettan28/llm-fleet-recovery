from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

import load

OUT = Path(__file__).resolve().parent / "out"
g = load.gpu()
c0 = g[(g.group == "G2") & (g.coordinator == "C0")].set_index(["tier", "seed"]).T_H
rows = []
for (grp, m, k), y in g[g.group.isin(["G2", "G5"]) & (g.coordinator == "C2")].groupby(
        ["group", "llm_model", g.k.fillna(1)]):
    lat = y.llm_latency_total_s.sum() / y.llm_calls.sum() / k
    d = y.set_index(["tier", "seed"]).T_H - c0
    for (t, s), v in d.items():
        rows.append(dict(model=m, k=k, tier=t, seed=s, L=lat, d=v))
df = pd.DataFrame(rows)
df["L_between"] = df.groupby("model").L.transform("mean")
df["L_within"] = df.L - df.L_between
res = []
for name, f in [("pooled slope", "d ~ L + C(tier)"), ("within / between", "d ~ L_within + L_between + C(tier)")]:
    fit = smf.mixedlm(f, df, groups=df["model"]).fit(reml=True)
    res.append(f"== {name}: {f}, random intercept per model, n = {len(df)}, models = {df.model.nunique()}\n{fit.summary()}")
import numpy as np

df["scen"] = df.tier + "_" + df.seed.astype(str)
df["one"] = 1
for name, f in [("pooled slope", "d ~ L + C(tier)"), ("within / between", "d ~ L_within + L_between + C(tier)")]:
    fit = smf.mixedlm(f, df, groups=df["one"], vc_formula={"model": "0 + C(model)", "scen": "0 + C(scen)"}).fit(reml=True)
    res.append(f"== sensitivity (a), {name}: crossed random intercepts model + scenario, n = {len(df)}\n{fit.summary()}")
rng = np.random.default_rng(20261015)
scen = df.scen.unique()
by = {k: v for k, v in df.groupby("scen")}
bs = {"L": [], "L_within": [], "L_between": []}
for _ in range(1000):
    pick = rng.choice(scen, size=len(scen), replace=True)
    b = pd.concat([by[x].assign(scen=f"{x}#{i}") for i, x in enumerate(pick)], ignore_index=True)
    bs["L"].append(smf.mixedlm("d ~ L + C(tier)", b, groups=b["model"]).fit(reml=True).params["L"])
    f2 = smf.mixedlm("d ~ L_within + L_between + C(tier)", b, groups=b["model"]).fit(reml=True).params
    bs["L_within"].append(f2["L_within"])
    bs["L_between"].append(f2["L_between"])
res.append("== sensitivity (b): cluster bootstrap over the 90 scenarios, 1000 resamples, 95% percentile interval\n" +
           "\n".join(f"{k}: [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" for k, v in bs.items()))
for excl in (["phi4-reasoning:plus"], ["phi4-reasoning:plus", "deepseek-r1:8b"]):
    d2 = df[~df.model.isin(excl)].copy()
    d2["L_between"] = d2.groupby("model").L.transform("mean")
    d2["L_within"] = d2.L - d2.L_between
    for name, f in [("pooled slope", "d ~ L + C(tier)"), ("within / between", "d ~ L_within + L_between + C(tier)")]:
        fit = smf.mixedlm(f, d2, groups=d2["model"]).fit(reml=True)
        res.append(f"== sensitivity (c), without {', '.join(excl)}, {name}: n = {len(d2)}, "
                   f"models = {d2.model.nunique()}\n{fit.summary()}")
(OUT / "mixed_latency.txt").write_text("\n\n".join(res))
print("\n\n".join(res))
