import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import compare, key
from stats import paired_boot

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
PRIMARY = ["T_H", "recovery"]


def jobname(m):
    return m.replace(":", "-")


def models(g, grp):
    return sorted(m for m in g[g.group == grp].llm_model.dropna().unique() if m)


def llm_stats(x):
    dec = x.llm_decisions.sum()
    return dict(runs=len(x), decisions_per_run=dec / len(x), first_valid=x.llm_first_valid.sum() / dec,
                repaired=x.llm_repaired.sum() / dec, fallback=x.llm_fallbacks.sum() / dec,
                guard_rejected=x.llm_guard_rejected.sum() / dec, reassignments_per_run=x.n_reassignments.mean(),
                complete=x.complete.mean())


def paired_rows(ref, cmp_, metrics, **tag):
    rows = []
    for t in TIERS:
        a, b = ref[ref.tier == t], cmp_[cmp_.tier == t]
        if a.empty or b.empty:
            continue
        for met in metrics:
            r = compare(a, b, met) if met != "complete" else compare(a.assign(complete=a.complete.astype(float)),
                                                                     b.assign(complete=b.complete.astype(float)), met)
            rows.append(dict(tag, tier=t, metric=met, **r))
    return rows


def robust_llm(g):
    c2 = g[(g.group == "G2") & (g.coordinator == "C2")]
    hyb = g[g.group == "G3"]
    rows, stats = [], []
    blocks = [("G7", "no repair round", "norepair", c2), ("G8", "no hysteresis", "nohyst", hyb),
              ("G10", "paraphrased prompt", "paraphrase", c2)]
    for grp, name, suffix, base in blocks:
        for m in models(g, grp):
            x = g[g.job == f"{grp}_{jobname(m)}_{suffix}"]
            b = base[base.llm_model == m]
            assert len(x) == 90 and len(b) == 90, (grp, m, len(x), len(b))
            rows += paired_rows(b, x, PRIMARY + ["n_deadline_missed"], group=grp, condition=name, model=m)
            stats += [dict(group=grp, condition=name, model=m, cell="reference", **llm_stats(b)),
                      dict(group=grp, condition=name, model=m, cell="condition", **llm_stats(x))]
    for m in models(g, "G9"):
        b = c2[c2.llm_model == m]
        reps = [g[g.job == f"G9_{jobname(m)}_T0.7_r{i}"] for i in (1, 2, 3)]
        assert all(len(r) == 90 for r in reps), m
        for i, r in enumerate(reps, 1):
            rows += paired_rows(b, r, PRIMARY, group="G9", condition=f"temperature 0.7, repetition {i}", model=m)
            stats.append(dict(group="G9", condition=f"temperature 0.7, repetition {i}", model=m, cell="condition",
                              **llm_stats(r)))
        stats.append(dict(group="G9", condition="temperature 0.7", model=m, cell="reference", **llm_stats(b)))
        mean_rep = pd.concat([key(r)[PRIMARY] for r in reps]).groupby(level=[0, 1]).mean().reset_index()
        rows += paired_rows(b, mean_rep, PRIMARY, group="G9", condition="temperature 0.7, mean of 3", model=m)
        th = pd.concat([key(r)["T_H"].rename(i) for i, r in enumerate(reps)], axis=1)
        for t in TIERS:
            s = th.loc[t]
            rows.append(dict(group="G9", condition="temperature 0.7, spread", model=m, tier=t, metric="T_H",
                             sd_between_reps=s.std(axis=1, ddof=1).mean(),
                             identical_share=(s.nunique(axis=1) == 1).mean(),
                             range_between_reps=(s.max(axis=1) - s.min(axis=1)).mean()))
    pd.DataFrame(rows).to_csv(OUT / "robust_llm.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "robust_llm_decisions.csv", index=False)


def robust_sets(g, c):
    rows = []
    refs = {}
    for s in ["fixed", "stress_gen", "stress_fixed"]:
        refs[s] = {"C0": c[(c.set == s) & (c.coordinator == "rule") & (c.condition == "full") & (c.p == 0)],
                   "C1": c[(c.set == s) & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]}
        rows += paired_rows(refs[s]["C0"], refs[s]["C1"], PRIMARY + ["complete"], set=s, model="C1 (auction)",
                            coordinator="C1", reference="C0")
    jobs = []
    for m in models(g, "G11"):
        jobs += [("fixed", m, "C2", f"G11_{jobname(m)}_c2"), ("fixed", m, "hybrid", f"G11_{jobname(m)}_hyb")]
    for m in models(g, "G13"):
        for pre, s in [("gen", "stress_gen"), ("fixed", "stress_fixed")]:
            jobs += [(s, m, "C2", f"G13_{pre}_{jobname(m)}_c2"), (s, m, "hybrid", f"G13_{pre}_{jobname(m)}_hyb")]
    for s, m, kind, job in jobs:
        x = g[(g.job == job) & (g.coordinator == "C2")]
        assert len(x) in (60, 90), (job, len(x))
        for ref in ["C0", "C1"]:
            if kind == "C2" and ref == "C1":
                continue
            rows += paired_rows(refs[s][ref], x, PRIMARY + ["complete"], set=s, model=m, coordinator=kind,
                                reference=ref)
    pd.DataFrame(rows).to_csv(OUT / "robust_sets.csv", index=False)


OBJ_METRICS = ["hazard_entries", "hazard_deaths", "direct_routes", "complete", "T_H", "n_deadline_missed"]


def objective_risk(g, c):
    rows, cells = [], []
    c2, hyb = g[(g.group == "G2") & (g.coordinator == "C2")], g[g.group == "G3"]
    for m in models(g, "G6"):
        for kind, base in [("c2", c2), ("hyb", hyb)]:
            cell = {("safe", 0.0): base[base.llm_model == m]}
            for order in ["safe", "eff"]:
                for p, ptag in [(0.0, "p0"), (0.3, "p0.3")]:
                    if (order, p) == ("safe", 0.0):
                        continue
                    cell[(order, p)] = g[(g.job == f"G6_{jobname(m)}_{order}_{ptag}_{kind}") & (g.coordinator == "C2")]
            for (order, p), x in cell.items():
                assert len(x) == 90, (m, kind, order, p, len(x))
                x = x.assign(complete=x.complete.astype(float))
                cells.append(dict(model=m, coordinator="C2" if kind == "c2" else "hybrid", order=order, hazard_p=p,
                                  **{k: x[k].astype(float).mean() for k in OBJ_METRICS}))
            for p in (0.0, 0.3):
                a = cell[("safe", p)].assign(complete=cell[("safe", p)].complete.astype(float))
                b = cell[("eff", p)].assign(complete=cell[("eff", p)].complete.astype(float))
                for met in OBJ_METRICS:
                    j = key(a)[[met]].astype(float).join(key(b)[[met]].astype(float), lsuffix="_s", rsuffix="_e")
                    rows.append(dict(model=m, coordinator="C2" if kind == "c2" else "hybrid", hazard_p=p,
                                     effect="efficiency first - safety first", metric=met,
                                     **paired_boot((j[f"{met}_e"] - j[f"{met}_s"]).values)))
    for coord, cond in [("rule", "full"), ("rule_fast", "full_fast")]:
        for p in (0.0, 0.3):
            x = c[(c.set == "generator") & (c.coordinator == coord) & (c.condition == cond) & (c.p == p)]
            x = x.assign(complete=x.complete.astype(float))
            cells.append(dict(model="C0" if coord == "rule" else "C0, fast routes", coordinator="rule-based",
                              order="safe" if coord == "rule" else "eff", hazard_p=p,
                              **{k: x[k].astype(float).mean() for k in OBJ_METRICS}))
    pd.DataFrame(cells).to_csv(OUT / "objective_risk_cells.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "objective_risk.csv", index=False)


def repeated_rounds(g, c):
    def per_scenario(x):
        x = x.assign(round=x.run.str.extract(r"_r(\d)")[0].astype(int))
        agg = x.groupby(["tier", "seed"]).agg(done=("n_done", "sum"), tasks=("n_tasks", "sum"),
                                              lost=("hazard_deaths", "sum"), time=("T_H", "sum"),
                                              rounds=("round", "nunique"))
        assert (agg.rounds == 3).all()
        return agg
    cells = {}
    for job in sorted(g[g.group == "G6R"].job.unique()):
        x = g[g.job == job]
        m = x.llm_model.iloc[0]
        order = "eff" if job.endswith("_eff") else "safe"
        cells[(m, order)] = per_scenario(x)
    rr = c[c.set.str.startswith("repeated")]
    for coord in ["rule_safe", "rule_fast"]:
        x = rr[rr.coordinator == coord]
        cells[("C0 " + coord.split("_")[1] + " routes", "safe" if coord == "rule_safe" else "eff")] = per_scenario(x)
    rows = []
    for (m, order), a in cells.items():
        rows.append(dict(model=m, order=order, kind="mean", done_share=(a.done / a.tasks).mean(),
                         lost_per_scenario=a.lost.mean(), scenarios_with_loss=(a.lost > 0).mean(),
                         time_s=a.time.mean()))
    for m in sorted({m for m, _ in cells if not m.startswith("C0")}):
        a, b = cells[(m, "safe")], cells[(m, "eff")]
        for met in ["lost", "done", "time"]:
            rows.append(dict(model=m, kind="efficiency first - safety first", metric=met,
                             **paired_boot((b[met] - a[met]).values)))
    pd.DataFrame(rows).to_csv(OUT / "repeated_rounds.csv", index=False)


ABL = ["traffic", "corner", "bridge_mutex", "deadlock", "evacuation", "idle_yield", "ambulance", "keep_out", "ring"]


def rule_ablations(c):
    rows = []
    for s in ["generator", "fixed", "stress_gen", "stress_fixed"]:
        base = c[(c.set == s) & (c.p == 0)]
        full = base[(base.coordinator == "rule") & (base.condition == "full")]
        for a in ABL:
            x = base[(base.coordinator == "rule") & (base.condition == a)]
            rows += summary_rows(full, x, set=s, ablation=a, hazard_p=0.0)
        for p in (0.0, 0.3):
            b2 = c[(c.set == s) & (c.p == p) & (c.coordinator == "rule_fast")]
            if b2.empty:
                continue
            rows += summary_rows(b2[b2.condition == "full_fast"], b2[b2.condition == "hazard_budget"], set=s,
                                 ablation="hazard_budget", hazard_p=p)
    pd.DataFrame(rows).to_csv(OUT / "rule_ablations.csv", index=False)


def summary_rows(full, x, **tag):
    rows = []
    for t in TIERS + ["all"]:
        a, b = (full, x) if t == "all" else (full[full.tier == t], x[x.tier == t])
        if a.empty:
            continue
        assert len(a) == len(b) and len(a) in (30, 60, 90), (tag, t, len(a), len(b))
        ja, jb = key(a), key(b)
        row = dict(tag, tier=t, complete_full=ja.complete.mean(), complete_abl=jb.complete.mean(),
                   collisions_full=ja.robot_robot_collisions.mean(), collisions_abl=jb.robot_robot_collisions.mean(),
                   stuck_abl=(jb.traffic_stuck > 0).mean(), hazard_deaths_full=ja.hazard_deaths.astype(float).mean(),
                   hazard_deaths_abl=jb.hazard_deaths.astype(float).mean(),
                   hazard_entries_full=ja.hazard_entries.mean(), hazard_entries_abl=jb.hazard_entries.mean())
        for met in ["T_H", "recovery"]:
            r = paired_boot((jb[met] - ja[met]).values)
            row.update({f"{met}_diff": r["diff"], f"{met}_lo": r["lo"], f"{met}_hi": r["hi"], f"{met}_n": r["n"]})
        rows.append(row)
    return rows


CATS = [("output budget exhausted", r"üretim bütçesi"), ("JSON or format error", r"JSON|biçim hatası"),
        ("capacity exceeded", r"kapasite aşımı"), ("spare not activated", r"önce activate"),
        ("task given to a failed robot", r"arızalı"),
        ("rescuer misused", r"kurtarıcı|kurtarma görevi"),
        ("task not movable", r"atanamaz|taşınamaz|zaten|iki kez|dolmadan"),
        ("unknown robot or task", r"bilinmeyen"), ("route mode invalid", r"rota modu"),
        ("hazard budget exceeded", r"tehlike bütçesi"), ("orphan left unassigned", r"son koşul")]


CONSTRAINT = {"capacity exceeded", "spare not activated", "task given to a failed robot", "rescuer misused",
              "task not movable", "unknown robot or task", "route mode invalid", "hazard budget exceeded"}


def verifier_catches(g):
    rows = []
    x = g[(g.group == "G2") & (g.coordinator == "C2")]
    for m in sorted(x.llm_model.unique()):
        cnt = {k: 0 for k, _ in CATS}
        n_dec = first_invalid = timeouts = constraint = 0
        for rd in x[x.llm_model == m].run_dir:
            for d in json.load(open(Path(rd) / "fleet_run.json")).get("decisions", []):
                calls = (d.get("llm") or {}).get("calls") or []
                if not calls:
                    continue
                n_dec += 1
                first = calls[0]
                if first.get("valid"):
                    continue
                first_invalid += 1
                errs = " | ".join(first.get("errors") or [])
                if not errs:
                    timeouts += 1
                    continue
                hit = {k for k, pat in CATS if re.search(pat, errs)}
                for k in hit:
                    cnt[k] += 1
                if hit & CONSTRAINT:
                    constraint += 1
        rows.append(dict(model=m, decisions=n_dec, first_invalid=first_invalid, no_answer=timeouts,
                         constraint_violation=constraint, **cnt))
    pd.DataFrame(rows).to_csv(OUT / "verifier_violations.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl (written by load.gpu() / load.cpu())")
    a = ap.parse_args()
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    for df in (g, c):
        for col in ["n_reassignments", "direct_routes", "hazard_deaths", "traffic_stuck"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    OUT.mkdir(exist_ok=True)
    robust_llm(g)
    robust_sets(g, c)
    objective_risk(g, c)
    repeated_rounds(g, c)
    rule_ablations(c)
    verifier_catches(g)
    print("written:", OUT)


if __name__ == "__main__":
    main()
