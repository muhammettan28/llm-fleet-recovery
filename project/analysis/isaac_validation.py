import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import load
from analyze_main import compare

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = ["T_H", "recovery"]
CONDS = ["c0", "c1", "nem_c2", "nem_hyb", "r1_c2", "r1_hyb"]
G11_JOB = {"nem_c2": "G11_nemotron-3-nano-4b_c2", "nem_hyb": "G11_nemotron-3-nano-4b_hyb",
           "r1_c2": "G11_deepseek-r1-8b_c2", "r1_hyb": "G11_deepseek-r1-8b_hyb"}
LLM_COLS = ["llm_decisions", "llm_calls", "llm_first_valid", "llm_repaired", "llm_fallbacks", "llm_guard_rejected",
            "llm_cache_hits", "llm_latency_mean_s"]


def isaac_runs(d):
    df = pd.DataFrame(load._read(d / "batch.csv"))
    df["run_dir"] = [str(d / r) for r in df["run"]]
    for c in ["robot_env_collisions", "rescue_time_max_s"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = load._derive(df)
    ex = pd.read_csv(d / "isaac_extra.csv").drop(columns=["tier", "seed", "condition", "wall_time_s"])
    return df.merge(ex, on="run", how="left")


def mock_runs(g, c):
    out = {}
    for cond, coord in [("c0", "rule"), ("c1", "auction")]:
        out[cond] = c[(c.set == "fixed") & (c.coordinator == coord) & (c.condition == "full") & (c.p == 0)]
    for cond, job in G11_JOB.items():
        out[cond] = g[(g.job == job) & (g.coordinator == "C2")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", help="Isaac run folder (default: the latest runs/*_isaac_runs)")
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl")
    a = ap.parse_args()
    d = Path(a.isaac) if a.isaac else sorted(p for p in load.RUNS.glob("2*_isaac_runs") if p.is_dir())[-1]
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    isa = isaac_runs(d)
    mw = mock_runs(g, c)
    within, vs, sec = [], [], []
    for t in TIERS:
        i0 = isa[(isa.tier == t) & (isa.condition == "c0")]
        for cond in CONDS:
            x = isa[(isa.tier == t) & (isa.condition == cond)]
            if x.empty:
                continue
            m = mw[cond][(mw[cond].tier == t) & mw[cond].seed.isin(x.seed)]
            m0 = mw["c0"][(mw["c0"].tier == t) & mw["c0"].seed.isin(x.seed)]
            for met in METRICS:
                if cond != "c0":
                    for world, ref, cmp_ in [("isaac", i0[i0.seed.isin(x.seed)], x), ("mockworld", m0, m)]:
                        r = compare(ref, cmp_, met)
                        within.append(dict(tier=t, condition=cond, metric=met, world=world, **r))
                r = compare(m, x, met)
                j = load_pair(m, x, met)
                vs.append(dict(tier=t, condition=cond, metric=met, r_scen=j, **r))
            sec.append(sec_row(t, cond, x, m))
    for cond in CONDS:
        x = isa[isa.condition == cond]
        m = mw[cond][mw[cond].tier.isin(TIERS)]
        m = m[[(t, s) in set(zip(x.tier, x.seed)) for t, s in zip(m.tier, m.seed)]]
        sec.append(sec_row("all", cond, x, m))
    within, vs, sec = pd.DataFrame(within), pd.DataFrame(vs), pd.DataFrame(sec)
    OUT.mkdir(exist_ok=True)
    within.to_csv(OUT / "isaac_within.csv", index=False)
    vs.to_csv(OUT / "isaac_vs_mock.csv", index=False)
    sec.to_csv(OUT / "isaac_secondary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Isaac folder: {d.name}, {len(isa)} runs")
    w = within.pivot_table(index=["tier", "condition", "metric"], columns="world", values=["diff", "lo", "hi", "n"])
    print("\n(a) condition - C0, within each world\n", w.round(1).to_string())
    print("\n(b) Isaac - MockWorld\n", vs[["tier", "condition", "metric", "n", "mean_ref", "mean_cmp", "diff", "lo",
                                        "hi", "r_scen"]].round(2).to_string(index=False))
    print("\n(c) secondary\n", sec.round(2).to_string(index=False))


def sec_row(t, cond, x, m):
    row = dict(tier=t, condition=cond, n=len(x), n_mock=len(m), complete=x.complete.mean(),
               timed_out=x.timed_out.astype(str).eq("True").sum(),
               contacts_robot=x.isaac_rr_contacts.sum(), contacts_env=x.isaac_env_contacts.sum(),
               traffic_stuck=x.traffic_stuck.sum() if "traffic_stuck" in x else np.nan,
               rescues=x.n_rescues.sum(), runs_with_rescue=(x.n_rescues > 0).sum(),
               rescue_time_max_s=x.rescue_time_max_s.max(),
               missed_isaac=x.n_deadline_missed.mean(), missed_mock=m.n_deadline_missed.mean(),
               undefined_recovery=x.recovery.isna().sum())
    if cond not in ("c0", "c1"):
        tot = x[LLM_COLS].apply(pd.to_numeric, errors="coerce").sum()
        row.update(decisions=tot.llm_decisions, calls=tot.llm_calls,
                   fallback_pct=100 * tot.llm_fallbacks / tot.llm_decisions,
                   repaired=tot.llm_repaired, guard_rejected=tot.llm_guard_rejected,
                   cache_pct=100 * tot.llm_cache_hits / tot.llm_calls,
                   time_charged_s=pd.to_numeric(x.llm_latency_mean_s, errors="coerce").mean(),
                   time_shared_s=x.llm_shared_mean_s.mean(), time_normalised_s=x.llm_normalized_mean_s.mean(),
                   slowdown=x.llm_slowdown.mean(),
                   mock_decisions=pd.to_numeric(m.llm_decisions).sum(),
                   mock_fallback_pct=100 * pd.to_numeric(m.llm_fallbacks).sum()
                   / pd.to_numeric(m.llm_decisions).sum(),
                   mock_time_charged_s=pd.to_numeric(m.llm_latency_mean_s, errors="coerce").mean())
    return row


def load_pair(m, x, met):
    j = m.set_index(["tier", "seed"])[[met]].join(x.set_index(["tier", "seed"])[[met]], lsuffix="_m", rsuffix="_i",
                                                  how="inner").dropna()
    return j.corr().iloc[0, 1] if len(j) > 2 and j.std().min() > 0 else np.nan


if __name__ == "__main__":
    main()
