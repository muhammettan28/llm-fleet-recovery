import argparse
import json
from pathlib import Path

import pandas as pd

import load
from analyze_main import compare
from g14_hybrid_c1 import g14_runs

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = ["T_H", "recovery"]
MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]


def proposer_runs(tag):
    dirs = sorted(p for p in load.RUNS.glob(f"2*_{tag}") if (p / "batch.csv").exists())
    full = [d for d in dirs if len(load._read(d / "batch.csv")) == 90]
    if not full:
        raise SystemExit(f"no complete batch (90 runs) for {tag}")
    df = pd.DataFrame(load._read(full[-1] / "batch.csv"))
    return load._derive(df), full[-1].name


def wall_per_decision(run_dirs):
    w = []
    for d in run_dirs:
        for rec in json.loads((Path(d) / "fleet_run.json").read_text()).get("decisions", []):
            for c in ((rec.get("llm") or {}).get("calls") or []):
                if "wall_s" in c:
                    w.append(c["wall_s"])
    return pd.Series(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl")
    a = ap.parse_args()
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    base = {"rule": g[(g.group == "G2") & (g.coordinator == "C0")],
            "auction": c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]}
    h14 = g14_runs()
    llm = {"rule": g[g.group == "G3"], "auction": h14[h14.coordinator == "C2"]}
    vs_base, vs_llm, desc = [], [], []
    for b, bname in [("rule", "C0"), ("auction", "C1")]:
        for mode in ["random", "local"]:
            tag = f"proposer_{mode}" + ("_c1base" if b == "auction" else "")
            p, folder = proposer_runs(tag)
            for t in TIERS:
                for met in METRICS:
                    vs_base.append(dict(base=bname, proposer=mode, tier=t, metric=met, folder=folder,
                                        **compare(base[b][base[b].tier == t], p[p.tier == t], met)))
                    for m in MODELS:
                        x = llm[b][llm[b].llm_model == m]
                        vs_llm.append(dict(base=bname, proposer=mode, model=m, tier=t, metric=met,
                                           **compare(p[p.tier == t], x[x.tier == t], met)))
                y = p[p.tier == t]
                s = y[["llm_decisions", "llm_guard_rejected", "n_deadline_missed", "hazard_entries"]].apply(
                    pd.to_numeric, errors="coerce")
                w = wall_per_decision(y.run_dir)
                desc.append(dict(base=bname, proposer=mode, tier=t, n=len(y), complete=y.complete.mean(),
                                 decisions_per_run=s.llm_decisions.mean(), guard_rejected_per_run=s.llm_guard_rejected.mean(),
                                 missed_per_run=s.n_deadline_missed.mean(), hazard_entries_per_run=s.hazard_entries.mean(),
                                 wall_s_median=w.median(), wall_s_max=w.max()))
    vs_base, vs_llm, desc = pd.DataFrame(vs_base), pd.DataFrame(vs_llm), pd.DataFrame(desc)
    OUT.mkdir(exist_ok=True)
    vs_base.to_csv(OUT / "g15_vs_base.csv", index=False)
    vs_llm.to_csv(OUT / "g15_llm_vs_proposer.csv", index=False)
    desc.to_csv(OUT / "g15_descriptive.csv", index=False)
    pd.set_option("display.width", 220)
    print("(1) proposer + guard - base\n", vs_base[["base", "proposer", "tier", "metric", "n", "diff", "lo", "hi"]]
          .round(1).to_string(index=False))
    print("\n(2) LLM hybrid - proposer + guard\n", vs_llm[["base", "proposer", "model", "tier", "metric", "n", "diff",
                                                         "lo", "hi"]].round(1).to_string(index=False))
    print("\n(3) descriptive\n", desc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
