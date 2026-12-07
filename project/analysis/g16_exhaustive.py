import argparse
import re
from pathlib import Path

import pandas as pd

import load
from analyze_main import compare
from g15_proposers import proposer_runs

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
METRICS = ["T_H", "recovery"]
MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]


def exhaustive_runs():
    d = load.RUNS / "20261116_162541_exhaustive_c1star"
    df = load._derive(pd.DataFrame(load._read(d / "batch.csv")))
    return df[df.coordinator == "exhaustive"], d


def search_stats():
    rows = []
    for line in (load.RUNS / "g16_exhaustive.log").read_text().splitlines():
        m = re.match(r"\d+_(\w+)_s(\d+)_exhaustive .*searches=(\d+) differs=(\d+) wall=([\d.]+)s", line)
        if m:
            rows.append(dict(tier=m[1], seed=int(m[2]), searches=int(m[3]), differs=int(m[4]), wall=float(m[5])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory with gpu.pkl and cpu.pkl")
    a = ap.parse_args()
    if a.cache:
        g, c = pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")
    else:
        g, c = load.gpu(), load.cpu()
    ex, folder = exhaustive_runs()
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    c1 = c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full") & (c.p == 0)]
    h0 = g[g.group == "G3"]
    refs = [("C1* - C1", c1, ex), ("C1* - C0", c0, ex)]
    refs += [(f"hybrid {m} - C1*", ex, h0[h0.llm_model == m]) for m in MODELS]
    for tag, lab in [("proposer_local", "local search + guard (C0) - C1*"),
                     ("proposer_local_c1base", "local search + guard (C1) - C1*"),
                     ("proposer_random", "random + guard (C0) - C1*")]:
        refs.append((lab, ex, proposer_runs(tag)[0]))
    out = []
    for name, ref, cmp_ in refs:
        for t in TIERS:
            for met in METRICS:
                out.append(dict(comparison=name, tier=t, metric=met,
                                **compare(ref[ref.tier == t], cmp_[cmp_.tier == t], met)))
    out = pd.DataFrame(out)
    st = search_stats()
    desc = []
    for name, df in [("C1*", ex), ("C1", c1), ("C0", c0)]:
        for t in TIERS:
            y = df[df.tier == t]
            s = y[["n_deadline_missed", "hazard_entries"]].apply(pd.to_numeric, errors="coerce")
            row = dict(condition=name, tier=t, n=len(y), complete=y.complete.mean(), T_H=y.T_H.mean(),
                       missed_per_run=s.n_deadline_missed.mean(), hazard_entries_per_run=s.hazard_entries.mean())
            if name == "C1*":
                z = st[st.tier == t]
                row.update(searches=z.searches.sum(), differs_pct=100 * z.differs.sum() / z.searches.sum(),
                           wall_run_max=z.wall.max())
            desc.append(row)
    desc = pd.DataFrame(desc)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "g16_vs_ref.csv", index=False)
    desc.to_csv(OUT / "g16_descriptive.csv", index=False)
    pd.set_option("display.width", 220)
    print(folder.name, len(ex))
    print(out[["comparison", "tier", "metric", "n", "diff", "lo", "hi"]].round(1).to_string(index=False))
    print(desc.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
