import argparse
from pathlib import Path

import pandas as pd

import load
from analyze_main import compare
from g15_proposers import proposer_runs
from g16_exhaustive import exhaustive_runs

OUT = Path(__file__).resolve().parent / "out"
TIERS = ["easy", "medium", "hard"]
MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    a = ap.parse_args()
    g, c = ((pd.read_pickle(Path(a.cache) / "gpu.pkl"), pd.read_pickle(Path(a.cache) / "cpu.pkl")) if a.cache
            else (load.gpu(), load.cpu()))
    c0 = g[(g.group == "G2") & (g.coordinator == "C0")]
    conds = []
    for m in MODELS:
        j = f"G12_{m.replace(':', '-')}_v4"
        conds.append(("hybrid, no guard", m, g[(g.group == "G12") & (g.job == j)]))
        conds.append(("hybrid, guard", m, g[(g.group == "G3") & (g.llm_model == m)]))
    conds += [("random + guard", "", proposer_runs("proposer_random")[0]),
              ("local search + guard", "", proposer_runs("proposer_local")[0]),
              ("auction C1", "", c[(c.set == "generator") & (c.coordinator == "auction") & (c.condition == "full")
                                   & (c.p == 0)]),
              ("exhaustive C1*", "", exhaustive_runs()[0])]
    rows = []
    for name, m, df in conds:
        assert len(df) == 90, (name, m, len(df))
        for t in TIERS:
            for met in ["T_H", "recovery"]:
                rows.append(dict(condition=name, model=m, tier=t, metric=met,
                                 **compare(c0[c0.tier == t], df[df.tier == t], met)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "attribution.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["condition", "model", "tier", "metric", "n", "diff", "lo", "hi"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
