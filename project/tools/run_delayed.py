import argparse
import csv
import json
import statistics
import sys
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.delayed import DelayedProposer, DelayedRule, llm_delays
from brain.load_model import LoadModel
from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate
from run_mock_fleet import run

RUNS = PROJECT_ROOT / "runs"
SEEDS = {"test": (500, 30), "val": (530, 60)}


def source_batch(kind, model, split):
    if split == "val":
        if kind != "random":
            raise SystemExit("the delayed C0 is run on the test set only")
        state, job = RUNS / "queue_g17" / "state.json", f"G17_{model}_hyb_val"
    else:
        state, job = RUNS / "queue" / "state.json", ("G3_" if kind == "random" else "G2_") + model
    return json.load(open(state))["done"][job]["batch"]


def source_runs(kind, model, split):
    rr = {r["original_run_dir"]: r for r in json.load(open(RUNS / "queue" / "reruns.json"))}
    out = {}
    for x in csv.DictReader(open(source_batch(kind, model, split))):
        if x["coordinator"] != "C2":
            continue
        d = x["run_dir"]
        out[(x["tier"], int(x["seed"]))] = rr[d]["rerun_run_dir"] if d in rr else d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["random", "c0"], required=True)
    ap.add_argument("--model", required=True, help="model as written in the job name, e.g. qwen3-8b")
    ap.add_argument("--set", choices=["test", "val"], default="test")
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=None, help="fewer seeds, for smoke and regression tests only")
    ap.add_argument("--zero", action="store_true", help="regression test: all waiting times set to 0")
    a = ap.parse_args()
    seed0, n = SEEDS[a.set]
    n = a.seeds or n
    src = source_runs(a.kind, a.model, a.set)
    delays = {k: llm_delays(v) for k, v in src.items()}
    tier_mean = {tier: statistics.mean([d for (t, _), ds in delays.items() if t == tier for d in ds] or [0.0])
                 for tier in a.tiers}
    tag = f"delayed_{a.kind}_{a.model}_{a.set}" + ("_zero" if a.zero else "")
    _, batch_dir = new_run_dir(RUNS, tag)
    rows = []
    for tier in a.tiers:
        for seed in range(seed0, seed0 + n):
            sc = dict(generate(tier, seed), hazard_fail_p=0.0)
            ds = delays[(tier, seed)]
            fill = statistics.mean(ds) if ds else tier_mean[tier]
            if a.zero:
                ds, fill = [0.0] * len(ds), 0.0
            if a.kind == "random":
                rng_seed = zlib.crc32(f"{tier}_{seed}".encode())
                coord = DelayedProposer(LoadModel(), ds, fill, mode="random", seed=rng_seed, base="rule",
                                        hysteresis_s=30.0)
            else:
                coord = DelayedRule(LoadModel(), ds, fill)
            t0 = time.time()
            brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
            rep = brain.report(collisions=world.collisions_by_robot(), extra={"world": "mock", "scenario": sc})
            run_id = f"{len(rows):03d}_{tier}_s{seed}_{tag}"
            save_fleet_report(batch_dir / run_id, rep)
            row = batch_row(rep["summary"], {"run": run_id, "coordinator": coord.name, "tier": tier, "seed": seed,
                                             "condition": tag, "complexity": sc["complexity"]["score"],
                                             "run_dir": str(batch_dir / run_id)})
            row.update(wall_time_s=round(time.time() - t0, 1), source_run_dir=src[(tier, seed)],
                       source_decisions=len(delays[(tier, seed)]), delayed_decisions=coord.schedule.k,
                       filled_decisions=coord.schedule.n_fill, fill_s=round(fill, 3))
            rows.append(row)
            print(f"{run_id:44s} done={row['n_done']}/{row['n_tasks']} mk={row['makespan_s']} "
                  f"dec={coord.schedule.k}/{len(delays[(tier, seed)])} fill={coord.schedule.n_fill} "
                  f"wall={row['wall_time_s']}s", flush=True)
            save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
