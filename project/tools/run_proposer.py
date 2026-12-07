import argparse
import sys
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.load_model import LoadModel
from brain.proposers import GuardedProposer
from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate
from run_mock_fleet import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "local"], required=True)
    ap.add_argument("--base", choices=["rule", "auction"], default="rule")
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=500)
    ap.add_argument("--hysteresis", type=float, default=30.0)
    a = ap.parse_args()
    tag = f"proposer_{a.mode}" + ("_c1base" if a.base == "auction" else "")
    _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", tag)
    rows = []
    for tier in a.tiers:
        for seed in range(a.seed0, a.seed0 + a.seeds):
            sc = dict(generate(tier, seed), hazard_fail_p=0.0)
            rng_seed = zlib.crc32(f"{tier}_{seed}".encode())
            coord = GuardedProposer(LoadModel(), mode=a.mode, seed=rng_seed, base=a.base, hysteresis_s=a.hysteresis)
            t0 = time.time()
            brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
            rep = brain.report(collisions=world.collisions_by_robot(), extra={"world": "mock", "scenario": sc})
            run_id = f"{len(rows):03d}_{tier}_s{seed}_{tag}"
            save_fleet_report(batch_dir / run_id, rep)
            row = batch_row(rep["summary"], {"run": run_id, "coordinator": tag, "tier": tier, "seed": seed,
                                             "condition": tag, "complexity": sc["complexity"]["score"],
                                             "run_dir": str(batch_dir / run_id)})
            row["wall_time_s"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"{run_id:34s} done={row['n_done']}/{row['n_tasks']} mk={row['makespan_s']} "
                  f"missed={row['n_deadline_missed']} prop={row.get('llm_decisions')} guard_rej={row.get('llm_guard_rejected')} "
                  f"wall={row['wall_time_s']}s", flush=True)
            save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
