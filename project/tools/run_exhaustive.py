import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate
from run_ablation import ablated
from run_mock_fleet import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=500)
    ap.add_argument("--check-c1", action="store_true")
    a = ap.parse_args()
    coords = ["exhaustive"] + (["auction"] if a.check_c1 else [])
    _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", "exhaustive_c1star")
    rows = []
    for tier in a.tiers:
        for seed in range(a.seed0, a.seed0 + a.seeds):
            sc = ablated(generate(tier, seed), "full", 0.0)
            for coord in coords:
                t0 = time.time()
                brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
                rep = brain.report(collisions=world.collisions_by_robot(), extra={"world": "mock", "scenario": sc})
                run_id = f"{len(rows):03d}_{tier}_s{seed}_{coord}"
                save_fleet_report(batch_dir / run_id, rep)
                row = batch_row(rep["summary"], {"run": run_id, "coordinator": coord, "tier": tier, "seed": seed,
                                                 "condition": "full", "hazard_p": 0.0,
                                                 "complexity": sc["complexity"]["score"],
                                                 "run_dir": str(batch_dir / run_id)})
                row.update(getattr(brain.coordinator, "stats", {}) if hasattr(brain, "coordinator") else {})
                row["wall_time_s"] = round(time.time() - t0, 1)
                rows.append(row)
                print(f"{run_id:34s} done={row['n_done']}/{row['n_tasks']} mk={row['makespan_s']} "
                      f"missed={row['n_deadline_missed']} searches={row.get('searches')} "
                      f"differs={row.get('differs_from_auction')} wall={row['wall_time_s']}s", flush=True)
                save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
