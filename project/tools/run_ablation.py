import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.fleet_brain import ABLATIONS
from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate, generate_fixed
from run_mock_fleet import run


def bridge_stress(sc: dict) -> dict | None:
    from brain.grid_map import GridMap
    probe = run(dict(sc, failures=[]), "rule", timeout=4 * sc["nominal_makespan_s"])
    g = GridMap.from_dict(sc["map"])
    active = [r for r, v in sc["robots"].items() if v.get("role") == "active"]
    for t, poses in probe.timeline:
        if t < 10.0:
            continue
        cells = {r: g.to_cell(p[0], p[1]) for r, p in poses.items()}
        for r in active:
            if poses[r][3] != "MOVING" or g.bridge_of(cells[r]) is None:
                continue
            if any(q != r and poses[q][3] == "MOVING" and
                   max(abs(cells[q][0] - cells[r][0]), abs(cells[q][1] - cells[r][1])) <= 3 for q in poses):
                return dict(sc, name=sc["name"] + "_stress", failures=[{"robot": r, "t": round(t, 2), "type": "stop"}])
    return None


def ablated(sc: dict, name: str, p: float) -> dict:
    sc = dict(sc, hazard_fail_p=p, name=f"{sc['name']}_p{p:g}")
    if name in ("full", "full_fast"):
        return sc
    if name in ("ring", "lane", "lane_dyn", "lane_zip"):
        return dict(sc, _keep_out_mode=name)
    if name == "rescuer":
        sc["robots"] = {r: v for r, v in sc["robots"].items() if v.get("role") != "rescuer"}
    elif name == "spare":
        sc["robots"] = {r: v for r, v in sc["robots"].items() if v.get("role") != "spare"}
    elif name == "rescuer_spare":
        sc["robots"] = {r: v for r, v in sc["robots"].items() if v.get("role") not in ("spare", "rescuer")}
    elif name == "hazard_budget":
        sc["hazard_budget"] = None
    else:
        sc["_ablate"] = [name]
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=500)
    ap.add_argument("--p", type=float, nargs="+", default=[0.0, 0.3], help="probability that a robot is lost in a hazard zone")
    ap.add_argument("--ablations", nargs="+", default=["full"] + list(ABLATIONS) + ["rescuer_spare", "ring", "full_fast"])
    ap.add_argument("--coordinator", default="rule")
    ap.add_argument("--stress", action="store_true", help="failure on a bridge with a robot behind it (targeted stress set)")
    ap.add_argument("--fixed", action="store_true", help="hand-designed maps (maps/proposal_<tier>.json)")
    args = ap.parse_args()
    _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", "ablation" + ("_stress" if args.stress else "") +
                               ("_fixed" if args.fixed else ""))
    rows = []
    for tier in args.tiers:
        for seed in range(args.seed0, args.seed0 + args.seeds):
            base = generate_fixed(tier, seed) if args.fixed else generate(tier, seed)
            if args.stress:
                base = bridge_stress(base)
                if base is None:
                    print(f"{tier} s{seed}: no queue on a bridge (stress scenario not generated)", flush=True)
                    continue
            for p in args.p:
                for name in args.ablations:
                    sc = ablated(base, name, p)
                    t0 = time.time()
                    coord = "rule_fast" if name in ("hazard_budget", "full_fast") else args.coordinator
                    brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
                    rep = brain.report(collisions=world.collisions_by_robot(), extra={"world": "mock", "scenario": sc})
                    run_id = f"{len(rows):04d}_{tier}_s{seed}_p{p:g}_{name}"
                    save_fleet_report(batch_dir / run_id, rep)
                    row = batch_row(rep["summary"], {"run": run_id, "coordinator": coord, "tier": tier,
                                                     "seed": seed, "condition": name, "hazard_p": p,
                                                     "complexity": sc["complexity"]["score"],
                                                     "run_dir": str(batch_dir / run_id)})
                    row["wall_time_s"] = round(time.time() - t0, 1)
                    rows.append(row)
                    print(f"{run_id:36s} done={row['n_done']}/{row['n_tasks']} mk={row['makespan_s']} "
                          f"missed={row['n_deadline_missed']} rr={row['robot_robot_collisions']} "
                          f"haz={row['hazard_entries']} end={row['end_reason']}", flush=True)
            save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
