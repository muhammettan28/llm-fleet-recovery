import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate
from run_mock_fleet import make_llm, run


def round_scenario(sc: dict, r: int, dead: set, p: float) -> dict:
    return dict(sc, name=f"{sc['name']}_r{r}", hazard_fail_p=p,
                robots={rid: v for rid, v in sc["robots"].items() if rid not in dead},
                tasks=[dict(t, robot=None if t.get("robot") in dead else t.get("robot")) for t in sc["tasks"]],
                failures=[f for f in sc["failures"] if f["robot"] not in dead])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--coordinators", nargs="+", default=["rule_safe", "rule_fast"])
    ap.add_argument("--model", default=None, help="LLM run (if given, --coordinators is ignored)")
    ap.add_argument("--think", default="false")
    ap.add_argument("--prompt", default="v3")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--hysteresis", type=float, default=None)
    ap.add_argument("--cache", default=str(PROJECT_ROOT / "runs" / "llm_cache"))
    args = ap.parse_args()
    if args.model:
        think = {"true": True, "false": False}.get(args.think.lower(), args.think)
        llm = make_llm(args.model, think, prompt=args.prompt, hybrid=args.hybrid, guard=args.guard,
                       hysteresis_s=args.hysteresis, cache_dir=args.cache or None)
        coords = [(f"{args.model}_{args.prompt}" + ("_hybrid" if args.hybrid else "") +
                   ("_guard" if args.guard else ""), llm)]
    else:
        coords = [(c, c) for c in args.coordinators]
    tag = "_".join(n for n, _ in coords).replace(":", "-")
    _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", f"repeated_{tag}_p{args.p:g}")
    rows = []
    for tier in args.tiers:
        for seed in range(args.seed0, args.seed0 + args.seeds):
            base = generate(tier, seed)
            for name, coord in coords:
                dead: set = set()
                for r in range(args.rounds):
                    sc = round_scenario(base, r, dead, args.p)
                    t0 = time.time()
                    brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
                    rep = brain.report(collisions=world.collisions_by_robot(), extra={"world": "mock", "scenario": sc})
                    died = {f["robot"] for f in brain.scenario["failures"] if f.get("type") == "hazard"}
                    run_id = f"{len(rows):04d}_{tier}_s{seed}_{name.replace(':', '-')}_r{r}"
                    save_fleet_report(batch_dir / run_id, rep)
                    row = batch_row(rep["summary"], {"run": run_id, "coordinator": name, "tier": tier, "seed": seed,
                                                     "condition": f"{name}_r{r}", "hazard_p": args.p,
                                                     "complexity": sc["complexity"]["score"],
                                                     "run_dir": str(batch_dir / run_id)})
                    row["wall_time_s"] = round(time.time() - t0, 1)
                    rows.append(row)
                    print(f"{run_id:44s} robots={len(sc['robots'])} done={row['n_done']}/{row['n_tasks']} "
                          f"mk={row['makespan_s']} died={sorted(died)}", flush=True)
                    dead |= died
            save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
