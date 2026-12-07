import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import generate, generate_fixed
from run_mock_fleet import make_llm, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--think", default="false")
    ap.add_argument("--prompt", default="v2")
    ap.add_argument("--no-c0", action="store_true")
    ap.add_argument("--hybrid", action="store_true", help="hybrid: the C0 plan is applied at once and the LLM may improve it (prompt v4)")
    ap.add_argument("--cache", default=str(PROJECT_ROOT / "runs" / "llm_cache"), help="LLM response cache ('' = off)")
    ap.add_argument("--latency-scale", type=float, default=1.0, help="assume k times faster hardware (sensitivity analysis)")
    ap.add_argument("--guard", action="store_true", help="improvement guard of the hybrid: changes that worsen the plan are rejected")
    ap.add_argument("--hysteresis", type=float, default=None, help="hysteresis: a moved task stays locked for this many seconds")
    ap.add_argument("--no-delay", action="store_true", help="counterfactual: LLM latency is not charged to the simulated clock")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
    ap.add_argument("--llm-seed", type=int, default=0, help="repetition index (Ollama seed)")
    ap.add_argument("--fixed", action="store_true", help="hand-designed maps (maps/proposal_<tier>.json)")
    ap.add_argument("--hazard-p", type=float, default=0.0, help="probability that a robot is lost in a hazard zone")
    ap.add_argument("--no-repair", action="store_true", help="no repair round (an invalid decision goes straight to C0)")
    ap.add_argument("--stress", action="store_true", help="targeted stress set (failure on a bridge or in a narrow passage with a robot behind it)")
    ap.add_argument("--hybrid-base", choices=["rule", "auction"], default="rule",
                    help="base coordinator of the hybrid: C0 (rule, default) or C1 (auction)")
    args = ap.parse_args()
    think = {"true": True, "false": False}.get(args.think.lower(), args.think)
    llm = make_llm(args.model, think, prompt=args.prompt, hybrid=args.hybrid, cache_dir=args.cache or None,
                   latency_scale=args.latency_scale, hysteresis_s=args.hysteresis, no_delay=args.no_delay,
                   guard=args.guard, temperature=args.temperature, seed=args.llm_seed, repair=not args.no_repair,
                   base=args.hybrid_base)
    tag = f"{args.model.replace(':', '-')}_{args.think}_{args.prompt}" + ("_hybrid" if args.hybrid else "") + \
        (f"_k{args.latency_scale:g}" if args.latency_scale != 1.0 else "") + \
        (f"_h{args.hysteresis:g}" if args.hysteresis else "") + ("_guard" if args.guard else "") + ("_nodelay" if args.no_delay else "") + \
        (f"_T{args.temperature:g}r{args.llm_seed}" if args.temperature or args.llm_seed else "") + \
        ("_fixed" if args.fixed else "") + ("_stress" if args.stress else "") + (f"_p{args.hazard_p:g}" if args.hazard_p else "") + \
        ("_norepair" if args.no_repair else "") + ("_c1base" if args.hybrid_base == "auction" else "")
    _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", f"llm_pilot_{tag}")
    rows = []
    for tier in args.tiers:
        for seed in range(args.seed0, args.seed0 + args.seeds):
            sc = generate_fixed(tier, seed) if args.fixed else generate(tier, seed)
            if args.stress:
                from run_ablation import bridge_stress
                sc = bridge_stress(sc)
                if sc is None:
                    print(f"{tier} s{seed}: stress scenario not generated (no queue on a bridge)", flush=True)
                    continue
            sc = dict(sc, hazard_fail_p=args.hazard_p)
            for name, coord in ([] if args.no_c0 else [("C0", "rule")]) + [("C2", llm)]:
                t0 = time.time()
                brain, world = run(sc, coord, timeout=4 * sc["nominal_makespan_s"], return_world=True)
                rep = brain.report(collisions=world.collisions_by_robot(),
                                   extra={"world": "mock", "scenario": sc, "cold_start_s": llm["cold_start_latency_s"]})
                run_id = f"{len(rows):03d}_{tier}_s{seed}_{name}"
                save_fleet_report(batch_dir / run_id, rep)
                row = batch_row(rep["summary"], {"run": run_id, "coordinator": name, "tier": tier, "seed": seed,
                                                 "condition": name, "complexity": sc["complexity"]["score"],
                                                 "run_dir": str(batch_dir / run_id)})
                row["wall_time_s"] = round(time.time() - t0, 1)
                rows.append(row)
                print(f"{run_id:24s} done={row['n_done']}/{row['n_tasks']} mk={row['makespan_s']} "
                      f"missed={row['n_deadline_missed']} rec_max={row['recovery_time_max_s']} "
                      f"llm={row.get('llm_decisions')}/{row.get('llm_first_valid')}/{row.get('llm_fallbacks')} "
                      f"wall={row['wall_time_s']}s", flush=True)
                save_batch(batch_dir, rows)
    print("->", batch_dir / "batch.csv")


if __name__ == "__main__":
    main()
