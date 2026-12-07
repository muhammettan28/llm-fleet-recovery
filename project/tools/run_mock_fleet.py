import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from brain.controllers import GoToGoalController
from brain.coordination import AuctionCoordinator, ExhaustiveCoordinator, RuleCoordinator
from brain.llm_client import OllamaClient
from brain.llm_coordinator import LLMCoordinator
from brain.fleet_brain import FleetBrain
from brain.load_model import LoadModel
from brain.mock_world import MockWorld
from brain.experiments import EXPERIMENTS
from brain.run_logger import batch_row, new_run_dir, save_batch, save_fleet_report
from brain.scenario_gen import TIERS, generate
from brain.scenarios import SCENARIOS


COORDINATORS = {"rule": "deadline", "rule_safe": "safe", "rule_fast": "fast", "none": None}


def make_llm(model: str = "qwen3:8b", think=False, prompt: str = "v1", repair: bool = True, history_k: int = 5,
             timeout_s: float = 300.0, hybrid: bool = False, cache_dir: str | None = None,
             latency_scale: float = 1.0, hysteresis_s: float | None = None, no_delay: bool = False,
             guard: bool = False, temperature: float = 0.0, seed: int = 0, base: str = "rule") -> dict:
    timeout_s = timeout_s * latency_scale
    """C2 settings (passed to run() as 'coordinator'). The model is loaded at the first call (warm-up)."""
    structured = "extract" if model.startswith("phi4-reasoning") else \
        ((think is False) and not model.startswith("deepseek-r1"))
    client = OllamaClient(model=model, think=think, timeout_s=timeout_s, structured=structured, cache_dir=cache_dir,
                          temperature=temperature, seed=seed)
    client.cache_dir, cdir = None, client.cache_dir
    warm = client.chat_json("Reply with JSON.", '{"ping": 1}')
    client.cache_dir = cdir
    return {"client": client, "prompt": prompt, "repair": repair, "history_k": history_k, "hybrid": hybrid,
            "latency_scale": latency_scale, "hysteresis_s": hysteresis_s, "no_delay": no_delay, "guard": guard,
            "base": base,
            "cold_start_latency_s": round(warm.latency_s, 2)}


def run(scenario: dict, coordinator="rule", timeout: float = 180.0, dt: float = 1 / 60,
        return_world: bool = False):
    lm = LoadModel()
    if isinstance(coordinator, dict) and coordinator.get("latency_scale", 1.0) != 1.0:
        scenario = dict(scenario, _latency_scale=coordinator["latency_scale"])
    if isinstance(coordinator, dict) and coordinator.get("no_delay"):
        scenario = dict(scenario, _no_delay=True)
    if isinstance(coordinator, dict):
        coord = LLMCoordinator(lm, coordinator["client"], coordinator["prompt"], coordinator["repair"],
                               coordinator["history_k"], scenario.get("hazard_fail_p", 0.0),
                               hybrid=coordinator.get("hybrid", False),
                               hysteresis_s=coordinator.get("hysteresis_s"), guard=coordinator.get("guard", False),
                               base=coordinator.get("base", "rule"))
        coordinator = coord.name
    elif hasattr(coordinator, "decide"):
        coord = coordinator
        coord.lm = lm
        coord.fallback.lm = lm
        coordinator = coord.name
    elif coordinator == "auction":
        coord = AuctionCoordinator(lm)
    elif coordinator == "exhaustive":
        coord = ExhaustiveCoordinator(lm)
    else:
        policy = COORDINATORS[coordinator]
        coord = RuleCoordinator(lm, route_policy=policy) if policy else None
    brain = FleetBrain(scenario, GoToGoalController(), coordinator=coord, load_model=lm)
    world, t = MockWorld(scenario["robots"], scenario.get("failures", [])), 0.0
    p_death = scenario.get("hazard_fail_p", 0.0)
    n_entry: dict[str, int] = {}
    seen = 0
    while not brain.done() and t < timeout:
        world.step(brain.tick(t, world.poses(), world.alive()), dt)
        t += dt
        for ev in brain.pop_tow_events():
            if ev["type"] == "hitch":
                world.hitch(ev["rescuer"], ev["failed"], ev["length"], ev["hitch_back"], ev.get("towed_offset", 0.0))
            else:
                world.release(ev["failed"])
        for e in brain.safety_events[seen:]:
            if e["type"] != "hazard_entry" or p_death <= 0 or world.failed(e["robot"]):
                continue
            n_entry[e["robot"]] = n_entry.get(e["robot"], 0) + 1
            if random.Random(f"hazard-{scenario['name']}-{e['robot']}-{n_entry[e['robot']]}").random() < p_death:
                world.failures[e["robot"]] = world.t
                brain.scenario["failures"].append({"robot": e["robot"], "t": round(world.t, 2), "type": "hazard"})
        seen = len(brain.safety_events)
    return (brain, world) if return_world else brain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="ip2_basic", choices=list(SCENARIOS) + ["grid"])
    ap.add_argument("--tier", default="easy", choices=list(TIERS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coordinator", default="rule", choices=list(COORDINATORS))
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--batch", choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    if args.batch:
        runs = EXPERIMENTS[args.batch](n_seeds=args.seeds)
        _, batch_dir = new_run_dir(PROJECT_ROOT / "runs", f"mock_batch_{args.batch}")
        rows = []
        for i, spec in enumerate(runs):
            brain, world = run(spec["scenario"], spec["coordinator"], spec.get("timeout_s", args.timeout),
                               return_world=True)
            rep = brain.report(collisions=world.collisions_by_robot(),
                               extra={"world": "mock", "coordinator": spec["coordinator"], "meta": spec["meta"],
                                      **({"scenario": spec["scenario"]} if spec["scenario"].get("map") else {})})
            run_dir = batch_dir / f"{i:02d}_{spec['tag']}"
            save_fleet_report(run_dir, rep)
            rows.append(batch_row(rep["summary"], {"run": f"{i:02d}_{spec['tag']}", "coordinator": spec["coordinator"],
                                                   "run_dir": str(run_dir), **spec["meta"]}))
        print("->", save_batch(batch_dir, rows))
        for r in rows:
            print(f"{r['run']:22s} done={r['n_done']}/{r['n_tasks']} makespan={r['makespan_s']} "
                  f"missed={r['n_deadline_missed']} rec={r['recovery_time_s']} rr_contacts={r['robot_robot_collisions']}")
        return

    scenario = generate(args.tier, args.seed) if args.scenario == "grid" else SCENARIOS[args.scenario]()
    timeout = max(args.timeout, 4.0 * scenario.get("nominal_makespan_s", 0))
    brain, world = run(scenario, args.coordinator, timeout, return_world=True)
    report = brain.report(collisions=world.collisions_by_robot(),
                          extra={"world": "mock", "coordinator": args.coordinator,
                                 **({"scenario": scenario} if scenario.get("map") else {})})
    print(json.dumps(report["summary"], indent=1, ensure_ascii=False))
    for d in report["decisions"]:
        print(f"[karar t={d['t']}] {d['event']['type']}({d['event']['robot']}) -> {d['decision']['assignments']} "
              f"activate={d['decision'].get('activate')} valid={d['valid']} {d['errors']}")
    if not args.no_save:
        _, run_dir = new_run_dir(PROJECT_ROOT / "runs", f"mock_{scenario['name']}_{args.coordinator}")
        save_fleet_report(run_dir, report)
        print("->", run_dir)


if __name__ == "__main__":
    main()
