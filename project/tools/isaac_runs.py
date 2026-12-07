import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--maps", nargs="+", default=["easy", "medium", "hard"])
ap.add_argument("--seeds", type=int, default=30)
ap.add_argument("--seed0", type=int, default=500)
ap.add_argument("--conditions", nargs="+", default=["c0", "c1", "nem_c2", "nem_hyb", "r1_c2", "r1_hyb"])
ap.add_argument("--resume", default=None, help="unfinished output folder (finished runs are skipped)")
args = ap.parse_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

from brain import run_logger
from brain.controllers import GoToGoalController
from brain.coordination import AuctionCoordinator, RuleCoordinator
from brain.fleet_brain import FleetBrain
from brain.llm_coordinator import LLMCoordinator
from brain.load_model import LoadModel
from brain.scenario_gen import generate_fixed
from isaac_body import jetbot
from isaac_body.collision import CollisionMonitor
from isaac_body import towing
from isaac_body.fleet import FLEET_ROOT, FleetBody, ensure_fleet, robot_path
from isaac_body.latency import NormalizedLatencyClient
from run_mock_fleet import make_llm

DT = 1.0 / 60.0
SETTLE_STEPS = 30
OLLAMA = "http://127.0.0.1:11434"
CONDITIONS = {
    "c0": {"kind": "rule"},
    "c1": {"kind": "auction"},
    "nem_c2": {"kind": "llm", "model": "nemotron-3-nano:4b", "think": True, "prompt": "v3"},
    "nem_hyb": {"kind": "llm", "model": "nemotron-3-nano:4b", "think": True, "prompt": "v4", "hybrid": True},
    "r1_c2": {"kind": "llm", "model": "deepseek-r1:8b", "think": True, "prompt": "v3"},
    "r1_hyb": {"kind": "llm", "model": "deepseek-r1:8b", "think": True, "prompt": "v4", "hybrid": True},
}


def ollama(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"{}")


def unload_all():
    for m in ollama("/api/ps").get("models", []):
        ollama("/api/generate", {"model": m["name"], "keep_alive": 0})
    time.sleep(2)


def load_llm(spec: dict, ref: dict) -> dict:
    unload_all()
    d = make_llm(spec["model"], spec["think"], prompt=spec["prompt"], hybrid=spec.get("hybrid", False),
                 guard=spec.get("hybrid", False), hysteresis_s=30 if spec.get("hybrid") else None, cache_dir=None)
    c = d["client"]
    d["client"] = NormalizedLatencyClient(ref[spec["model"]], model=c.model, think=c.think, timeout_s=c.timeout_s,
                                          structured=c.structured, temperature=c.temperature, seed=c.seed,
                                          cache_dir=str(PROJECT_ROOT / "runs" / "llm_cache_isaac"))
    ps = [m for m in ollama("/api/ps").get("models", []) if m["name"].startswith(spec["model"])]
    if not ps or ps[0].get("size_vram", 0) < ps[0].get("size", 1):
        raise SystemExit(f"STOP: {spec['model']} is not fully on the GPU (does not fit together with Isaac): {ps}")
    d["vram_gb"] = round(ps[0]["size_vram"] / 1e9, 2)
    print(f"{spec['model']}: %100 GPU, {d['vram_gb']} GB", flush=True)
    return d


def build_coordinator(spec: dict, llm: dict | None, lm: LoadModel, sc: dict):
    if spec["kind"] == "rule":
        return RuleCoordinator(lm)
    if spec["kind"] == "auction":
        return AuctionCoordinator(lm)
    return LLMCoordinator(lm, llm["client"], llm["prompt"], llm["repair"], llm["history_k"],
                          sc.get("hazard_fail_p", 0.0), hybrid=llm.get("hybrid", False),
                          hysteresis_s=llm.get("hysteresis_s"), guard=llm.get("guard", False))


class Session:

    def __init__(self, tier, cond, spec, llm, seeds, out_dir, rows, extra, done_ids):
        self.tier, self.cond, self.spec, self.llm = tier, cond, spec, llm
        self.queue = [s for s in seeds if f"{tier}_s{s}_{cond}" not in done_ids]
        self.out_dir, self.rows, self.extra = out_dir, rows, extra
        sc0 = generate_fixed(tier, seeds[0])
        self.robots = sc0["robots"]
        self.body = FleetBody(list(self.robots))
        self.t = 0.0
        self.mon = {rid: CollisionMonitor(robot_path(rid), jetbot.BODY_LINKS, clock=lambda: self.t)
                    for rid in self.robots}
        self.phase, self.done = "next", not self.queue
        self.cb = SimulationManager.register_callback(self.on_step, event=SimulationEvent.PHYSICS_POST_STEP)

    def _begin(self):
        if not self.queue:
            self.done = True
            return
        self.seed = self.queue.pop(0)
        self.sc = generate_fixed(self.tier, self.seed)
        lm = LoadModel(service_s=1.0)
        self.brain = FleetBrain(self.sc, GoToGoalController(),
                                coordinator=build_coordinator(self.spec, self.llm, lm, self.sc), load_model=lm)
        self.fail = {f["robot"]: f["t"] for f in self.sc["failures"]}
        self.parked = 0
        self.log0 = len(self.llm["client"].shared_log) if self.llm else 0
        towing.reset_all()
        self.body.teleport(self.robots)
        self.phase, self.steps, self.wall0 = "settle", 0, time.perf_counter()

    def _end(self, timed_out):
        self.body.stop_all()
        for m in self.mon.values():
            m.enabled = False
        cols = {rid: [] for rid in self.robots}
        for rid, m in self.mon.items():
            for e in m.events:
                cols[rid].append(dict(e, kind="robot" if e["other"].startswith(FLEET_ROOT + "/") else "env"))
        shared = self.llm["client"].shared_log[self.log0:] if self.llm else []
        run_id = f"{self.tier}_s{self.seed}_{self.cond}"
        rep = self.brain.report(collisions=cols, extra={"world": "isaac", "scenario": self.sc, "condition": self.cond,
                                                        "end_reason": "timeout" if timed_out else "all_done",
                                                        "llm_shared_log": shared,
                                                        "wall_time_s": round(time.perf_counter() - self.wall0, 1)})
        run_logger.save_fleet_report(self.out_dir / run_id, rep)
        s = rep["summary"]
        row = run_logger.batch_row(s, {"run": run_id, "coordinator": self.cond, "tier": self.tier, "seed": self.seed,
                                       "condition": self.cond, "complexity": self.sc["complexity"]["score"],
                                       "run_dir": str(self.out_dir / run_id)})
        rr = sum(1 for c in cols.values() for e in c if e["kind"] == "robot")
        env = sum(1 for c in cols.values() for e in c if e["kind"] == "env")
        sh = [x["shared_s"] for x in shared if not x["cached"]]
        nm = [x["normalized_s"] for x in shared if not x["cached"]]
        self.rows.append(row)
        self.extra.append({"run": run_id, "tier": self.tier, "seed": self.seed, "condition": self.cond,
                           "isaac_rr_contacts": rr, "isaac_env_contacts": env, "timed_out": timed_out,
                           "llm_calls_live": len(sh), "llm_shared_mean_s": round(sum(sh) / len(sh), 2) if sh else None,
                           "llm_normalized_mean_s": round(sum(nm) / len(nm), 2) if nm else None,
                           "llm_slowdown": round(sum(sh) / sum(nm), 3) if nm and sum(nm) > 0 else None,
                           "vram_gb": self.llm.get("vram_gb") if self.llm else None,
                           "wall_time_s": round(time.perf_counter() - self.wall0, 1)})
        run_logger.save_batch(self.out_dir, self.rows)
        with (self.out_dir / "isaac_extra.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.extra[0]))
            w.writeheader()
            w.writerows(self.extra)
        print(f"[{run_id}] {s['n_done']}/{s['n_tasks']} mk={s['makespan_s']} miss={s['n_deadline_missed']} "
              f"rr={rr} env={env} llm_slowdown={self.extra[-1]['llm_slowdown']} "
              f"wall={self.extra[-1]['wall_time_s']}s", flush=True)
        self.phase = "next"

    def on_step(self, dt, context):
        if self.done or not self.body.ready():
            return
        if self.phase == "next":
            self._begin()
            return
        if self.phase == "settle":
            self.steps += 1
            if self.steps >= SETTLE_STEPS:
                for m in self.mon.values():
                    m.reset()
                    m.enabled = True
                self.phase, self.t = "run", 0.0
            return
        self.t += dt
        b = self.brain
        failed = {rid for rid, tf in self.fail.items() if self.t >= tf}
        cmds = b.tick(self.t, self.body.poses(), {rid: rid not in failed for rid in self.robots})
        for rid in failed:
            cmds[rid] = (0.0, 0.0)
        evs = b.pop_tow_events()
        towing.apply_events(evs)
        self.parked += sum(1 for e in evs if e["type"] == "release")
        self.body.apply({rid: v for rid, v in cmds.items() if rid in self.body.bodies})
        if b.done():
            self._end(False)
        elif self.t > 4 * self.sc["nominal_makespan_s"]:
            self._end(True)


def main():
    ref_path = PROJECT_ROOT / "runs" / "isaac" / "latency_ref.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    for c in args.conditions:
        m = CONDITIONS[c].get("model")
        if m and m not in ref:
            raise SystemExit(f"STOP: no reference speed for {m}; run python3 project/tools/latency_ref.py --models {m}")
    if args.resume:
        out_dir = Path(args.resume)
        rows = list(csv.DictReader(open(out_dir / "batch.csv"))) if (out_dir / "batch.csv").exists() else []
        extra = list(csv.DictReader(open(out_dir / "isaac_extra.csv"))) if (out_dir / "isaac_extra.csv").exists() else []
    else:
        _, out_dir = run_logger.new_run_dir(PROJECT_ROOT / "runs", "isaac_runs")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows, extra = [], []
    done_ids = {r["run"] for r in rows}
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    unload_all()
    for tier in args.maps:
        for cond in args.conditions:
            spec = CONDITIONS[cond]
            if all(f"{tier}_s{s}_{cond}" in done_ids for s in seeds):
                continue
            app_utils.stop()
            ok, _ = stage_utils.open_stage(str(PROJECT_ROOT / "sim" / "scenes" / f"map_{tier}.usda"))
            assert ok
            simulation_app.update()
            ensure_fleet(generate_fixed(tier, seeds[0])["robots"])
            simulation_app.update()
            SimulationManager.set_physics_dt(DT)
            llm = load_llm(spec, ref) if spec["kind"] == "llm" else None
            S = Session(tier, cond, spec, llm, seeds, out_dir, rows, extra, done_ids)
            app_utils.play()
            while not S.done:
                simulation_app.update()
            SimulationManager.deregister_callback(S.cb)
            for m in S.mon.values():
                m.close()
            app_utils.stop()
    unload_all()
    print("->", out_dir / "batch.csv")


main()
simulation_app.close()
