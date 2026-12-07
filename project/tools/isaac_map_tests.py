import argparse
import json
import math
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--maps", nargs="+", default=["easy", "medium", "hard"])
ap.add_argument("--tests", nargs="+", default=["F1", "F2", "F3", "F4", "F5"])
ap.add_argument("--seed", type=int, default=900)
ap.add_argument("--gui", action="store_true", help="run with the window open (to watch)")
ap.add_argument("--debug-tow", action="store_true")
args = ap.parse_args()
DEBUG_TOW = args.debug_tow

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": not args.gui})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

from brain import run_logger
from brain.controllers import GoToGoalController
from brain.coordination import RuleCoordinator
from brain.fleet_brain import FleetBrain
from brain.grid_map import GridMap
from brain.load_model import LoadModel
from brain.scenario_gen import generate_fixed
from isaac_body import jetbot
from isaac_body.collision import CollisionMonitor
from isaac_body import towing
from isaac_body.fleet import FLEET_ROOT, FleetBody, ensure_fleet, robot_path

DT = 1.0 / 60.0
SETTLE_STEPS = 30

PASSAGES = {
    "easy": [("over bridge B2 (upper) to the resupply stop", (17, 12)), ("across bridge B1 (lower)", (18, 2))],
    "medium": [("across bridge B1", (18, 11)), ("to the target on the safe route (around the bottom)", (30, 17))],
    "hard": [("to the end of the narrow corridor (column 12)", (12, 0)), ("to the target through the single safe entrance", (28, 16)),
             ("across bridge B2", (18, 10))],
}


class Tester:

    def __init__(self, tier: str, sc: dict):
        self.tier, self.sc = tier, sc
        self.grid = GridMap.from_dict(sc["map"])
        self.robots = sc["robots"]
        self.body = FleetBody(list(self.robots))
        self.t = 0.0
        self.mon = {rid: CollisionMonitor(robot_path(rid), jetbot.BODY_LINKS, clock=lambda: self.t)
                    for rid in self.robots}
        self.parts, self.i, self.phase, self.steps = [], -1, "next", 0
        self.results = {}
        self.done = False
        self.cb = SimulationManager.register_callback(self.on_step, event=SimulationEvent.PHYSICS_POST_STEP)

    def add(self, name, setup, step, finish, timeout):
        self.parts.append({"name": name, "setup": setup, "step": step, "finish": finish, "timeout": timeout})

    def contacts(self):
        out = []
        for rid, m in self.mon.items():
            for e in m.events:
                other = e["other"]
                kind = "robot" if other.startswith(FLEET_ROOT + "/") else \
                    "wall" if "/Walls/" in other else "water" if "/Water/" in other else \
                    "border" if "/Border/" in other else other
                out.append({"robot": rid, "t": e["t"], "with": kind, "prim": other, "pos": e["pos"]})
        return out

    def on_step(self, dt, context):
        if self.done or not self.body.ready():
            return
        if self.phase == "next":
            self.i += 1
            if self.i >= len(self.parts):
                self.done = True
                return
            towing.reset_all()
            self.body.teleport(self.robots)
            self.parts[self.i]["setup"]()
            self.phase, self.steps = "settle", 0
            return
        if self.phase == "settle":
            self.steps += 1
            if self.steps >= SETTLE_STEPS:
                for m in self.mon.values():
                    m.reset()
                    m.enabled = True
                self.phase, self.t = "run", 0.0
            return
        part = self.parts[self.i]
        self.t += dt
        finished = part["step"](self.t, dt)
        if finished or self.t > part["timeout"]:
            self.body.stop_all()
            for m in self.mon.values():
                m.enabled = False
            self.results[part["name"]] = part["finish"](timed_out=not finished)
            res = self.results[part['name']]
            print(f"[{self.tier}] {part['name']}: {res.get('result')}", flush=True)
            if res.get("result") != "PASSED":
                print("    DETAILS:", json.dumps({k: v for k, v in res.items() if k != "route"}, ensure_ascii=False)[:1500],
                      flush=True)
            self.phase = "next"


def body_z_tilt(body):
    pos, quat = body.robot.get_world_poses()
    p, q = pos.numpy()[0], quat.numpy()[0]
    w, x, y, z = map(float, q)
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return float(p[2]), max(abs(roll), abs(pitch))


def build_tests(T: Tester, tests):
    g, sc = T.grid, T.sc
    if "F1" in tests:
        def f1_finish(timed_out):
            rows, ok = {}, True
            for rid, b in T.body.bodies.items():
                x, y, _ = b.pose()
                z, tilt = body_z_tilt(b)
                sx, sy = T.robots[rid]["start"][:2]
                d = math.hypot(x - sx, y - sy)
                good = d < 0.05 and tilt < 5.0
                ok &= good
                rows[rid] = {"slip_m": round(d, 4), "z_m": round(z, 4), "tilt_deg": round(tilt, 2), "ok": good}
            c = T.contacts()
            ok &= not c
            return {"result": "PASSED" if ok else "FAILED", "robots": rows, "contacts": c}
        T.add("F1 settling", lambda: None, lambda t, dt: (T.body.apply({r: (0.0, 0.0) for r in T.robots}), t >= 2.0)[1],
              f1_finish, 3.0)

    if "F2" in tests:
        for target in ("#", "~"):
            spot = None
            for r in range(g.h):
                for c in range(4, g.w):
                    if g.get(c, r) == target and all(g.get(c - k, r) in (".", "S") for k in (1, 2, 3)):
                        spot = (c, r)
                        break
                if spot:
                    break
            if spot is None:
                continue
            c, r = spot
            face_x = c * g.cell

            def setup(c=c, r=r):
                x0, y0 = g.to_world(c - 3, r)
                T.body.bodies["R1"].teleport(x0, y0, 0.0)

            def step(t, dt):
                T.body.apply({rid: ((0.15, 0.0) if rid == "R1" else (0.0, 0.0)) for rid in T.robots})
                return t >= 12.0

            def finish(timed_out, target=target, face_x=face_x):
                x, y, _ = T.body.bodies["R1"].pose()
                c_ = [e for e in T.contacts() if e["robot"] == "R1"]
                hit = any(e["with"] == {"#": "wall", "~": "water"}[target] for e in c_)
                inside = x > face_x + 0.02
                return {"result": "PASSED" if hit and not inside else "FAILED", "obstacle": {"#": "wall", "~": "water"}[target],
                        "obstacle_face_x": round(face_x, 3), "robot_x": round(x, 3), "contact": hit, "entered": inside,
                        "contacts": c_}
            T.add(f"F2 impermeability ({ {'#': 'wall', '~': 'water'}[target] })", setup, step, finish, 13.0)

    if "F3" in tests:
        for name, goal in PASSAGES[T.tier]:
            def make(goal=goal):
                state = {}

                def setup():
                    gx, gy = g.to_world(*goal)
                    one = dict(sc, tasks=[{"id": "P1", "goal": (gx, gy), "robot": "R1"}], failures=[])
                    state["brain"] = FleetBrain(one, GoToGoalController(), coordinator=None)

                def step(t, dt):
                    cmds = state["brain"].tick(t, T.body.poses(), {r: True for r in T.robots})
                    T.body.apply(cmds)
                    return state["brain"].done()

                def finish(timed_out):
                    b = state["brain"]
                    rep = b.report()["summary"]
                    c = T.contacts()
                    ok = not timed_out and not c and rep["n_done"] == 1
                    return {"result": "PASSED" if ok else "FAILED", "goal_cell": goal, "time_s": round(T.t, 2),
                            "path_m": round(rep.get("path_length_m", {}).get("R1", 0), 2), "timed_out": timed_out,
                            "contacts": c, "route": [list(x) for x in b.path.get("R1", [])]}
                return setup, step, finish
            s_, st_, f_ = make()
            T.add(f"F3 passage: {name}", s_, st_, f_, 240.0)

    if "F4" in tests:
        add_scenario_test(T, f"F4 C0 scenario (seed {args.seed})", sc)
    if "F5" in tests:
        from run_ablation import bridge_stress
        st = bridge_stress(sc)
        if st is None:
            T.results[f"F5 rescue stress (seed {args.seed})"] = {"result": "NOT GENERATED"}
        else:
            add_scenario_test(T, f"F5 rescue stress (seed {args.seed}, {st['failures'][0]['robot']} "
                                 f"t={st['failures'][0]['t']} s)", st, rescue=True)


def add_scenario_test(T: Tester, name: str, sc: dict, rescue: bool = False):
    if True:
        state = {}

        def setup():
            lm = LoadModel(service_s=1.0)
            state["brain"] = FleetBrain(sc, GoToGoalController(), coordinator=RuleCoordinator(lm), load_model=lm)
            state["fail"] = {f["robot"]: f["t"] for f in sc["failures"]}
            state["parked"] = 0
            state["wall0"] = time.perf_counter()

        def step(t, dt):
            b = state["brain"]
            failed = {rid for rid, tf in state["fail"].items() if t >= tf}
            cmds = b.tick(t, T.body.poses(), {rid: rid not in failed for rid in T.robots})
            for rid in failed:
                cmds[rid] = (0.0, 0.0)
            evs = b.pop_tow_events()
            towing.apply_events(evs)
            state["parked"] += sum(1 for e in evs if e["type"] == "release")
            T.body.apply({rid: v for rid, v in cmds.items() if rid in T.body.bodies})
            if DEBUG_TOW and b.tow and int(t * 10) % 20 == 0:
                rs = next(iter(b.tow))
                st = b.tow[rs]
                p = T.body.poses()
                print(f"  [tow t={t:.1f}] {st['phase']} RS={tuple(round(c, 2) for c in p[rs])} "
                      f"towed={tuple(round(c, 2) for c in p[st['failed']])} cmd={tuple(round(c, 2) for c in cmds[rs])} "
                      f"blk={b.traffic.blocked_by.get(rs)} target={st.get('target')} "
                      f"path={(b.path.get(rs) or [])[b.idx.get(rs, 0):][:3]}", flush=True)
            return b.done()

        def finish(timed_out):
            b = state["brain"]
            c = T.contacts()
            rep = b.report(collisions={rid: [e for e in c if e["robot"] == rid] for rid in T.robots})["summary"]
            from run_mock_fleet import run as mock_run
            mb = mock_run(sc, "rule", timeout=4 * sc["nominal_makespan_s"])
            mr = mb.report()["summary"]
            rr = sum(1 for e in c if e["with"] == "robot")
            env = sum(1 for e in c if e["with"] != "robot")
            ok = not timed_out and rep["n_done"] == rep["n_tasks"] and rr == 0 and env == 0
            tow = {}
            if rescue:
                import math as _m
                released = [e["robot"] for e in b.tm.events if e["type"] == "robot_removed"]
                g = b.grid
                for f in released:
                    x0, y0 = next(v[f][:2] for _, v in b.timeline if f in v)
                    x1, y1, _ = T.body.bodies[f].pose()
                    tow[f] = {"drag_m": round(_m.hypot(x1 - x0, y1 - y0), 2),
                              "last_cell": g.to_cell(x1, y1), "in_safe_zone": g.to_cell(x1, y1) in b.safe_cells}
                jumps = [max(_m.hypot(a[1][r][0] - c[1][r][0], a[1][r][1] - c[1][r][1]) for r in a[1] if r in c[1])
                         for a, c in zip(b.timeline, b.timeline[1:])]
                tow["max_jump_m"] = round(max(jumps), 3) if jumps else 0.0
                ok &= (rep.get("n_rescues") or 0) >= 1 and state["parked"] == (rep.get("n_rescues") or 0)
                ok &= all(v["in_safe_zone"] and v["drag_m"] >= 1.0 for k, v in tow.items() if k in released)
                ok &= tow["max_jump_m"] < 0.1
            keys = ("n_done", "n_tasks", "makespan_s", "n_deadline_missed", "n_reassignments", "hazard_entries",
                    "fuel_m", "traffic_wait_s", "n_rescues", "rescue_time_max_s", "traffic_stuck")
            from collections import Counter
            ev_i = Counter(e["type"] for e in b.traffic_events)
            ev_m = Counter(e["type"] for e in mb.traffic_events)
            ip, mp = rep.get("path_length_m") or {}, mr.get("path_length_m") or {}
            per_robot = {rid: {"isaac_m": round(ip.get(rid, 0), 3), "mock_m": round(mp.get(rid, 0), 3)} for rid in T.robots}
            tl = b.timeline[len(b.timeline) // 2] if b.timeline else None
            return {"result": "PASSED" if ok else "FAILED", "timed_out": timed_out, "robot_path": per_robot,
                    "parked_robots": state["parked"], "towing": tow, "traffic_events": {"isaac": dict(ev_i), "mockworld": dict(ev_m)},
                    "isaac_sample_positions": tl,
                    "isaac": {k: rep.get(k) for k in keys}, "mockworld": {k: mr.get(k) for k in keys},
                    "collisions_robot_robot": rr, "collisions_environment": env, "contacts": c,
                    "wall_clock_s": round(time.perf_counter() - state["wall0"], 1)}
        T.add(name, setup, step, finish, 4 * sc["nominal_makespan_s"])


def main():
    _, out_dir = run_logger.new_run_dir(PROJECT_ROOT / "runs", "isaac_maptest")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"seed": args.seed, "tests": args.tests, "maps": {}}
    for tier in args.maps:
        scene = PROJECT_ROOT / "sim" / "scenes" / f"map_{tier}.usda"
        app_utils.stop()
        ok, _ = stage_utils.open_stage(str(scene))
        assert ok, f"could not open the scene: {scene}"
        simulation_app.update()
        sc = generate_fixed(tier, args.seed)
        ensure_fleet(sc["robots"])
        simulation_app.update()
        SimulationManager.set_physics_dt(DT)
        T = Tester(tier, sc)
        build_tests(T, args.tests)
        app_utils.play()
        t0 = time.perf_counter()
        while not T.done:
            simulation_app.update()
            if time.perf_counter() - t0 > 3600:
                print(f"[{tier}] wall-clock limit (1 h) exceeded", flush=True)
                break
        SimulationManager.deregister_callback(T.cb)
        for m in T.mon.values():
            m.close()
        app_utils.stop()
        report["maps"][tier] = T.results
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("=== SUMMARY ===")
    for tier, res in report["maps"].items():
        for name, r in res.items():
            print(f"{tier:6} {name:55s} {r['result']}")
    print("->", out_dir / "report.json")


main()
simulation_app.close()
