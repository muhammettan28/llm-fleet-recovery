import math
import random

from .grid_map import DEPOT, FREE, GOAL, START, WALL, GridMap
from .load_model import LoadModel
from .task_manager import TaskManager

W = H = 20
CELL = 0.5
CAPACITY = 3

TIERS = {
    "easy":   {"barriers": [], "gaps": 0, "gap_w": (2, 2), "blocks": (5, 8), "block_max": 2,
               "hazard_on_path": 0, "zone": (2, 2), "n_tasks": 6, "slack": 2.0, "failures": 1,
               "fail_window": (0.15, 0.35)},
    "medium": {"barriers": [10], "gaps": 2, "gap_w": (2, 2), "blocks": (8, 12), "block_max": 3,
               "hazard_on_path": 1, "zone": (2, 2), "n_tasks": 8, "slack": 1.5, "failures": 1,
               "fail_window": (0.2, 0.6), "shortcuts": 1},
    "hard":   {"barriers": [9, 12], "gaps": 2, "gap_w": (1, 2), "blocks": (12, 18), "block_max": 3,
               "hazard_on_path": 2, "zone": (2, 3), "n_tasks": 9, "slack": 1.25, "failures": 2,
               "fail_window": (0.2, 0.45), "shortcuts": 1},
}

SCORE_BANDS = {"easy": (0.0, 0.38), "medium": (0.38, 0.68), "hard": (0.68, 1.01)}


def tier_of(score: float) -> str:
    return next(t for t, (lo, hi) in SCORE_BANDS.items() if lo <= score < hi)


HAZARD_BUDGET = 2

ROBOT_STARTS = {"R1": (1, 7), "R2": (1, 10), "R3": (1, 13), "R4": (1, 3), "RS": (1, 16)}
SAFE_CELLS = [(c, r) for c in range(3) for r in range(3)]
ROLES = {"R4": "spare", "RS": "rescuer"}
ACTIVE = ["R1", "R2", "R3"]


def _rect(c0, r0, w, h):
    return [(c, r) for c in range(c0, c0 + w) for r in range(r0, r0 + h)]


def _neighbors(cells, k=1):
    out = set()
    for c, r in cells:
        for dc in range(-k, k + 1):
            for dr in range(-k, k + 1):
                out.add((c + dc, r + dr))
    return out


def _connected(m: GridMap, src, targets) -> bool:
    seen, stack = {src}, [src]
    while stack:
        c, r = stack.pop()
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c + dc, r + dr)
            if n not in seen and m.passable(*n):
                seen.add(n)
                stack.append(n)
    return all(t in seen for t in targets)


def generate(tier: str, seed: int) -> dict:
    p = TIERS[tier]
    rng = random.Random(f"{tier}-{seed}")
    for _attempt in range(200):
        sc = _try_generate(tier, seed, p, rng)
        if sc is not None:
            return sc
    raise RuntimeError(f"{tier}/{seed}: no valid scenario generated")


def _try_generate(tier, seed, p, rng):
    m = GridMap(W, H, CELL)
    starts = dict(ROBOT_STARTS)
    for c, r in starts.values():
        m.set(c, r, START)
    dc0, dr0 = rng.randint(4, 6), rng.randint(7, 11)
    depot = _rect(dc0, dr0, 2, 2)
    for c, r in depot:
        m.set(c, r, DEPOT)
    goals = []
    while len(goals) < p["n_tasks"]:
        g = (rng.randint(13, 18), rng.randint(1, 18))
        if all(max(abs(g[0] - o[0]), abs(g[1] - o[1])) >= 2 for o in goals):
            goals.append(g)
    for c, r in goals:
        m.set(c, r, GOAL)
    key_cells = list(starts.values()) + depot + goals
    reserved = _neighbors(depot, 1) | _neighbors(starts.values(), 1) | set(goals) | {(c, r) for c in range(3) for r in range(H)}

    gap_groups = []
    for col in p["barriers"]:
        gaps = []
        while len(gaps) < p["gaps"]:
            gw = rng.randint(*p["gap_w"])
            g0 = rng.randint(0, H - gw)
            if all(abs(g0 - o0) >= o_w + 3 and abs(o0 - g0) >= gw + 3 for o0, o_w in gaps):
                gaps.append((g0, gw))
        open_rows = {r for g0, gw in gaps for r in range(g0, g0 + gw)}
        gap_groups += [[(col, r) for r in range(g0, g0 + gw)] for g0, gw in gaps]
        for r in range(H):
            if r not in open_rows:
                m.set(col, r, WALL)
        reserved |= {(c, r) for r in open_rows for c in (col - 1, col, col + 1)}

    n_blocks, placed, tries = rng.randint(*p["blocks"]), 0, 0
    while placed < n_blocks and tries < 400:
        tries += 1
        w, h = rng.randint(1, p["block_max"]), rng.randint(1, p["block_max"])
        c0, r0 = rng.randint(3, W - w), rng.randint(0, H - h)
        cells = _rect(c0, r0, w, h)
        if any(x in reserved or m.get(*x) != FREE for x in cells):
            continue
        for x in cells:
            m.set(*x, WALL)
        if _connected(m, depot[0], key_cells):
            placed += 1
        else:
            for x in cells:
                m.set(*x, FREE)

    zones = []
    for k in range(p.get("shortcuts", 0) if p["barriers"] else 0):
        col = p["barriers"][k % len(p["barriers"])]
        gap_rows = {r for c, r in (x for g in gap_groups for x in g) if c == col}
        for _ in range(100):
            h = rng.randint(2, 3)
            r0 = rng.randint(1, H - h - 1)
            rows = list(range(r0, r0 + h))
            if all(min(abs(r - g) for g in gap_rows) >= 3 for r in rows) and \
                    all(m.get(col, r) == WALL for r in rows):
                zones.append([(col, r) for r in rows])
                for r in rows:
                    m.set(col, r, FREE)
                break
    plain = {g: m.astar(depot[0], g, use_cost=False) for g in goals}
    on_path = set(c for path in plain.values() for c in path)
    zw, zh = p["zone"]
    for i in range(len(zones), 3):
        want_on = i < p["hazard_on_path"]
        for _ in range(300):
            anchor = rng.choice(sorted(on_path)) if want_on else (rng.randint(3, W - zw), rng.randint(0, H - zh))
            cells = _rect(anchor[0] - rng.randint(0, zw - 1), anchor[1] - rng.randint(0, zh - 1), zw, zh)
            if any(not m.inside(*x) or x in reserved or m.get(*x) != FREE for x in cells):
                continue
            if any(x in z for z in zones for x in _neighbors(cells, 1)) or \
                    any(x in (y for g in gap_groups for y in g) for x in cells):
                continue
            if want_on != any(x in on_path for x in cells):
                continue
            zones.append(cells)
            break
        else:
            return None
    for i, cells in enumerate(zones):
        m.add_zone(f"Z{i + 1}", cells)
    m.detect_bridges(extra=gap_groups)
    if any(m.astar(depot[0], g, avoid_hazard=True) is None for g in goals):
        return None
    if any(m.astar(s, depot[0], avoid_hazard=True) is None for s in starts.values()):
        return None

    lm = LoadModel(capacity=CAPACITY, grid=m)
    tm = TaskManager()
    for rid, (c, r) in starts.items():
        tm.add_robot(rid, role=ROLES.get(rid, "active"), pose=(*m.to_world(c, r), 0.0))
    tasks = []
    order = sorted(range(len(goals)), key=lambda i: (goals[i][1], goals[i][0]))
    for k, i in enumerate(order):
        tid = f"T{k + 1}"
        pickup = m.to_world(*depot[k % 4])
        goal = m.to_world(*goals[i])
        tm.add_task(tid, goal, pickup=pickup)
        best = min((r for r in ACTIVE if tm.load(r) < CAPACITY),
                   key=lambda r: (lm.schedule(tm, r, 0.0, extra_tasks=[tid])[-1][1], r))
        tm.robots[best].queue.append(tid)
        tasks.append({"id": tid, "pickup": pickup, "goal": goal, "robot": best})
    eta = {}
    for rid in ACTIVE:
        for tid, e in lm.schedule(tm, rid, 0.0):
            eta[tid] = e
    for t in tasks:
        t["deadline_s"] = round(p["slack"] * eta[t["id"]], 1)
    nominal_makespan = max(eta.values())

    failures, victims = [], rng.sample(ACTIVE, p["failures"])
    t_prev = 0.0
    for j, rid in enumerate(victims):
        lo, hi = p["fail_window"]
        tf = rng.uniform(lo, hi) * nominal_makespan
        if j > 0:
            tf = t_prev + rng.uniform(0.15, 0.3) * nominal_makespan
        failures.append({"robot": rid, "t": round(tf, 2), "type": "stop"})
        t_prev = tf

    sc = {
        "name": f"grid_{tier}_s{seed}",
        "tier": tier, "seed": seed, "params": dict(p),
        "robots": {rid: {"start": (*m.to_world(c, r), 0.0), "role": ROLES.get(rid, "active")}
                   for rid, (c, r) in starts.items()},
        "tasks": tasks,
        "failures": failures,
        "map": m.to_dict(),
        "nominal_makespan_s": round(nominal_makespan, 1),
        "hazard_budget": HAZARD_BUDGET,
        "hazard_fail_p": 0.0,
        "safe_cells": [list(c) for c in SAFE_CELLS],
    }
    sc["complexity"] = complexity(sc, m, depot[0], goals)
    if tier_of(sc["complexity"]["score"]) != tier:
        return None
    return sc


def complexity(sc: dict, m: GridMap, depot_cell, goal_cells) -> dict:
    walls = sum(row.count(WALL) for row in m.grid) / (m.w * m.h)
    detours, safe_extra, haz_on = [], [], set()
    for g in goal_cells:
        plain = m.astar(depot_cell, g, use_cost=False)
        safe = m.astar(depot_cell, g, avoid_hazard=True)
        eu = math.hypot(g[0] - depot_cell[0], g[1] - depot_cell[1]) or 1.0
        detours.append(m.cell_path_length(plain) / (eu * m.cell))
        safe_extra.append(m.cell_path_length(safe) / max(1e-6, m.cell_path_length(plain)) - 1.0)
        haz_on |= {m._zone_of[c] for c in m.hazard_cells_on(plain)}
    p = sc["params"]
    f = {
        "wall_density": round(walls, 3),
        "mean_detour": round(sum(detours) / len(detours), 3),
        "hazard_zones_on_shortest_paths": len(haz_on),
        "mean_hazard_avoid_extra": round(sum(safe_extra) / len(safe_extra), 3),
        "task_load": round(len(sc["tasks"]) / (len(ACTIVE) * CAPACITY), 3),
        "deadline_tightness": round(1.0 / p["slack"], 3),
        "n_failures": len(sc["failures"]),
    }
    score = (0.20 * min(1.0, f["wall_density"] / 0.25)
             + 0.15 * min(1.0, (f["mean_detour"] - 1.0) / 0.5)
             + 0.15 * min(1.0, f["hazard_zones_on_shortest_paths"] / 3)
             + 0.15 * f["task_load"]
             + 0.15 * min(1.0, (f["deadline_tightness"] - 0.4) / 0.45)
             + 0.20 * min(1.0, f["n_failures"] / 2))
    return {"features": f, "score": round(score, 3)}


FIXED_MAPS = {"easy": "proposal_easy", "medium": "proposal_medium", "hard": "proposal_hard"}


def generate_fixed(tier: str, seed: int, maps_dir=None) -> dict:
    import json
    from pathlib import Path
    maps_dir = Path(maps_dir) if maps_dir else Path(__file__).resolve().parents[2] / "maps"
    data = json.loads((maps_dir / f"{FIXED_MAPS[tier]}.json").read_text())
    p = TIERS[tier]
    rng = random.Random(f"fixed-{tier}-{seed}")
    m = GridMap.from_dict(data["map"])
    starts = {rid: tuple(r["start_cell"]) for rid, r in data["robots"].items()}
    roles = {rid: r.get("role", "active") for rid, r in data["robots"].items()}
    active = [rid for rid in starts if roles[rid] == "active"]
    def usable(cells):
        return [c for c in map(tuple, cells) if m.passable(*c) and
                all(m.astar(s, c, use_cost=False) is not None for s in starts.values())]
    fuel = usable(data["fuel_cells"])
    cands = usable(data["target_cells"])
    goals = []
    for g in rng.sample(cands, len(cands)):
        if len(goals) == p["n_tasks"]:
            break
        if all(max(abs(g[0] - o[0]), abs(g[1] - o[1])) >= 2 for o in goals):
            goals.append(g)
    if len(goals) < p["n_tasks"]:
        goals += [g for g in rng.sample(cands, len(cands)) if g not in goals][:p["n_tasks"] - len(goals)]
    while len(goals) < p["n_tasks"]:
        goals.append(rng.choice(cands))
    lm = LoadModel(capacity=CAPACITY, grid=m)
    tm = TaskManager()
    for rid, (c, r) in starts.items():
        tm.add_robot(rid, role=roles[rid], pose=(*m.to_world(c, r), 0.0))
    tasks = []
    order = sorted(range(len(goals)), key=lambda i: (goals[i][1], goals[i][0]))
    pick = rng.sample(fuel, len(fuel))
    for k, i in enumerate(order):
        tid = f"T{k + 1}"
        pickup, goal = m.to_world(*pick[k % len(pick)]), m.to_world(*goals[i])
        tm.add_task(tid, goal, pickup=pickup)
        best = min((r for r in active if tm.load(r) < CAPACITY),
                   key=lambda r: (lm.schedule(tm, r, 0.0, extra_tasks=[tid])[-1][1], r))
        tm.robots[best].queue.append(tid)
        tasks.append({"id": tid, "pickup": pickup, "goal": goal, "robot": best})
    eta = {tid: e for rid in active for tid, e in lm.schedule(tm, rid, 0.0)}
    for t in tasks:
        t["deadline_s"] = round(p["slack"] * eta[t["id"]], 1)
    nominal = max(eta.values())
    failures, t_prev = [], 0.0
    for j, rid in enumerate(rng.sample(active, p["failures"])):
        tf = rng.uniform(*p["fail_window"]) * nominal if j == 0 else t_prev + rng.uniform(0.15, 0.3) * nominal
        failures.append({"robot": rid, "t": round(tf, 2), "type": "stop"})
        t_prev = tf
    sc = {
        "name": f"fixed_{tier}_s{seed}", "tier": tier, "seed": seed, "params": dict(p), "fixed_map": FIXED_MAPS[tier],
        "robots": {rid: {"start": (*m.to_world(c, r), 0.0), "role": roles[rid]} for rid, (c, r) in starts.items()},
        "tasks": tasks, "failures": failures, "map": m.to_dict(),
        "nominal_makespan_s": round(nominal, 1), "hazard_budget": HAZARD_BUDGET, "hazard_fail_p": 0.0,
        "safe_cells": data.get("safe_cells", []),
    }
    sc["complexity"] = complexity(sc, m, fuel[0], goals)
    return sc
