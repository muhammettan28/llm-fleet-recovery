import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from brain.coordination import RuleCoordinator, validate
from brain.event_monitor import EventMonitor
from brain.grid_map import WALL, GridMap
from brain.load_model import LoadModel
from brain.scenario_gen import TIERS, generate, tier_of
from brain.task_manager import TaskManager, TaskStatus
from run_mock_fleet import run


def test_astar_walls_and_no_corner_cutting():
    m = GridMap(5, 5)
    for r in range(4):
        m.set(2, r, WALL)
    path = m.astar((0, 0), (4, 0))
    assert path[0] == (0, 0) and path[-1] == (4, 0)
    assert all(m.passable(*c) for c in path) and (2, 4) in path
    for a, b in zip(path, path[1:]):
        if a[0] != b[0] and a[1] != b[1]:
            assert m.passable(b[0], a[1]) and m.passable(a[0], b[1])


def test_hazard_cost_detour_and_avoid():
    m = GridMap(7, 3)
    m.set(3, 0, WALL)
    m.add_zone("Z1", [(3, 1)])
    p = m.astar((0, 1), (6, 1))
    assert not m.hazard_cells_on(p)
    m.set(3, 2, WALL)
    assert m.hazard_cells_on(m.astar((0, 1), (6, 1)))
    assert m.astar((0, 1), (6, 1), avoid_hazard=True) is None


def test_map_roundtrip():
    sc = generate("hard", 3)
    m = GridMap.from_dict(sc["map"])
    assert m.to_dict() == sc["map"] and len(m.zones) == 3


def test_generator_deterministic_and_guarantees():
    for tier in TIERS:
        a, b = generate(tier, 7), generate(tier, 7)
        assert a == b
        m = GridMap.from_dict(a["map"])
        depot = m.to_cell(*a["tasks"][0]["pickup"])
        for t in a["tasks"]:
            assert m.astar(depot, m.to_cell(*t["goal"]), avoid_hazard=True) is not None
        assert len(a["tasks"]) == TIERS[tier]["n_tasks"] and len(a["failures"]) == TIERS[tier]["failures"]
        loads = {}
        for t in a["tasks"]:
            loads[t["robot"]] = loads.get(t["robot"], 0) + 1
        assert max(loads.values()) <= 3


def test_tier_scores_ordered():
    mean = {tier: sum(generate(tier, s)["complexity"]["score"] for s in range(10)) / 10 for tier in TIERS}
    assert mean["easy"] < mean["medium"] < mean["hard"]
    assert all(tier_of(generate(t, s)["complexity"]["score"]) == t for t in TIERS for s in range(10))


def test_pickup_and_cargo_lost():
    tm = TaskManager()
    tm.add_robot("R1")
    tm.add_task("T1", (3, 0), pickup=(1, 0))
    tm.assign("T1", "R1", 0.0)
    tm.start("R1", 0.1)
    assert tm.needs_pickup("T1")
    tm.pickup("R1", 1.0)
    assert not tm.needs_pickup("T1")
    tm.fail("R1", 2.0)
    assert tm.tasks["T1"].status == TaskStatus.PENDING and tm.needs_pickup("T1")
    assert any(e["type"] == "cargo_lost" for e in tm.events)


def test_spare_takes_orphan_when_actives_full():
    lm = LoadModel(capacity=1)
    tm = TaskManager()
    for rid, role in (("R1", "active"), ("R2", "active"), ("R4", "spare")):
        tm.add_robot(rid, role=role)
    for tid in ("T1", "T2"):
        tm.add_task(tid, (1, 1))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R2", 0.0)
    tm.fail("R1", 1.0)
    d = RuleCoordinator(lm).decide({"type": "ROBOT_FAILED", "robot": "R1"}, tm, 1.0)
    assert [(a["task"], a["robot"]) for a in d["assignments"]] == [("T1", "R4")] and d["activate"] == ["R4"]
    assert validate(d, tm, lm.capacity) == []


def test_unassigned_event():
    lm = LoadModel(capacity=1)
    tm = TaskManager()
    tm.add_robot("R1")
    tm.add_task("T1", (1, 1))
    mon = EventMonitor(lm)
    ev = mon.check(tm, 0.0, {"R1": True})
    assert [e["type"] for e in ev] == ["UNASSIGNED"]
    assert mon.check(tm, 0.1, {"R1": True}) == []


def test_grid_runs_end_to_end():
    for tier, seed in (("easy", 0), ("medium", 5)):
        sc = generate(tier, seed)
        brain, world = run(sc, "rule", timeout=4 * sc["nominal_makespan_s"], return_world=True)
        s = brain.report(collisions=world.collisions_by_robot())["summary"]
        assert s["n_done"] == s["n_tasks"] and s["wall_intrusions"] == 0
        assert all(r["recovered"] for r in s["recovery"])


def test_bridge_single_robot_and_queue():
    from brain.traffic import Traffic
    m = GridMap(7, 3)
    for r in (0, 2):
        m.set(3, r, WALL)
    m.detect_bridges()
    assert m.bridge_of((3, 1)) is not None and m.bridge_of((1, 1)) is None
    tr = Traffic(m)
    east = [(c, 1) for c in range(0, 7)]
    west = list(reversed(east))
    tr.occupy("A", *m.to_world(1, 1))
    tr.occupy("B", *m.to_world(5, 1))
    ka = tr.update("A", *m.to_world(1, 1), path=east, idx=1)
    kb = tr.update("B", *m.to_world(5, 1), path=west, idx=1)
    assert ka >= 1 and kb == 0 and tr.blocked_by["B"] == "A"


def test_no_robot_contacts_and_all_done_with_traffic():
    for tier in TIERS:
        for seed in range(3):
            sc = generate(tier, seed)
            brain, world = run(sc, "rule", timeout=4 * sc["nominal_makespan_s"], return_world=True)
            s = brain.report(collisions=world.collisions_by_robot())["summary"]
            assert s["robot_robot_collisions"] == 0, (tier, seed)
            assert s["n_done"] == s["n_tasks"], (tier, seed)


def test_ablation_switches_default_off_and_validated():
    import pytest
    from brain.fleet_brain import ABLATIONS, FleetBrain
    from brain.scenario_gen import generate
    from brain.controllers import GoToGoalController
    sc = generate("easy", 300)
    with pytest.raises(ValueError):
        FleetBrain(dict(sc, _ablate=["no_such_ablation"]), GoToGoalController())
    b = FleetBrain(sc, GoToGoalController())
    assert b.ablate == set() and b.traffic.off == set()
    b2 = FleetBrain(dict(sc, _ablate=["corner", "keep_out"]), GoToGoalController())
    assert b2.traffic.off == {"corner", "keep_out"} and "deadlock" in ABLATIONS


def test_fixed_maps_are_consistent():
    import json
    from pathlib import Path
    from brain.grid_map import GridMap
    from brain.scenario_gen import FIXED_MAPS, TIERS, generate_fixed
    maps = Path(__file__).resolve().parents[2] / "maps"
    for tier, fuel_n in (("easy", 6), ("medium", 4), ("hard", 2)):
        data = json.loads((maps / f"{FIXED_MAPS[tier]}.json").read_text())
        m = GridMap.from_dict(data["map"])
        assert len(data["fuel_cells"]) == fuel_n
        starts = [tuple(r["start_cell"]) for r in data["robots"].values()]
        for c in data["target_cells"] + data["fuel_cells"]:
            assert m.passable(*c) and all(m.astar(s, tuple(c), use_cost=False) for s in starts)
        sc = generate_fixed(tier, 500)
        assert len(sc["tasks"]) == TIERS[tier]["n_tasks"]


def test_auction_ssi_assigns_by_min_finish_within_capacity():
    from brain.coordination import AuctionCoordinator, validate
    from brain.load_model import LoadModel
    from brain.task_manager import TaskManager
    tm = TaskManager()
    for rid, role, x in (("R1", "active", 0.0), ("R2", "active", 10.0), ("R4", "spare", 20.0)):
        tm.add_robot(rid, role=role, pose=(x, 0.0, 0.0))
    for tid, gx in (("T1", 1.0), ("T2", 9.0), ("T3", 11.0), ("T4", 2.0)):
        tm.add_task(tid, (gx, 0.0))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T4", "R1", 0.0)
    tm.assign("T2", "R2", 0.0)
    tm.assign("T3", "R2", 0.0)
    tm.fail("R1", 1.0)
    lm = LoadModel()
    d = AuctionCoordinator(lm).decide({"type": "ROBOT_FAILED", "robot": "R1"}, tm, 1.0)
    got = {a["task"]: a["robot"] for a in d["assignments"]}
    assert set(got) == {"T1", "T4"} and not validate(d, tm, lm.capacity)
    assert list(got.values()).count("R2") <= 1 and "R4" in got.values() and d["activate"] == ["R4"]


def test_auction_ssi_activates_spare_when_it_wins():
    from brain.coordination import AuctionCoordinator, validate
    from brain.load_model import LoadModel
    from brain.task_manager import TaskManager
    tm = TaskManager()
    for rid, role, x in (("R1", "active", 0.0), ("R2", "active", 30.0), ("R4", "spare", 10.0)):
        tm.add_robot(rid, role=role, pose=(x, 0.0, 0.0))
    tm.add_task("T1", (10.5, 0.0))
    tm.assign("T1", "R1", 0.0)
    tm.fail("R1", 1.0)
    d = AuctionCoordinator(LoadModel()).decide({"type": "ROBOT_FAILED", "robot": "R1"}, tm, 1.0)
    assert d["assignments"][0]["robot"] == "R4" and d["activate"] == ["R4"] and not validate(d, tm, 3)


def test_mockworld_tow_bar_keeps_length_and_follows():
    import math
    from brain.mock_world import MockWorld
    w = MockWorld({"RS": {"start": (2.0, 0.0, 0.0)}, "R1": {"start": (1.73, 0.0, 0.0)}}, [{"robot": "R1", "t": 0.0}])
    w.hitch("RS", "R1", 0.20, 0.07)
    for _ in range(600):
        w.step({"RS": (0.1, 0.0), "R1": (0.0, 0.0)}, 1 / 60)
    rx, ry, _ = w.state["RS"]
    fx, fy, _ = w.state["R1"]
    assert abs(math.hypot((rx - 0.07) - fx, ry - fy) - 0.20) < 1e-6 and fx > 2.5 and not w.contacts


def test_rescue_tows_failed_robot_to_safe_zone_without_teleport():
    import math
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from run_ablation import bridge_stress
    from run_mock_fleet import run
    from brain.scenario_gen import generate_fixed
    sc = bridge_stress(generate_fixed("easy", 900))
    b, w = run(sc, "rule", timeout=4 * sc["nominal_makespan_s"], return_world=True)
    types = [e["type"] for e in b.tm.events]
    assert b.tm.all_done() and not w.contacts
    assert types.index("rescue_hitched") < types.index("rescue_passage_cleared") < types.index("robot_removed")
    failed = sc["failures"][0]["robot"]
    assert b.grid.to_cell(*w.state[failed][:2]) in b.safe_cells
    jumps = [max(math.hypot(a[1][r][0] - c[1][r][0], a[1][r][1] - c[1][r][1]) for r in a[1] if r in c[1])
             for a, c in zip(b.timeline, b.timeline[1:])]
    assert max(jumps) < 0.1


def test_diagonal_step_past_failed_robot_is_blocked():
    from brain.traffic import Traffic
    g = GridMap(6, 6)
    tr = Traffic(g)
    path = [(1, 1), (2, 2), (3, 3)]
    tr.occupy("B", *g.to_world(2, 1))
    assert tr.update("A", *g.to_world(1, 1), path=path, idx=0) >= 1
    tr.mark_dead("B")
    assert tr.update("A", *g.to_world(1, 1), path=path, idx=0) == 0 and tr.blocked_by["A"] == "B"
    tr.towing["A"] = "B"
    assert tr.update("A", *g.to_world(1, 1), path=path, idx=0) >= 1


def test_robot_trapped_behind_rescue_lane_gets_out():
    import json
    sc = json.load(open(Path(__file__).parent / "fixtures" / "lane_trap_hard_s508.json"))
    b, w = run(sc, "rule_fast", timeout=1200, return_world=True)
    s = b.report()["summary"]
    assert s["n_done"] == s["n_tasks"] and s["n_rescues"] == s["n_rescue_requests"] and not w.contacts
    assert any(e["type"] == "traffic_lane_pass" for e in b.traffic_events)
