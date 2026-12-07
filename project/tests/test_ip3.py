import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from brain.coordination import RuleCoordinator, validate
from brain.event_monitor import EventMonitor
from brain.load_model import LoadModel
from brain.scenarios import SCENARIOS
from brain.task_manager import TaskManager
from run_mock_fleet import run


def tm_with(tasks, robots=("R1", "R2")):
    tm = TaskManager()
    for rid in robots:
        tm.add_robot(rid, pose=(0.0, 0.0, 0.0))
    for tid, goal, dl in tasks:
        tm.add_task(tid, goal, deadline_s=dl)
    return tm


def test_eta_straight_line_and_deadline_overload():
    lm = LoadModel(v_nom=0.25, w_nom=1.0, service_s=1.0)
    tm = tm_with([("T1", (2.5, 0.0), 12.0), ("T2", (5.0, 0.0), 20.0)])
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R1", 0.0)
    sched = dict(lm.schedule(tm, "R1", 0.0))
    assert abs(sched["T1"] - 11.0) < 1e-9
    assert abs(sched["T2"] - 22.0) < 1e-9
    assert lm.overload_reasons(tm, "R1", 0.0) == ["deadline T2 eta=22.0>20.0"]


def test_capacity_overload():
    lm = LoadModel(capacity=2)
    tm = tm_with([(f"T{i}", (1.0, 0.0), None) for i in range(3)])
    for i in range(3):
        tm.assign(f"T{i}", "R1", 0.0)
    assert lm.overload_reasons(tm, "R1", 0.0) == ["capacity 3>2"]


def test_monitor_detects_failure_after_timeout_once():
    tm = tm_with([])
    mon = EventMonitor(LoadModel(), heartbeat_timeout_s=1.0)
    events = []
    for k in range(0, 300):
        t = k / 100
        new = mon.check(tm, t, {"R1": t < 1.0, "R2": True})
        events += new
        for e in new:
            if e["type"] == "ROBOT_FAILED":
                tm.fail(e["robot"], t)
    fails = [e for e in events if e["type"] == "ROBOT_FAILED"]
    assert len(fails) == 1 and fails[0]["robot"] == "R1" and 2.0 <= fails[0]["t"] <= 2.02


def test_validate_rejects_bad_decisions():
    tm = tm_with([("T1", (1, 0), None), ("T2", (2, 0), None)], robots=("R1", "R2", "R4"))
    tm.robots["R4"].role = "spare"
    tm.assign("T1", "R1", 0.0)
    tm.fail("R2", 0.0)
    assert validate({"assignments": [{"task": "T2", "robot": "R2"}]}, tm, 3)
    assert validate({"assignments": [{"task": "T2", "robot": "R4"}]}, tm, 3)
    assert validate({"assignments": [{"task": "T1", "robot": "R4"}], "activate": ["R4"]}, tm, 3)
    assert validate({"assignments": [{"task": "TX", "robot": "R1"}]}, tm, 3)
    assert not validate({"assignments": [{"task": "T2", "robot": "R4"}], "activate": ["R4"]}, tm, 3)
    assert not validate({"assignments": [{"task": "T2", "robot": "R1"}]}, tm, 3)


def test_rule_coordinator_nearest_with_capacity():
    lm = LoadModel(capacity=1)
    tm = tm_with([("T1", (5.0, 0.0), None), ("T2", (0.0, 5.0), None)], robots=("R1", "R2", "R3"))
    tm.update_pose("R2", 4.0, 0.0, 0.0)
    tm.update_pose("R3", 0.0, 4.0, 0.0)
    tm.fail("R1", 0.0)
    d = RuleCoordinator(lm).decide({"type": "ROBOT_FAILED", "robot": "R1"}, tm, 0.0)
    assert [(a["task"], a["robot"]) for a in d["assignments"]] == [("T1", "R2"), ("T2", "R3")]
    assert all(a["route"] == "safe" for a in d["assignments"])


def test_chain_scenario_conditions_differ_in_mock():
    e0 = run(SCENARIOS["ip3_nofail"](), "rule").report()["summary"]
    e1 = run(SCENARIOS["ip3_chain"](), "rule").report()["summary"]
    no = run(SCENARIOS["ip3_chain"](), "none", timeout=120).report()["summary"]
    assert e0["n_done"] == 6 and e0["n_overload_events"] == 0 and e0["n_reassignments"] == 0
    assert e1["n_done"] == 6 and e1["n_overload_events"] == 1 and e1["n_spare_activations"] == 1
    assert e1["recovery"][0]["detection_latency_s"] == 1.0 and e1["recovery"][0]["recovered"]
    assert e1["n_invalid_decisions"] == 0
    assert no["n_done"] == 4 and no["recovery"][0]["recovered"] is False
