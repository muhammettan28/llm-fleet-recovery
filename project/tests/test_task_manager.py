import pytest

from brain.controllers import GoToGoalController
from brain.fleet_brain import FleetBrain
from brain.mock_world import MockWorld
from brain.scenarios import SCENARIOS
from brain.task_manager import InvalidTransition, RobotState, TaskManager, TaskStatus


def make_tm():
    tm = TaskManager()
    for rid in ("R1", "R2"):
        tm.add_robot(rid)
    tm.add_task("T1", (1, 0))
    tm.add_task("T2", (2, 0))
    return tm


def test_happy_path_lifecycle():
    tm = make_tm()
    tm.assign("T1", "R1", 0.0)
    assert tm.robots["R1"].state == RobotState.ASSIGNED
    tm.start("R1", 0.1)
    tm.complete("R1", 5.0)
    assert tm.tasks["T1"].status == TaskStatus.DONE and tm.tasks["T1"].t_done == 5.0
    tm.release("R1", 6.0)
    assert tm.robots["R1"].state == RobotState.IDLE


def test_queue_goes_completed_to_assigned():
    tm = make_tm()
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R1", 0.0)
    assert tm.robots["R1"].queue == ["T2"]
    tm.start("R1", 0.1)
    tm.complete("R1", 1.0)
    tm.release("R1", 2.0)
    assert tm.robots["R1"].state == RobotState.ASSIGNED and tm.robots["R1"].current_task == "T2"


@pytest.mark.parametrize("bad", ["start", "complete", "release"])
def test_invalid_transitions_from_idle(bad):
    tm = make_tm()
    with pytest.raises(InvalidTransition):
        if bad == "release":
            tm.release("R1", 0.0)
        else:
            tm.robots["R1"].current_task = "T1"
            getattr(tm, bad)("R1", 0.0)


def test_cannot_assign_same_task_twice_or_to_failed_robot():
    tm = make_tm()
    tm.assign("T1", "R1", 0.0)
    with pytest.raises(InvalidTransition):
        tm.assign("T1", "R2", 0.0)
    tm.fail("R2", 0.0)
    with pytest.raises(InvalidTransition):
        tm.assign("T2", "R2", 0.0)


def test_fail_orphans_unfinished_tasks_and_counts_reassignment():
    tm = make_tm()
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R1", 0.0)
    tm.start("R1", 0.1)
    orphans = tm.fail("R1", 3.0)
    assert orphans == ["T1", "T2"]
    assert all(tm.tasks[t].status == TaskStatus.PENDING for t in orphans)
    assert tm.robots["R1"].state == RobotState.FAILED
    tm.assign("T1", "R2", 3.5)
    assert tm.tasks["T1"].n_reassignments == 1


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_fleet_brain_completes_scenario_in_mock_world(name):
    sc = SCENARIOS[name]()
    brain, world, dt = FleetBrain(sc, GoToGoalController()), MockWorld(sc["robots"]), 1 / 60
    t = 0.0
    while not brain.done() and t < 120:
        world.step(brain.tick(t, world.poses()), dt)
        t += dt
    s = brain.report()["summary"]
    assert s["n_done"] == s["n_tasks"]
    assert s["final_states"]["R4"] == "IDLE" and s["path_length_m"]["R4"] == 0.0
    states_seen = {e["to"] for e in brain.tm.events if e["type"] == "robot_state"}
    assert {"ASSIGNED", "MOVING", "COMPLETED", "IDLE"} <= states_seen


def test_robot_robot_collisions_are_deduplicated():
    from brain.fleet_brain import robot_robot_collisions
    cols = {
        "R1": [{"t": 10.0, "other": "/World/Fleet/R2/chassis/geometry/body/body"},
               {"t": 30.0, "other": "/World/TestObstacles/box"}],
        "R2": [{"t": 10.02, "other": "/World/Fleet/R1/left_wheel/Collision"},
               {"t": 12.0, "other": "/World/Fleet/R1/chassis/geometry/body/body"}],
    }
    rr = robot_robot_collisions(cols, ["R1", "R2", "R3"])
    assert rr == [{"t": 10.0, "pair": ["R1", "R2"]}, {"t": 12.0, "pair": ["R1", "R2"]}]
