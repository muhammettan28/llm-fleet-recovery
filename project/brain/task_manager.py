from dataclasses import dataclass, field
from enum import Enum


class RobotState(str, Enum):
    IDLE = "IDLE"
    ASSIGNED = "ASSIGNED"
    MOVING = "MOVING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    ASSIGNED = "ASSIGNED"
    IN_PROGRESS = "IN_PROGRESS"
    DONE = "DONE"


ALLOWED = {
    RobotState.IDLE: {RobotState.ASSIGNED, RobotState.FAILED},
    RobotState.ASSIGNED: {RobotState.MOVING, RobotState.FAILED},
    RobotState.MOVING: {RobotState.COMPLETED, RobotState.FAILED},
    RobotState.COMPLETED: {RobotState.IDLE, RobotState.ASSIGNED, RobotState.FAILED},
    RobotState.FAILED: set(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class Task:
    id: str
    goal: tuple
    pickup: tuple | None = None
    route: str = "safe"
    kind: str = "delivery"
    rescue_of: str | None = None
    priority: int = 0
    deadline_s: float | None = None
    status: TaskStatus = TaskStatus.PENDING
    assigned_robot: str | None = None
    t_created: float = 0.0
    t_assigned: float | None = None
    t_moved: float | None = None
    t_started: float | None = None
    t_picked: float | None = None
    t_done: float | None = None
    n_reassignments: int = 0

    def to_dict(self):
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["status"] = self.status.value
        d["goal"] = list(self.goal)
        d["pickup"] = list(self.pickup) if self.pickup else None
        return d


@dataclass
class RobotRecord:
    id: str
    role: str = "active"
    removed: bool = False
    state: RobotState = RobotState.IDLE
    current_task: str | None = None
    queue: list = field(default_factory=list)
    t_state: float = 0.0
    pose: tuple = (0.0, 0.0, 0.0)


class TaskManager:
    def __init__(self):
        self.robots: dict[str, RobotRecord] = {}
        self.tasks: dict[str, Task] = {}
        self.events: list[dict] = []

    def add_robot(self, rid: str, role: str = "active", pose=(0.0, 0.0, 0.0)):
        self.robots[rid] = RobotRecord(rid, role=role, pose=tuple(pose))

    def add_task(self, tid: str, goal, t: float = 0.0, priority: int = 0, deadline_s: float | None = None,
                 pickup=None, kind: str = "delivery", rescue_of: str | None = None):
        self.tasks[tid] = Task(tid, tuple(goal), pickup=tuple(pickup) if pickup else None, priority=priority,
                               deadline_s=deadline_s, t_created=t, kind=kind, rescue_of=rescue_of)
        self._log(t, "task_created", task=tid, task_kind=kind, **({"rescue_of": rescue_of} if rescue_of else {}))

    def mark_removed(self, rid: str, t: float, by: str):
        self.robots[rid].removed = True
        self._log(t, "robot_removed", robot=rid, by=by)

    def update_pose(self, rid: str, x: float, y: float, yaw: float):
        self.robots[rid].pose = (x, y, yaw)

    def assign(self, tid: str, rid: str, t: float, route: str | None = None):
        task, robot = self.tasks[tid], self.robots[rid]
        if task.status != TaskStatus.PENDING:
            raise InvalidTransition(f"{tid} atanamaz: durum {task.status.value}")
        if robot.state == RobotState.FAILED:
            raise InvalidTransition(f"{tid} arızalı robota ({rid}) atanamaz")
        if task.assigned_robot is not None:
            task.n_reassignments += 1
        task.status, task.assigned_robot, task.t_assigned = TaskStatus.ASSIGNED, rid, t
        if route is not None:
            task.route = route
        robot.queue.append(tid)
        self._log(t, "task_assigned", task=tid, robot=rid, route=task.route)
        if robot.state == RobotState.IDLE:
            self._take_next(robot, t)

    def start(self, rid: str, t: float):
        robot = self.robots[rid]
        self._set_state(robot, RobotState.MOVING, t)
        task = self.tasks[robot.current_task]
        task.status, task.t_started = TaskStatus.IN_PROGRESS, t

    def pickup(self, rid: str, t: float):
        task = self.tasks[self.robots[rid].current_task]
        if task.pickup is None or task.status != TaskStatus.IN_PROGRESS or task.t_picked is not None:
            raise InvalidTransition(f"{task.id} için yükleme geçersiz")
        task.t_picked = t
        self._log(t, "task_picked", task=task.id, robot=rid)

    def needs_pickup(self, tid: str) -> bool:
        task = self.tasks[tid]
        return task.pickup is not None and task.t_picked is None

    def complete(self, rid: str, t: float):
        robot = self.robots[rid]
        self._set_state(robot, RobotState.COMPLETED, t)
        task = self.tasks[robot.current_task]
        task.status, task.t_done = TaskStatus.DONE, t
        self._log(t, "task_done", task=task.id, robot=rid)

    def release(self, rid: str, t: float):
        robot = self.robots[rid]
        if robot.state != RobotState.COMPLETED:
            raise InvalidTransition(f"{rid} release için COMPLETED olmalı, şu an {robot.state.value}")
        robot.current_task = None
        if robot.queue:
            self._take_next(robot, t)
        else:
            self._set_state(robot, RobotState.IDLE, t)

    def fail(self, rid: str, t: float) -> list[str]:
        robot = self.robots[rid]
        orphans = ([robot.current_task] if robot.current_task and
                   self.tasks[robot.current_task].status != TaskStatus.DONE else []) + list(robot.queue)
        self._set_state(robot, RobotState.FAILED, t)
        for tid in orphans:
            self.tasks[tid].status = TaskStatus.PENDING
            if self.tasks[tid].t_picked is not None:
                self.tasks[tid].t_picked = None
                self._log(t, "cargo_lost", task=tid, robot=rid)
            self._log(t, "task_orphaned", task=tid, robot=rid)
        robot.current_task, robot.queue = None, []
        return orphans

    def reassign(self, tid: str, rid_new: str, t: float, route: str | None = None):
        task = self.tasks[tid]
        old = self.robots[task.assigned_robot]
        if tid not in old.queue:
            raise InvalidTransition(f"{tid} {old.id} kuyruğunda değil (mevcut görev taşınamaz)")
        if self.robots[rid_new].state == RobotState.FAILED:
            raise InvalidTransition(f"{tid} arızalı robota ({rid_new}) taşınamaz")
        old.queue.remove(tid)
        task.status = TaskStatus.PENDING
        task.t_moved = t
        self._log(t, "task_moved", task=tid, frm=old.id, to=rid_new)
        self.assign(tid, rid_new, t, route=route)

    def activate(self, rid: str, t: float):
        robot = self.robots[rid]
        if robot.role != "spare":
            raise InvalidTransition(f"{rid} yedek değil (role={robot.role})")
        robot.role = "active"
        self._log(t, "spare_activated", robot=rid)

    def load(self, rid: str) -> int:
        r = self.robots[rid]
        current = 1 if r.current_task and self.tasks[r.current_task].status != TaskStatus.DONE else 0
        return current + len(r.queue)

    def pending_tasks(self) -> list[str]:
        return [tid for tid, t in self.tasks.items() if t.status == TaskStatus.PENDING]

    def current_goal(self, rid: str):
        tid = self.robots[rid].current_task
        return self.tasks[tid].goal if tid else None

    def all_done(self) -> bool:
        busy = {RobotState.ASSIGNED, RobotState.MOVING, RobotState.COMPLETED}
        return all(t.status == TaskStatus.DONE for t in self.tasks.values()) and \
            not any(r.state in busy for r in self.robots.values())

    def snapshot(self) -> dict:
        return {
            "robots": {rid: {"state": r.state.value, "role": r.role,
                             "position": [round(r.pose[0], 3), round(r.pose[1], 3)],
                             "task": r.current_task, "goal": list(self.current_goal(rid)) if r.current_task else None,
                             "queue": list(r.queue), "load": self.load(rid)}
                       for rid, r in self.robots.items()},
            "tasks": {tid: {"status": t.status.value, "kind": t.kind,
                            **({"rescue_of": t.rescue_of} if t.rescue_of else {}), "robot": t.assigned_robot, "goal": list(t.goal),
                            "pickup": list(t.pickup) if t.pickup else None, "picked": t.t_picked is not None,
                            "route": t.route,
                            "priority": t.priority, "deadline_s": t.deadline_s}
                      for tid, t in self.tasks.items()},
        }

    def _take_next(self, robot: RobotRecord, t: float):
        robot.current_task = robot.queue.pop(0)
        self._set_state(robot, RobotState.ASSIGNED, t, task=robot.current_task)

    def _set_state(self, robot: RobotRecord, new: RobotState, t: float, **extra):
        if new not in ALLOWED[robot.state]:
            raise InvalidTransition(f"{robot.id}: {robot.state.value} -> {new.value} geçersiz")
        self._log(t, "robot_state", robot=robot.id, frm=robot.state.value, to=new.value,
                  task=extra.get("task", robot.current_task))
        robot.state, robot.t_state = new, t

    def _log(self, t: float, kind: str, **data):
        self.events.append({"t": round(t, 3), "type": kind, **data})
