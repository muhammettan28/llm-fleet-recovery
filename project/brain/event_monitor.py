import math
from collections import deque

from .load_model import LoadModel
from .task_manager import RobotState, TaskManager

HEARTBEAT_TIMEOUT_S = 1.0
STUCK_WINDOW_S = 5.0
STUCK_DIST_M = 0.05


class EventMonitor:
    def __init__(self, load_model: LoadModel, heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S,
                 stuck_window_s: float = STUCK_WINDOW_S, stuck_dist_m: float = STUCK_DIST_M):
        self.lm = load_model
        self.hb_timeout = heartbeat_timeout_s
        self.stuck_window = stuck_window_s
        self.stuck_dist = stuck_dist_m
        self.last_heartbeat: dict[str, float] = {}
        self.overloaded: set[str] = set()
        self.stuck: set[str] = set()
        self.history: dict[str, deque] = {}
        self._unassigned_key = None

    def reset_progress(self, rid: str):
        self.history.pop(rid, None)

    def check(self, tm: TaskManager, t: float, alive: dict[str, bool]) -> list[dict]:
        events = []
        for rid, robot in tm.robots.items():
            if alive.get(rid, True):
                self.last_heartbeat[rid] = t
            if robot.state == RobotState.FAILED:
                continue

            if t - self.last_heartbeat.setdefault(rid, t) > self.hb_timeout:
                events.append({"type": "ROBOT_FAILED", "robot": rid, "t": round(t, 3),
                               "details": {"last_heartbeat": round(self.last_heartbeat[rid], 3)}})
                continue

            reasons = self.lm.overload_reasons(tm, rid, t)
            if reasons and rid not in self.overloaded:
                self.overloaded.add(rid)
                events.append({"type": "OVERLOAD", "robot": rid, "t": round(t, 3), "details": {"reasons": reasons}})
            elif not reasons:
                self.overloaded.discard(rid)

            hist = self.history.setdefault(rid, deque())
            hist.append((t, robot.pose[0], robot.pose[1]))
            while hist and t - hist[0][0] > self.stuck_window:
                hist.popleft()
            moving = robot.state == RobotState.MOVING and t - robot.t_state > self.stuck_window
            if moving and hist and t - hist[0][0] >= self.stuck_window * 0.95:
                moved = math.hypot(hist[-1][1] - hist[0][1], hist[-1][2] - hist[0][2])
                if moved < self.stuck_dist and rid not in self.stuck:
                    self.stuck.add(rid)
                    events.append({"type": "STUCK", "robot": rid, "t": round(t, 3),
                                   "details": {"moved_m": round(moved, 4), "window_s": self.stuck_window}})
                elif moved >= self.stuck_dist:
                    self.stuck.discard(rid)

        pending = sorted(tm.pending_tasks())
        free = sorted(rid for rid, r in tm.robots.items()
                      if r.state != RobotState.FAILED and alive.get(rid, True) and tm.load(rid) < self.lm.capacity)
        key = (tuple(pending), tuple(free)) if pending and free else None
        if key is not None and key != self._unassigned_key and not any(e["type"] == "ROBOT_FAILED" for e in events):
            events.append({"type": "UNASSIGNED", "robot": None, "t": round(t, 3),
                           "details": {"pending": pending, "free_robots": free}})
        self._unassigned_key = key
        return events
