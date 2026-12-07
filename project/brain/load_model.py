import math
from dataclasses import dataclass

from .grid_map import GridMap
from .task_manager import RobotState, TaskManager, TaskStatus


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class LoadModel:
    capacity: int = 3
    v_nom: float = 0.23
    w_nom: float = 1.0
    service_s: float = 1.0
    grid: GridMap | None = None

    def leg(self, x: float, y: float, yaw: float, gx: float, gy: float,
            mode: str = "safe") -> tuple[float, float, float]:
        if self.grid is None:
            d = math.hypot(gx - x, gy - y)
            head = math.atan2(gy - y, gx - x) if d > 1e-6 else yaw
            return abs(_wrap(head - yaw)) / self.w_nom + d / self.v_nom, head, d
        cells = self.grid.route(self.grid.to_cell(x, y), self.grid.to_cell(gx, gy), mode)
        if cells is None:
            return math.inf, yaw, math.inf
        pts = [(x, y)] + [self.grid.to_world(*c) for c in cells[1:-1]] + [(gx, gy)]
        turn, d, head = 0.0, 0.0, yaw
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if seg < 1e-6:
                continue
            h = math.atan2(by - ay, bx - ax)
            turn += abs(_wrap(h - head))
            head, d = h, d + seg
        return turn / self.w_nom + d / self.v_nom, head, d

    def schedule(self, tm: TaskManager, rid: str, t: float, extra_tasks=(),
                 modes: dict | None = None, exclude=()) -> list[tuple[str, float]]:
        r = tm.robots[rid]
        x, y, yaw = r.pose
        tt = t
        if r.state == RobotState.COMPLETED:
            tt += max(0.0, self.service_s - (t - r.t_state))
        tids = []
        if r.current_task and tm.tasks[r.current_task].status != TaskStatus.DONE:
            tids.append(r.current_task)
        tids += [q for q in r.queue if q not in exclude] + list(extra_tasks)
        out = []
        for tid in tids:
            task = tm.tasks[tid]
            legs = ([task.pickup] if tm.needs_pickup(tid) else []) + [task.goal]
            mode = (modes or {}).get(tid, task.route)
            for gx, gy in legs:
                dt, yaw, _ = self.leg(x, y, yaw, gx, gy, mode)
                tt += dt + self.service_s
                x, y = gx, gy
            out.append((tid, tt))
        return out

    def overload_reasons(self, tm: TaskManager, rid: str, t: float, extra_tasks=()) -> list[str]:
        reasons = []
        load = tm.load(rid) + len(extra_tasks)
        if load > self.capacity:
            reasons.append(f"capacity {load}>{self.capacity}")
        for tid, eta in self.schedule(tm, rid, t, extra_tasks):
            dl = tm.tasks[tid].deadline_s
            if dl is not None and eta > dl:
                reasons.append(f"deadline {tid} eta={eta:.1f}>{dl:.1f}")
        return reasons
