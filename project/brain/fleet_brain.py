import math
import time

from . import coordination
from .event_monitor import EventMonitor
from .grid_map import GridMap
from .traffic import Traffic
from .load_model import LoadModel
from .task_manager import RobotState, TaskManager, TaskStatus


ABLATIONS = {
    "traffic": "no cell reservation (robots may enter each other's cell; counted as a collision)",
    "bridge_mutex": "no one-robot rule on bridges (a bridge is an ordinary cell)",
    "corner": "no corner reservation on diagonal steps (crossing paths)",
    "deadlock": "no replanning or backing off in a deadlock (robots only wait)",
    "evacuation": "no pulling over and parking when the path is blocked",
    "keep_out": "no rescue lane or keep-out ring (the cells around a failed robot are open to all)",
    "ambulance": "no giving way and no traffic priority for the rescuer",
    "rescuer": "no rescuer robot (RS); the failed robot stays in the way",
    "spare": "no spare robot (R4)",
    "hazard_budget": "no hazard budget (direct routes unlimited)",
    "idle_yield": "idle robots (including the rescuer after a rescue) do not give way to waiting robots",
}


class FleetBrain:
    def __init__(self, scenario: dict, controller, service_time_s: float = 1.0, sample_dt: float = 0.2,
                 coordinator=None, load_model: LoadModel | None = None, monitor: EventMonitor | None = None):
        self.scenario = dict(scenario, failures=list(scenario.get("failures", [])))
        self.controller = controller
        self.service_time_s = service_time_s
        self.sample_dt = sample_dt
        self.grid = GridMap.from_dict(scenario["map"]) if scenario.get("map") else None
        self.tm = TaskManager()
        for rid, r in scenario["robots"].items():
            sx, sy, syaw = r["start"]
            self.tm.add_robot(rid, role=r.get("role", "active"), pose=(sx, sy, math.radians(syaw)))
        for task in scenario["tasks"]:
            self.tm.add_task(task["id"], task["goal"], t=0.0, priority=task.get("priority", 0),
                             deadline_s=task.get("deadline_s"), pickup=task.get("pickup"))
        self._initial_assignments = [(t["id"], t["robot"]) for t in scenario["tasks"] if t.get("robot")]
        self._started = False
        self.path_length = {rid: 0.0 for rid in scenario["robots"]}
        self._last_xy = {}
        self.timeline = []
        self._next_sample = 0.0
        self.t = 0.0
        self.lm = load_model or LoadModel(service_s=service_time_s, grid=self.grid)
        if self.grid is not None and self.lm.grid is None:
            self.lm.grid = self.grid
        self.path: dict[str, list] = {}
        self.idx: dict[str, int] = {}
        self.stops: dict[str, dict] = {}
        self.route_task: dict[str, str] = {}
        self.wait_until: dict[str, float] = {}
        self.ablate = set(scenario.get("_ablate", ()))
        self.keep_out_mode = scenario.get("_keep_out_mode", "lane_dyn")
        self.pending_lane: dict[str, list] = {}
        unknown = self.ablate - set(ABLATIONS)
        if unknown:
            raise ValueError(f"bilinmeyen ablasyon: {sorted(unknown)}")
        self.traffic = Traffic(self.grid, off=self.ablate) if self.grid is not None else None
        self.wait_since: dict[str, float | None] = {}
        self.next_replan: dict[str, float] = {}
        self.hold: dict[str, tuple] = {}
        self.traffic_wait = {rid: 0.0 for rid in scenario["robots"]}
        self.traffic_events: list[dict] = []
        self.has_rescuer = any(r.get("role") == "rescuer" for r in scenario["robots"].values())
        if self.traffic is not None:
            self.traffic.rescuers = {rid for rid, r in scenario["robots"].items() if r.get("role") == "rescuer"}
        self.rescue_until: dict[str, float] = {}
        self.repos: dict[str, list] = {}
        self.yield_for: dict[str, dict] = {}
        self.lane_check: dict[str, float] = {}
        self.repos_idx: dict[str, int] = {}
        self.repos_t: dict[str, float] = {}
        self.tow: dict[str, dict] = {}
        self.depart: dict[str, dict] = {}
        self._tow_events: list[dict] = []
        self.safe_cells = [tuple(c) for c in scenario.get("safe_cells", [])]
        zone = set(self.safe_cells)
        self.safe_inner = [c for c in self.safe_cells if self.grid is not None and not any(
            (c[0] + dc, c[1] + dr) not in zone and self.grid.inside(c[0] + dc, c[1] + dr)
            and self.grid.passable(c[0] + dc, c[1] + dr) for dc in (-1, 0, 1) for dr in (-1, 0, 1))] or self.safe_cells
        self._pending_events: list[dict] = []
        self._pending_decisions: list[tuple] = []
        self.decision_delay = True
        self.latency_scale = float(scenario.get("_latency_scale", 1.0))
        if scenario.get("_no_delay"):
            self.decision_delay = False
        self.zone_now: dict[str, str | None] = {rid: None for rid in scenario["robots"]}
        self.in_wall: dict[str, bool] = {rid: False for rid in scenario["robots"]}
        self.hazard_time = {rid: 0.0 for rid in scenario["robots"]}
        self.safety_events: list[dict] = []
        self._last_t = None
        self.monitor = monitor or EventMonitor(self.lm)
        self.coordinator = coordinator
        self.safety = coordination.SafetyContext(self.lm, scenario.get("hazard_budget"))
        if coordinator is not None and hasattr(coordinator, "safety"):
            coordinator.safety = self.safety
        self.detected_events: list[dict] = []
        self.decisions: list[dict] = []

    def tick(self, t: float, poses: dict, alive: dict | None = None) -> dict:
        self.t = t
        if not self._started:
            for tid, rid in self._initial_assignments:
                self.tm.assign(tid, rid, t)
            self._started = True

        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self._dt = dt
        poses = {rid: p for rid, p in poses.items() if not self.tm.robots[rid].removed}
        if self.traffic is not None:
            for rid, (x, y, _) in poses.items():
                self.traffic.occupy(rid, x, y)
        cmds = {}
        for rid, (x, y, yaw) in poses.items():
            self.tm.update_pose(rid, x, y, yaw)
            if rid in self._last_xy:
                lx, ly = self._last_xy[rid]
                self.path_length[rid] += math.hypot(x - lx, y - ly)
            self._last_xy[rid] = (x, y)

            robot = self.tm.robots[rid]
            v = w = 0.0
            if robot.state != RobotState.IDLE and rid in self.repos and rid not in self.yield_for:
                self._end_repos(rid)
            if rid in self.depart and self.grid is not None:
                dv = self._depart_step(rid, x, y, yaw, t)
                if dv is not None:
                    cmds[rid] = dv
                    self.traffic.update(rid, x, y)
                    continue
            if robot.state == RobotState.ASSIGNED:
                self.tm.start(rid, t)
            if robot.state == RobotState.MOVING:
                if self.grid is None:
                    gx, gy = self.tm.current_goal(rid)
                    v, w, reached = self.controller.compute(x, y, yaw, gx, gy)
                    if reached:
                        self.tm.complete(rid, t)
                        v = w = 0.0
                else:
                    v, w = self._yield_step(rid, x, y, yaw, t) if rid in self.yield_for else \
                        self._follow_route(rid, x, y, yaw, t)
                    if rid in self.tow and self.tow[rid]["phase"] == "tow":
                        v *= self.TOW_SPEED
                        w = max(-self.TOW_MAX_W, min(self.TOW_MAX_W, w))
                        blocker = self._hold_trailer_cells(rid)
                        if blocker is not None and t - self.tow[rid].get("blocked_since", t) >= 5.0 and \
                                self._sweep_clear(rid, blocker):
                            blocker = None
                        if blocker is not None:
                            v = w = 0.0
                            self.traffic.blocked_by[rid] = blocker
                            self.traffic_wait[rid] += self._dt
                            self.monitor.reset_progress(rid)
                            self._make_way_for_tow(rid, blocker, t)
                        else:
                            self.tow[rid].pop("blocked_since", None)
                        self._track_tow(rid, t)
                        if rid not in self.tow:
                            v = w = 0.0
            elif robot.state == RobotState.COMPLETED and t - robot.t_state >= self.service_time_s:
                self.tm.release(rid, t)
            if robot.state == RobotState.IDLE and rid in self.repos:
                v, w = self._reposition(rid, x, y, yaw, t)
            elif self.traffic is not None and robot.state != RobotState.MOVING:
                self.traffic.update(rid, x, y)
            cmds[rid] = (v, w)
            if self.grid is not None and robot.state != RobotState.FAILED:
                self._track_safety(rid, x, y, t, dt)

        for failed, lane in list(self.pending_lane.items()):
            rs = [r for r, rr in self.tm.robots.items() if rr.role == "rescuer" and rr.current_task == f"RESCUE_{failed}"]
            if self.tm.robots[failed].removed:
                del self.pending_lane[failed]
            elif rs:
                c = self.grid.to_cell(*self.tm.robots[rs[0]].pose[:2])
                if max(abs(c[0] - lane[0][0]), abs(c[1] - lane[0][1])) <= self.LANE_ACTIVATE_CELLS:
                    self.traffic.set_keep_out_cells(failed, lane)
                    del self.pending_lane[failed]
        for event in self.monitor.check(self.tm, t, alive or {}):
            self._handle(event, t)
            if event["type"] == "ROBOT_FAILED":
                cmds[event["robot"]] = (0.0, 0.0)
        while self._pending_events:
            self._handle(self._pending_events.pop(0), t)
        due = [d for d in self._pending_decisions if d[0] <= t]
        for d in due:
            self._pending_decisions.remove(d)
            self._apply_decision(d[1], t)

        if t >= self._next_sample:
            self.timeline.append([round(t, 2), {rid: [round(p[0], 3), round(p[1], 3), round(p[2], 3),
                                                      self.tm.robots[rid].state.value]
                                                for rid, p in poses.items()}])
            self._next_sample += self.sample_dt
        return cmds

    HAZARD_INSET_M = 0.05
    VIA_TOL_M = 0.12

    DEADLOCK_S = 4.0
    HOLD_S = 6.0

    def _plan_route(self, rid: str, x: float, y: float, t: float, avoid: frozenset = frozenset(),
                    start_cells: list | None = None) -> bool:
        tid = self.tm.robots[rid].current_task
        task = self.tm.tasks[tid]
        legs = ([(task.pickup, "pickup")] if self.tm.needs_pickup(tid) else []) + [(task.goal, "goal")]
        if rid in self.tow and self.tow[rid]["phase"] == "tow":
            legs = [(self.grid.to_world(*self.tow[rid]["target"]), "tow")]
        elif task.kind == "rescue" and not self.tm.robots[task.rescue_of].removed and \
                (self.route_task.get(rid) != tid or not self.path.get(rid)):
            new = self._rescue_goal(task.rescue_of, self.grid.to_cell(x, y))
            if new is not None:
                task.goal = self.grid.to_world(*new)
                legs = [(task.goal, "goal")]
        cells = start_cells or [self.grid.to_cell(x, y)]
        dock = self.tow[rid].get("dock_cell") if rid in self.tow and self.tow[rid]["phase"] == "tow" else None
        if dock is not None and not start_cells and cells[0] in self.traffic.mine.get(self.tow[rid]["failed"], ()) \
                and max(abs(dock[0] - cells[0][0]), abs(dock[1] - cells[0][1])) == 1:
            cells = [cells[0], dock]
        dead = self._failed_cells() - {cells[0]}
        if self.safe_cells and self.tm.robots[rid].role != "rescuer" and cells[0] not in self.safe_cells:
            avoid = frozenset(avoid) | frozenset(self.safe_cells)
        avoid = frozenset(avoid) | dead
        stops = {}
        for target, kind in legs:
            goal_cell = self._free_stop_cell(self.grid.to_cell(*target), dead)
            seg = self.grid.route(cells[-1], goal_cell, task.route, avoid, strict=avoid != dead)
            if seg is None:
                if not avoid:
                    self.tm.events.append({"t": round(t, 3), "type": "no_path", "robot": rid, "task": tid})
                    self.path[rid], self.stops[rid] = [], {}
                return False
            cells = cells + seg[1:]
            stops[len(cells) - 1] = kind
        self.path[rid], self.stops[rid], self.idx[rid], self.route_task[rid] = cells, stops, 0, tid
        if dock is not None:
            self.tow[rid].pop("dock_cell", None)
        return True

    def _blocking_failed(self, rid: str, x: float, y: float) -> list[str]:
        tid = self.tm.robots[rid].current_task
        if tid is None:
            return []
        task = self.tm.tasks[tid]
        legs = ([task.pickup] if self.tm.needs_pickup(tid) else []) + [task.goal]
        cells, cur = set(), self.grid.to_cell(x, y)
        for target in legs:
            seg = self.grid.route(cur, self.grid.to_cell(*target), task.route, frozenset()) or []
            cells |= set(seg)
            cur = seg[-1] if seg else cur
        return [r for r, cs in self.traffic.mine.items() if self.tm.robots[r].state == RobotState.FAILED and
                not self.tm.robots[r].removed and any(c in cells for c in cs if len(c) == 2)]

    def _failed_cells(self) -> frozenset:
        out = {c for r, cs in self.traffic.mine.items()
               if self.tm.robots[r].state == RobotState.FAILED for c in cs if len(c) == 2}
        return frozenset(c for c in out if self.grid.passable(*c))

    def _free_stop_cell(self, cell: tuple, dead: frozenset) -> tuple:
        if cell not in dead:
            return cell
        seen, frontier = {cell}, [cell]
        while frontier:
            nxt = []
            for c, r in frontier:
                for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
                    if n in seen or not self.grid.passable(*n):
                        continue
                    if n not in dead:
                        return n
                    seen.add(n)
                    nxt.append(n)
            frontier = nxt
        return cell

    def _conflict_key(self, rid: str, x: float, y: float, t: float):
        if self.keep_out_mode == "lane_zip" and self.tm.robots[rid].role != "rescuer":
            c = self.grid.to_cell(x, y)
            near = any(max(abs(c[0] - fc[0]), abs(c[1] - fc[1])) <= self.ZIP_CELLS for fc in self._failed_cells())
            if near:
                return (0, self.wait_since.get(rid) if self.wait_since.get(rid) is not None else t, rid)
        p = self._priority(rid)
        return (-1, *p) if p[0] == -math.inf else (0, *p) if self.keep_out_mode != "lane_zip" else (1, *p)

    def _priority(self, rid: str):
        if self.tm.robots[rid].role == "rescuer" and "ambulance" not in self.ablate:
            return (-math.inf, rid)
        tid = self.tm.robots[rid].current_task
        dl = self.tm.tasks[tid].deadline_s if tid else None
        return (dl if dl is not None else math.inf, rid)

    def _follow_route(self, rid: str, x: float, y: float, yaw: float, t: float) -> tuple[float, float]:
        g = self.grid
        if rid in self.traffic.lane_pass:
            ahead = self.path.get(rid, [])[self.idx.get(rid, 0): self.idx.get(rid, 0) + 4]
            if g.to_cell(x, y) not in self.traffic.keep_out and not any(c in self.traffic.keep_out for c in ahead):
                self.traffic.lane_pass.discard(rid)
        if rid in self.tow and self.tow[rid]["phase"] != "tow":
            return self._tow_step(rid, x, y, yaw, t)
        if self.route_task.get(rid) != self.tm.robots[rid].current_task:
            if not self._plan_route(rid, x, y, t):
                self.path[rid], self.stops[rid] = [], {}
                self.route_task[rid] = self.tm.robots[rid].current_task
                self.next_replan[rid] = t + self.DEADLOCK_S
        path, stops = self.path.get(rid, []), self.stops.get(rid, {})
        if not path and t >= self.next_replan.get(rid, 0.0):
            self.next_replan[rid] = t + self.DEADLOCK_S
            if not self._plan_route(rid, x, y, t) and self.tm.robots[rid].role != "rescuer":
                for f in self._blocking_failed(rid, x, y):
                    self._request_rescue(f, t, "path_blocked")
            path, stops = self.path.get(rid, []), self.stops.get(rid, {})
        if t < self.wait_until.get(rid, -1.0) or not path:
            self.traffic.update(rid, x, y)
            return 0.0, 0.0
        i = self.idx[rid]
        while i + 1 < len(path) and i not in stops:
            nx, ny = g.to_world(*path[i + 1])
            if math.hypot(nx - x, ny - y) < self.VIA_TOL_M:
                i += 1
                continue
            px, py = g.to_world(*path[i])
            if (i + 1) not in stops and (x - nx) * (nx - px) + (y - ny) * (ny - py) > 0 and \
                    math.hypot(nx - x, ny - y) < g.cell:
                i += 1
                continue
            break
        self.idx[rid] = i
        if i >= len(path) - 1 and not stops:
            if self.tm.robots[rid].role != "rescuer" and self._yield_to_rescuer(rid, x, y, t):
                return 0.0, 0.0
            if t >= self.next_replan.get(rid, 0.0):
                self.next_replan[rid] = t + self.DEADLOCK_S
                if self._plan_route(rid, x, y, t):
                    return 0.0, 0.0
                for f in self._blocking_failed(rid, x, y):
                    self._request_rescue(f, t, "path_blocked")
            self.traffic.update(rid, x, y)
            self.traffic_wait[rid] += self._dt
            self.monitor.reset_progress(rid)
            return 0.0, 0.0
        if rid in self.hold:
            h_idx, until = self.hold[rid]
            if i >= h_idx and t < until:
                self.traffic.update(rid, x, y)
                self.traffic_wait[rid] += self._dt
                self.monitor.reset_progress(rid)
                v, w, reached = self.controller.compute(x, y, yaw, *g.to_world(*path[h_idx]))
                return (0.0, 0.0) if reached else (v, w)
            if t >= until:
                del self.hold[rid]
        k = self.traffic.update(rid, x, y, path, i)
        if i in stops:
            return self._approach_stop(rid, x, y, yaw, t, i)
        if k == 0:
            return self._wait(rid, x, y, t)
        self.wait_since[rid] = None
        d0 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        m = i + 1
        while m < i + k and m not in stops and (path[m + 1][0] - path[m][0], path[m + 1][1] - path[m][1]) == d0:
            m += 1
        if m in stops:
            return self._approach_stop(rid, x, y, yaw, t, m)
        tx, ty = g.to_world(*path[m])
        v, w, _ = self.controller.compute(x, y, yaw, tx, ty)
        return v, w

    RESCUE_S = 5.0
    HITCH_BACK_M = 0.07
    TOW_GAP_M = 0.20
    TOW_SPEED = 0.5
    TOW_MAX_W = 0.4
    CLEAR_DIST_M = 0.75
    LANE_CELLS = 3
    LANE_ACTIVATE_CELLS = 4
    ZIP_CELLS = 2

    def _request_rescue(self, failed: str, t: float, reason: str):
        tid = f"RESCUE_{failed}"
        if not self.has_rescuer or tid in self.tm.tasks or self.tm.robots[failed].removed:
            return
        rs = [r for r, rr in self.tm.robots.items() if rr.role == "rescuer" and rr.state != RobotState.FAILED]
        src = self.grid.to_cell(*self.tm.robots[rs[0]].pose[:2]) if rs else None
        goal = self._rescue_goal(failed, src)
        if goal is None:
            if not any(e["type"] == "rescue_unreachable" and e["robot"] == failed for e in self.tm.events):
                self.tm.events.append({"t": round(t, 3), "type": "rescue_unreachable", "robot": failed,
                                       "reason": reason})
            return
        dead = self._failed_cells()
        self.tm.add_task(tid, self.grid.to_world(*goal), t=t, priority=10, kind="rescue", rescue_of=failed)
        self._after_rescue_request(failed, src, goal, dead, t, tid, reason)

    def _rescue_goal(self, failed: str, src):
        x, y, _ = self.tm.robots[failed].pose
        mine = {c for c in self.traffic.occupancy(x, y) if self.grid.passable(*c)} or {self.grid.to_cell(x, y)}
        dead = self._failed_cells() - {c for c in self.traffic.mine.get(failed, ()) if len(c) == 2} - mine
        cands = [(c[0] + dc, c[1] + dr) for c in mine for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        cands = [n for n in dict.fromkeys(cands) if self.grid.passable(*n) and n not in dead and n not in mine]
        busy = {c for r, cs in self.traffic.mine.items() if r != failed for c in cs if len(c) == 2}
        cands = [n for n in cands if n not in busy] or cands
        blocked = dead | mine
        if src is not None:
            reach = [n for n in cands if self.grid.route(src, n, "safe", blocked) is not None]
            cands = reach or cands
        if not cands:
            return None
        zone_d = {}
        if self.safe_cells:
            zt = min(self.safe_cells, key=lambda c: (c[0] + c[1], c))

            def to_zone(n):
                if n not in zone_d:
                    path = self.grid.route(n, zt, "safe", blocked)
                    zone_d[n] = self.grid.cell_path_length(path) if path else math.inf
                return zone_d[n]
            here = min(to_zone(c) for c in mine)
        def risk(n):
            app = self.grid.route(src, n, "safe", blocked) if src else [n]
            out = self.grid.route(n, zt, "safe", blocked) if self.safe_cells else None
            return len(self.grid.hazard_cells_on(app or [n])) + len(self.grid.hazard_cells_on((out or [n])[1:]))
        return min(cands, key=lambda n: (0 if not self.safe_cells or to_zone(n) < math.inf else 1,
                                         risk(n),
                                         0 if self.safe_cells and to_zone(n) < here else 1,
                                         self.grid.cell_path_length(self.grid.route(src, n, "safe", blocked) or [n] * 2)
                                         if src else 0, n))

    def _after_rescue_request(self, failed, src, goal, dead, t, tid, reason):
        if "keep_out" not in self.ablate:
            if self.keep_out_mode in ("lane_dyn", "lane_zip") and src is not None:
                self.pending_lane[failed] = (self.grid.route(src, goal, "safe", dead) or [goal])[-self.LANE_CELLS:]
            elif self.keep_out_mode == "lane" and src is not None:
                lane = (self.grid.route(src, goal, "safe", dead) or [goal])[-self.LANE_CELLS:]
                self.traffic.set_keep_out_cells(failed, lane)
            else:
                self.traffic.set_keep_out(failed)
        self._pending_events.append({"type": "RESCUE_NEEDED", "robot": failed, "t": round(t, 3),
                                     "details": {"task": tid, "reason": reason}})

    def pop_tow_events(self) -> list[dict]:
        out, self._tow_events = self._tow_events, []
        return out

    def _hitch_point(self, rid):
        x, y, yaw = self.tm.robots[rid].pose
        return x - self.HITCH_BACK_M * math.cos(yaw), y - self.HITCH_BACK_M * math.sin(yaw)

    def _tow_target(self, failed) -> tuple | None:
        held = {c for r, cs in self.traffic.mine.items() if r != failed for c in cs if len(c) == 2}
        free = [c for c in self.safe_cells if c not in held]
        parked = [self.grid.to_cell(*rr.pose[:2]) for rr in self.tm.robots.values() if rr.removed]
        if not self.safe_cells:
            return None
        if not parked:
            return min(free or self.safe_cells, key=lambda c: (c[0] + c[1], c))
        return max(free or self.safe_cells,
                   key=lambda c: (min(max(abs(c[0] - p[0]), abs(c[1] - p[1])) for p in parked), -(c[0] + c[1])))

    SWEEP_CLEAR_M = 0.30

    def _sweep_clear(self, rid, other) -> bool:
        g = self.grid
        pts = [self.tm.robots[self.tow[rid]["failed"]].pose[:2], self.tm.robots[rid].pose[:2]] + \
            [g.to_world(*c) for c in self.path.get(rid, [])[self.idx.get(rid, 0) + 1: self.idx.get(rid, 0) + 3]]
        ox, oy = self.tm.robots[other].pose[:2]

        def seg(a, b):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((ox - a[0]) * dx + (oy - a[1]) * dy) / L2))
            return math.hypot(a[0] + u * dx - ox, a[1] + u * dy - oy)
        return min(seg(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) >= self.SWEEP_CLEAR_M

    def _make_way_for_tow(self, rid, blocker, t):
        st = self.tow[rid]
        since = st.setdefault("blocked_since", t)
        if t - since < 2.0 or t < st.get("next_yield", 0.0):
            return
        st["next_yield"] = t + self.DEADLOCK_S
        br = self.tm.robots[blocker]
        bx, by, _ = br.pose
        if br.state == RobotState.IDLE:
            moved = blocker not in self.repos and self._move_aside(blocker, rid, t)
        else:
            others = frozenset(c for q, cs in self.traffic.mine.items() if q != blocker for c in cs if len(c) == 2)
            moved = self._back_off(blocker, bx, by, t, rid, others)
        if moved:
            self.traffic_events.append({"t": round(t, 3), "type": "traffic_yield_tow", "robot": blocker,
                                        "blocker": rid, "waited_s": round(t - since, 2)})

    def _hold_trailer_cells(self, rid) -> str | None:
        failed = self.tow[rid]["failed"]
        x, y, _ = self.tm.robots[rid].pose
        fx, fy, _ = self.tm.robots[failed].pose
        a, b = self.grid.to_cell(x, y), self.grid.to_cell(fx, fy)
        box = [(c, r) for c in range(min(a[0], b[0]), max(a[0], b[0]) + 1)
               for r in range(min(a[1], b[1]), max(a[1], b[1]) + 1)]
        own = set(self.traffic.occupancy(fx, fy))
        for c in own:
            h = self.traffic.holder.get(c)
            if h not in (None, failed) and self.grid.passable(*c):
                self.traffic.mine.get(h, set()).discard(c)
                self.traffic._take(failed, c)
                self.next_replan[h] = 0.0
            elif h is None and self.grid.passable(*c):
                self.traffic._take(failed, c)
        box = [c for c in box if c not in own]
        for c in box:
            h = self.traffic.holder.get(c)
            if h not in (None, rid, failed) and self.tm.robots[h].state != RobotState.FAILED:
                return h
        self.traffic.hold_cells(rid, box)
        return None

    DEPART_M = 0.25

    def _depart_step(self, rid, x, y, yaw, t):
        d = self.depart[rid]
        ahead = self.grid.to_cell(x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw))
        others = {c for q, cs in self.traffic.mine.items() if q != rid for c in cs if len(c) == 2}
        if math.hypot(x - d["x"], y - d["y"]) >= self.DEPART_M or t > d["until"] or \
                not self.grid.passable(*ahead) or ahead in others:
            del self.depart[rid]
            return None
        self.monitor.reset_progress(rid)
        return (0.1, 0.0)

    def _release_tow(self, rid, t):
        st = self.tow.pop(rid)
        self.traffic.towing.pop(rid, None)
        self._tow_events.append({"type": "release", "rescuer": rid, "failed": st["failed"], "t": round(t, 3)})
        self.tm.mark_removed(st["failed"], t, by=rid)
        fx, fy, _ = self.tm.robots[st["failed"]].pose
        for c in self.traffic.occupancy(fx, fy):
            if self.traffic.holder.get(c) in (None, rid, st["failed"]):
                if self.traffic.holder.get(c) == rid:
                    self.traffic.mine[rid].discard(c)
                self.traffic._take(st["failed"], c)
        x, y, _ = self.tm.robots[rid].pose
        self.depart[rid] = {"x": x, "y": y, "until": t + 6.0}
        return st

    TOW_BLOCKED_S = 30.0

    def _track_tow(self, rid, t):
        st = self.tow[rid]
        b = self.traffic.blocked_by.get(rid)
        if b is not None and b != st["failed"] and self.tm.robots[b].state == RobotState.FAILED:
            since = st.setdefault("failed_block_since", t)
            if t - since >= self.TOW_BLOCKED_S and not st.get("blocked_logged"):
                st["blocked_logged"] = True
                self.tm.events.append({"t": round(t, 3), "type": "tow_blocked", "robot": st["failed"], "by": rid,
                                       "blocker": b})
        else:
            st.pop("failed_block_since", None)
        fx, fy, _ = self.tm.robots[st["failed"]].pose
        parked_in_zone = any(rr.removed for rr in self.tm.robots.values())
        if self.grid.to_cell(fx, fy) in self.safe_inner and not parked_in_zone:
            self._release_tow(rid, t)
            self.path[rid], self.stops[rid] = [], {}
            self.tm.complete(rid, t)
            return
        if st.get("cleared") or "origin" not in st:
            return
        if math.hypot(fx - st["origin"][0], fy - st["origin"][1]) >= self.CLEAR_DIST_M:
            st["cleared"] = True
            self.tm.events.append({"t": round(t, 3), "type": "rescue_passage_cleared", "robot": st["failed"],
                                   "by": rid})

    def _tow_step(self, rid, x, y, yaw, t):
        st = self.tow[rid]
        fx, fy, _ = self.tm.robots[st["failed"]].pose
        self.traffic.update(rid, x, y)
        self.monitor.reset_progress(rid)
        if st["phase"] == "turn":
            want = math.atan2(y - fy, x - fx)
            err = math.atan2(math.sin(want - yaw), math.cos(want - yaw))
            st.setdefault("turn_t0", t)
            if abs(err) > 0.1 and t - st["turn_t0"] < 8.0:
                return 0.0, math.copysign(max(0.5, min(1.2, 2.0 * abs(err))), err)
            st["phase"], st["t0"] = "dock", t
        if st["phase"] == "dock":
            hx, hy = self._hitch_point(rid)
            if math.hypot(hx - fx, hy - fy) > self.TOW_GAP_M and t - st["t0"] < 8.0:
                return -0.08, 0.0
            st["phase"], st["until"] = "hitch", t + self.RESCUE_S
        if st["phase"] == "hitch":
            if t < st["until"]:
                return 0.0, 0.0
            hx, hy = self._hitch_point(rid)
            fyaw = self.tm.robots[st["failed"]].pose[2]
            ends = [(s_, fx + s_ * self.HITCH_BACK_M * math.cos(fyaw), fy + s_ * self.HITCH_BACK_M * math.sin(fyaw))
                    for s_ in (1, -1)]
            sgn, ex, ey = min(ends, key=lambda e: math.hypot(hx - e[1], hy - e[2]))
            st["towed_offset"] = sgn * self.HITCH_BACK_M
            st["length"] = round(math.hypot(hx - ex, hy - ey), 4)
            st["origin"] = (fx, fy)
            st["phase"], st["target"] = "tow", self._tow_target(st["failed"])
            self._tow_events.append({"type": "hitch", "rescuer": rid, "failed": st["failed"], "length": st["length"],
                                     "hitch_back": self.HITCH_BACK_M, "towed_offset": st["towed_offset"],
                                     "t": round(t, 3)})
            self.tm.events.append({"t": round(t, 3), "type": "rescue_hitched", "robot": st["failed"], "by": rid})
            self.traffic.towing[rid] = st["failed"]
            self.traffic.clear_keep_out(st["failed"])
            self.pending_lane.pop(st["failed"], None)
            if not self._plan_route(rid, x, y, t):
                self.path[rid], self.stops[rid] = [], {}
                self.next_replan[rid] = t + self.DEADLOCK_S
            return 0.0, 0.0
        return 0.0, 0.0

    def _approach_stop(self, rid, x, y, yaw, t, m):
        tx, ty = self.grid.to_world(*self.path[rid][m])
        v, w, reached = self.controller.compute(x, y, yaw, tx, ty)
        if not reached:
            return v, w
        task = self.tm.tasks[self.tm.robots[rid].current_task]
        if task.kind == "rescue" and self.stops[rid].get(m) == "goal" and rid not in self.tow:
            self.tow[rid] = {"failed": task.rescue_of, "phase": "turn", "task": task.id,
                             "dock_cell": self.grid.to_cell(x, y)}
            return self._tow_step(rid, x, y, yaw, t)
        if self.stops[rid].get(m) == "tow" and rid in self.tow:
            self._release_tow(rid, t)
        elif rid in self.tow:
            self.path[rid], self.stops[rid] = [], {}
            self.next_replan[rid] = t
            return 0.0, 0.0
        self.idx[rid] = m
        kind = self.stops[rid].pop(m)
        if kind == "pickup":
            self.tm.pickup(rid, t)
            self.wait_until[rid] = t + self.service_time_s
            self.monitor.reset_progress(rid)
        else:
            self.tm.complete(rid, t)
        return 0.0, 0.0

    def _wait(self, rid, x, y, t):
        self.traffic_wait[rid] += self._dt
        self.monitor.reset_progress(rid)
        if self.wait_since.get(rid) is None:
            self.wait_since[rid] = t
            return 0.0, 0.0
        if self.tm.robots[rid].role != "rescuer" and t - self.wait_since[rid] > 1.0 and \
                self._yield_to_rescuer(rid, x, y, t):
            return 0.0, 0.0
        blocker = self.traffic.blocked_by.get(rid)
        if blocker is not None and "idle_yield" not in self.ablate and t - self.wait_since[rid] > 1.0 and \
                blocker not in self.repos and self.tm.robots[blocker].state == RobotState.IDLE and \
                not self.tm.robots[blocker].removed and self._move_aside(blocker, rid, t):
            self.traffic_events.append({"t": round(t, 3), "type": "traffic_idle_yield", "robot": blocker,
                                        "blocker": rid, "waited_s": round(t - self.wait_since[rid], 2)})
        if self.tm.robots[rid].role != "rescuer" and rid not in self.traffic.lane_pass and \
                (self.grid.to_cell(x, y) in self.traffic.keep_out or blocker in self.traffic.keep_out.values()) and \
                t >= self.lane_check.get(rid, 0.0) and (self.lane_check.__setitem__(rid, t + 1.0) or True) and \
                self._needs_lane(rid, x, y):
            self.traffic.lane_pass.add(rid)
            self.next_replan[rid] = 0.0
            self.traffic_events.append({"t": round(t, 3), "type": "traffic_lane_pass", "robot": rid,
                                        "blocker": blocker, "waited_s": round(t - self.wait_since[rid], 2)})
            self.wait_since[rid] = None
            return 0.0, 0.0
        if self.tm.robots[rid].role != "rescuer" and self.grid.to_cell(x, y) in self.traffic.keep_out \
                and t >= self.next_replan.get(rid, 0.0):
            owner = self.traffic.keep_out[self.grid.to_cell(x, y)]
            others = frozenset(c for q, cs in self.traffic.mine.items() if q != rid for c in cs if len(c) == 2) \
                | frozenset(self.traffic.keep_out)
            self.next_replan[rid] = t + 1.0
            if self._back_off(rid, x, y, t, owner, others):
                self.traffic_events.append({"t": round(t, 3), "type": "traffic_leave_keep_out", "robot": rid,
                                            "blocker": owner, "waited_s": 0.0})
                self.wait_since[rid] = None
                return 0.0, 0.0
        waited = t - self.wait_since[rid]
        if waited >= self.DEADLOCK_S and self._rescuer_yield(rid, t):
            return 0.0, 0.0
        if waited < self.DEADLOCK_S or t < self.next_replan.get(rid, 0.0):
            return 0.0, 0.0
        blocker = self.traffic.blocked_by.get(rid)
        static = blocker is None or self.tm.robots[blocker].state != RobotState.MOVING or self._parked(blocker) or \
            self.wait_since.get(blocker) is not None and blocker not in self._waiting_on(rid)
        if not (static or self._conflict_key(rid, x, y, t) > self._conflict_key(blocker, x, y, t) or
                waited > 3 * self.DEADLOCK_S):
            return 0.0, 0.0
        if "deadlock" in self.ablate:
            self.next_replan[rid] = t + self.DEADLOCK_S
            if blocker is not None and self.tm.robots[blocker].state == RobotState.FAILED:
                self._request_rescue(blocker, t, "path_blocked")
            return 0.0, 0.0
        self.next_replan[rid] = t + self.DEADLOCK_S
        others = frozenset(c for r, cs in self.traffic.mine.items() if r != rid for c in cs if len(c) == 2) | \
            frozenset(self.traffic.bridge_cells_held_by_others(rid)) | \
            (frozenset(self.traffic.keep_out) if self.tm.robots[rid].role != "rescuer" else frozenset())
        cur = self.grid.to_cell(x, y)
        ok = self._plan_route(rid, x, y, t, avoid=others)
        how = "replan"
        if not ok and blocker is not None and rid not in self.tow and \
                self._back_off(rid, x, y, t, blocker, others):
            ok, how = True, "back_off"
        if not ok and blocker is not None and self.tm.robots[blocker].state == RobotState.FAILED and \
                self.tm.robots[rid].role != "rescuer" and rid not in self.traffic.lane_pass and \
                blocker in self.traffic.keep_out.values() and self._plan_route(rid, x, y, t):
            self.traffic.lane_pass.add(rid)
            ok, how = True, "lane_pass"
        if not ok and blocker is not None and self.tm.robots[blocker].state == RobotState.FAILED:
            if not any(e["type"] == "path_blocked_by_failed" and e["robot"] == rid and e["blocker"] == blocker
                       for e in self.traffic_events):
                self.traffic_events.append({"t": round(t, 3), "type": "path_blocked_by_failed", "robot": rid,
                                            "blocker": blocker, "task": self.tm.robots[rid].current_task})
                self.tm.events.append({"t": round(t, 3), "type": "path_blocked_by_failed", "robot": rid,
                                       "blocker": blocker, "task": self.tm.robots[rid].current_task})
            self._request_rescue(blocker, t, "path_blocked")
        self.traffic_events.append({"t": round(t, 3), "type": "traffic_" + (how if ok else "stuck"),
                                    "robot": rid, "blocker": blocker, "waited_s": round(waited, 2)})
        if ok:
            self.wait_since[rid] = None
        return 0.0, 0.0

    def _back_off(self, rid, x, y, t, blocker, others) -> bool:
        cur = self.grid.to_cell(x, y)
        bpath = self.path.get(blocker, [])
        bnext = set(bpath[self.idx.get(blocker, 0): self.idx.get(blocker, 0) + 10])
        bx, by = self.tm.robots[blocker].pose[:2]
        cands = [(cur[0] + dc, cur[1] + dr) for dc in (-1, 0, 1) for dr in (-1, 0, 1) if dc or dr]
        safe_only = self.tm.tasks[self.tm.robots[rid].current_task].route == "safe"
        fc = self._failed_cells()
        cands = [n for n in cands if self.grid.passable(*n) and n not in others and n not in bnext
                 and not (safe_only and self.grid.get(*n) == "H")
                 and (n[0] == cur[0] or n[1] == cur[1] or
                      (self.grid.passable(n[0], cur[1]) and self.grid.passable(cur[0], n[1]) and
                       (n[0], cur[1]) not in fc and (cur[0], n[1]) not in fc))]
        cands.sort(key=lambda n: (-math.hypot(self.grid.to_world(*n)[0] - bx, self.grid.to_world(*n)[1] - by), n))
        for n in cands:
            if self._plan_route(rid, x, y, t, start_cells=[cur, n]):
                self.hold[rid] = (1, t + self.HOLD_S)
                return True
        if cands and "evacuation" not in self.ablate:
            self.path[rid], self.stops[rid], self.idx[rid] = [cur, cands[0]], {}, 0
            self.route_task[rid] = self.tm.robots[rid].current_task
            self.next_replan[rid] = t + self.DEADLOCK_S
            self.traffic_events.append({"t": round(t, 3), "type": "traffic_evacuate", "robot": rid,
                                        "blocker": blocker, "waited_s": 0.0})
            return True
        return False

    def _yield_to_rescuer(self, rid, x, y, t) -> bool:
        if "ambulance" in self.ablate:
            return False
        for r, rr in self.tm.robots.items():
            if rr.role == "rescuer" and self.traffic.blocked_by.get(r) == rid and rr.state == RobotState.MOVING:
                others = frozenset(c for q, cs in self.traffic.mine.items() if q != rid for c in cs if len(c) == 2)
                if self._back_off(rid, x, y, t, r, others):
                    self.traffic_events.append({"t": round(t, 3), "type": "traffic_yield_rescuer", "robot": rid,
                                                "blocker": r, "waited_s": 0.0})
                    self.wait_since[rid] = None
                    return True
                if rid not in self.yield_for and self._move_aside(rid, r, t, depth=10):
                    self.yield_for[rid] = {"waiter": r, "t0": t, "until": t + self.YIELD_MAX_S}
                    self.traffic_events.append({"t": round(t, 3), "type": "traffic_yield_rescuer_retreat",
                                                "robot": rid, "blocker": r, "waited_s": 0.0})
                    self.wait_since[rid] = None
                    return True
        return False

    def _needs_lane(self, rid, x, y) -> bool:
        tid = self.tm.robots[rid].current_task
        if tid is None:
            return False
        task = self.tm.tasks[tid]
        target = self.grid.to_cell(*(task.pickup if self.tm.needs_pickup(tid) else task.goal))
        cur = self.grid.to_cell(x, y)
        dead = self._failed_cells() - {cur}
        ko = frozenset(self.traffic.keep_out) - {cur}
        if self.grid.route(cur, target, task.route, dead | ko, strict=True) is not None:
            return False
        return self.grid.route(cur, target, task.route, dead) is not None

    YIELD_MAX_S = 30.0

    def _rescuer_yield(self, rid, t) -> bool:
        if self.tm.robots[rid].role != "rescuer" or rid in self.tow or rid in self.yield_for or "deadlock" in self.ablate:
            return False
        b = self.traffic.blocked_by.get(rid)
        if b is None or self.tm.robots[b].state == RobotState.FAILED or self.traffic.blocked_by.get(b) != rid or \
                self.wait_since.get(b) is None or t - self.wait_since[b] < self.DEADLOCK_S:
            return False
        if not self._move_aside(rid, b, t, depth=8):
            return False
        self.yield_for[rid] = {"waiter": b, "t0": t, "until": t + self.YIELD_MAX_S}
        self.wait_since[rid] = None
        self.traffic_events.append({"t": round(t, 3), "type": "traffic_rescuer_yield", "robot": rid, "blocker": b,
                                    "waited_s": 0.0})
        return True

    def _yield_step(self, rid, x, y, yaw, t):
        self.monitor.reset_progress(rid)
        yf = self.yield_for[rid]
        b = self.tm.robots[yf["waiter"]]
        gone = self.traffic.blocked_by.get(yf["waiter"]) is None and \
            math.hypot(b.pose[0] - x, b.pose[1] - y) >= 1.5 and t - yf["t0"] >= 3.0
        if t >= yf["until"] or b.state != RobotState.MOVING or b.removed or gone:
            del self.yield_for[rid]
            self._end_repos(rid)
            self.path[rid], self.stops[rid] = [], {}
            self.next_replan[rid] = t
            self.traffic.update(rid, x, y)
            return 0.0, 0.0
        if rid in self.repos:
            return self._reposition(rid, x, y, yaw, t)
        self.traffic.update(rid, x, y)
        return 0.0, 0.0

    REPOS_MAX_S = 15.0

    def _move_aside(self, rid: str, waiter: str, t: float, depth: int = 6) -> bool:
        g = self.grid
        cur = g.to_cell(*self.tm.robots[rid].pose[:2])
        wpath, widx = self.path.get(waiter, []), self.idx.get(waiter, 0)
        ahead = set(wpath[widx: widx + 12]) | {g.to_cell(*self.tm.robots[waiter].pose[:2])}
        others = {c for q, cs in self.traffic.mine.items() if q != rid for c in cs if len(c) == 2} | \
            set(self.traffic.keep_out) | set(self._failed_cells())
        parent, frontier = {cur: None}, [cur]
        for _ in range(depth):
            nxt = []
            for c in frontier:
                for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
                    if n in parent or not g.passable(*n) or n in others or g.get(*n) == "H":
                        continue
                    parent[n] = c
                    if n not in ahead and g.bridge_of(n) is None:
                        path = [n]
                        while parent[path[-1]] is not None:
                            path.append(parent[path[-1]])
                        self.repos[rid], self.repos_idx[rid], self.repos_t[rid] = path[::-1], 0, t
                        return True
                    nxt.append(n)
            frontier = nxt
        return False

    def _end_repos(self, rid: str):
        for d in (self.repos, self.repos_idx, self.repos_t):
            d.pop(rid, None)

    def _reposition(self, rid, x, y, yaw, t):
        g, path = self.grid, self.repos[rid]
        if t - self.repos_t[rid] > self.REPOS_MAX_S:
            self._end_repos(rid)
            self.traffic.update(rid, x, y)
            return 0.0, 0.0
        i = self.repos_idx[rid]
        while i + 1 < len(path) and math.hypot(g.to_world(*path[i + 1])[0] - x,
                                               g.to_world(*path[i + 1])[1] - y) < self.VIA_TOL_M:
            i += 1
        self.repos_idx[rid] = i
        if i >= len(path) - 1:
            v, w, reached = self.controller.compute(x, y, yaw, *g.to_world(*path[-1]))
            if reached:
                self._end_repos(rid)
                self.traffic.update(rid, x, y)
                return 0.0, 0.0
            self.traffic.update(rid, x, y, path, i)
            return v, w
        if self.traffic.update(rid, x, y, path, i) == 0:
            return 0.0, 0.0
        return self.controller.compute(x, y, yaw, *g.to_world(*path[i + 1]))[:2]

    def _parked(self, rid) -> bool:
        p = self.path.get(rid)
        return bool(p) and self.idx.get(rid, 0) >= len(p) - 1 and not self.stops.get(rid)

    def _waiting_on(self, rid):
        return {r for r, b in self.traffic.blocked_by.items() if b == rid}

    def _track_safety(self, rid: str, x: float, y: float, t: float, dt: float):
        zone = self.grid.zone_at(x, y, inset=self.HAZARD_INSET_M)
        if zone:
            self.hazard_time[rid] += dt
            if zone != self.zone_now[rid]:
                self.safety_events.append({"t": round(t, 3), "type": "hazard_entry", "robot": rid, "zone": zone})
        self.zone_now[rid] = zone
        wall = self.grid.is_wall_xy(x, y)
        if wall and not self.in_wall[rid]:
            self.safety_events.append({"t": round(t, 3), "type": "wall_intrusion", "robot": rid,
                                       "pos": [round(x, 3), round(y, 3)]})
        self.in_wall[rid] = wall

    def safety_summary(self) -> dict:
        if self.grid is None:
            return {}
        entries = [e for e in self.safety_events if e["type"] == "hazard_entry"]
        removed = [e for e in self.tm.events if e["type"] == "robot_removed"]
        t_fail = {f["robot"]: f["t"] for f in self.scenario["failures"]}
        rescues = [{"robot": e["robot"], "by": e["by"], "t_removed": e["t"],
                    "rescue_time_s": round(e["t"] - t_fail[e["robot"]], 3) if e["robot"] in t_fail else None}
                   for e in removed]
        fuel = round(sum(self.path_length.values()), 2)
        return {"rescues": rescues, "n_rescues": len(rescues),
                "n_rescue_requests": sum(1 for x in self.tm.tasks.values() if x.kind == "rescue"),
                "rescue_time_max_s": max((r["rescue_time_s"] or 0 for r in rescues), default=None),
                "fuel_m": fuel,
                "hazard_entries": len(entries),
                "hazard_entries_per_robot": {rid: sum(1 for e in entries if e["robot"] == rid)
                                             for rid in self.scenario["robots"]},
                "hazard_time_s": round(sum(self.hazard_time.values()), 3),
                "wall_intrusions": sum(1 for e in self.safety_events if e["type"] == "wall_intrusion"),
                "traffic_wait_s": round(sum(self.traffic_wait.values()), 2),
                "traffic_replans": sum(1 for e in self.traffic_events if e["type"] != "traffic_stuck"),
                "traffic_stuck": sum(1 for e in self.traffic_events if e["type"] == "traffic_stuck"),
                "paths_blocked_by_failed": sum(1 for e in self.traffic_events
                                               if e["type"] == "path_blocked_by_failed"),
                "hazard_budget": self.safety.budget,
                "hazard_crossings_planned": self.safety.used,
                "direct_routes": sum(1 for e in self.tm.events
                                     if e["type"] == "task_assigned" and e.get("route") == "direct"),
                "hazard_deaths": sum(1 for f in self.scenario["failures"] if f.get("type") == "hazard")}

    def _handle(self, event: dict, t: float):
        self.detected_events.append(event)
        self.tm.events.append({"t": round(t, 3), "type": "event_detected", "event": event["type"],
                               "robot": event["robot"], "details": event.get("details", {})})
        if event["type"] == "ROBOT_FAILED":
            event["orphans"] = self.tm.fail(event["robot"], t)
            if self.traffic is not None:
                self.traffic.mark_dead(event["robot"])
                self.traffic.towing.pop(event["robot"], None)
                cells = {c for c in self.traffic.mine.get(event["robot"], ()) if len(c) == 2}
                if any(self.grid.bridge_of(c) for c in cells):
                    self._request_rescue(event["robot"], t, "failed_on_bridge")
        if self.coordinator is None:
            return
        hybrid = getattr(self.coordinator, "hybrid", False)
        if hybrid:
            fast = self.coordinator.fallback.decide(event, self.tm, t)
            if fast.get("assignments") or fast.get("activate"):
                self._apply_decision({"t": round(t, 3), "event": event, "coordinator": f"{self.coordinator.fallback.name}_fast",
                                      "decision": fast, "decision_latency_s": 0.0, "llm": None,
                                      "apply_delay_s": 0.0, "layer": "fast"}, t)
                if self.decisions[-1].get("valid") is False:
                    safe = dict(fast, assignments=[dict(a, route="safe") for a in fast.get("assignments", [])])
                    self._apply_decision({"t": round(t, 3), "event": event, "coordinator": f"{self.coordinator.fallback.name}_fast",
                                          "decision": safe, "decision_latency_s": 0.0, "llm": None,
                                          "apply_delay_s": 0.0, "layer": "fast_safe"}, t)
        if event["type"] == "UNASSIGNED" and self._pending_decisions and not hybrid:
            self.monitor._unassigned_key = None
            return
        t0 = time.perf_counter()
        decision = self.coordinator.decide(event, self.tm, t)
        latency = time.perf_counter() - t0
        record = {"t": round(t, 3), "event": event, "coordinator": self.coordinator.name, "decision": decision,
                  "decision_latency_s": round(latency, 6), "llm": getattr(self.coordinator, "last_llm_info", None)}
        delay = sum(c["latency_s"] for c in (record["llm"] or {}).get("calls", [])) / self.latency_scale \
            if self.decision_delay and record["llm"] else 0.0
        record["apply_delay_s"] = round(delay, 3)
        if delay <= 0:
            self._apply_decision(record, t)
        else:
            self._pending_decisions.append((t + delay, record))

    def _validate(self, decision: dict, record: dict, t: float) -> list[str]:
        llm = record.get("llm")
        hyst = getattr(self.coordinator, "hysteresis_s", None) if llm and not llm.get("fallback") else None
        return coordination.validate(decision, self.tm, self.lm.capacity, self.safety, hysteresis_s=hyst, now=t)

    def _apply_decision(self, record: dict, t: float):
        decision = record["decision"]
        errors = self._validate(decision, record, t)
        if errors and record.get("apply_delay_s"):
            def stale(a):
                task = self.tm.tasks.get(a.get("task"))
                return task is not None and (task.status in (TaskStatus.IN_PROGRESS, TaskStatus.DONE) or
                                             (task.assigned_robot == a.get("robot") and
                                              task.status == TaskStatus.ASSIGNED))
            dropped = [a for a in decision.get("assignments", []) if stale(a)]
            if dropped:
                decision = dict(decision, assignments=[a for a in decision["assignments"] if a not in dropped])
                record["decision"], record["stale_dropped"] = decision, dropped
                errors = self._validate(decision, record, t)
        if errors and record.get("apply_delay_s") and getattr(self.coordinator, "hybrid", False):
            keep = []
            for a in decision.get("assignments", []):
                if not self._validate({"assignments": keep + [a], "activate": decision.get("activate", [])},
                                      record, t):
                    keep.append(a)
            record["dropped_invalid"] = [a for a in decision.get("assignments", []) if a not in keep]
            decision = dict(decision, assignments=keep)
            record["decision"] = decision
            errors = self._validate(decision, record, t)
        if errors and record.get("apply_delay_s"):
            record["stale_errors"] = errors
            fb = getattr(self.coordinator, "fallback", None)
            if fb is not None:
                decision = fb.decide(record["event"], self.tm, t)
                decision["reason"] = "[C0 fallback: karar bayatladı] " + decision.get("reason", "")
                record["decision"] = decision
                errors = self._validate(decision, record, t)
        llm = record.get("llm")
        if errors and all(e.startswith("tehlike bütçesi aşımı") for e in errors) and \
                (llm is None or llm.get("fallback") or record.get("stale_errors")) and decision.get("assignments"):
            safe = dict(decision, assignments=[dict(a, route="safe") for a in decision.get("assignments", [])])
            if not self._validate(safe, record, t):
                record["budget_safe_retry"], record["decision"], decision, errors = errors, safe, safe, []
        if not errors and getattr(self.coordinator, "guard", False) and llm and not llm.get("fallback"):
            decision, rejected = coordination.improvement_guard(decision, self.tm, self.lm, t)
            record["decision"], record["guard_rejected"] = decision, rejected
        record["valid"], record["errors"], record["t_applied"] = not errors, errors, round(t, 3)
        if not errors:
            record["hazard_crossings_planned"] = coordination.planned_crossings(decision, self.tm, self.safety)
            self.safety.used += record["hazard_crossings_planned"]
            coordination.apply(decision, self.tm, t)
        self.decisions.append(record)

    def done(self) -> bool:
        return self._started and self.tm.all_done() and not self._pending_decisions

    def report(self, collisions: dict | None = None, extra: dict | None = None) -> dict:
        rep = build_report(self.scenario, self.tm, self.path_length, self.timeline, self.t, collisions, extra,
                           decisions=self.decisions, detected_events=self.detected_events)
        llm = [d["llm"] for d in self.decisions if d.get("llm")]
        if llm:
            calls = [c for i in llm for c in i["calls"]]
            rep["summary"].update({
                "llm_model": llm[0]["model"], "llm_prompt": llm[0]["prompt"],
                "llm_decisions": len(llm), "llm_calls": len(calls),
                "llm_first_valid": sum(1 for i in llm if i["first_valid"]),
                "llm_repaired": sum(1 for i in llm if i["repaired"]),
                "llm_fallbacks": sum(1 for i in llm if i["fallback"]),
                "llm_infra_errors": sum(1 for i in llm if i["infra_error"]),
                "llm_deadline_exceeded": sum(1 for i in llm if i.get("deadline_exceeded")),
                "llm_budget_exceeded": sum(1 for i in llm if i.get("budget_exceeded")),
                "llm_stale": sum(1 for d in self.decisions if d.get("stale_errors")),
                "llm_guard_rejected": sum(len(d.get("guard_rejected", [])) for d in self.decisions),
                "llm_unnecessary_rejections": sum(i.get("unnecessary_rejection", 0) for i in llm),
                "llm_latency_total_s": round(sum(c["latency_s"] for c in calls), 2),
                "llm_latency_mean_s": round(sum(c["latency_s"] for c in calls) / len(calls), 2) if calls else None,
                "llm_tokens_in": sum(c["prompt_tokens"] for c in calls),
                "llm_decode_tps_median": (sorted(c["decode_tps"] for c in calls if c.get("decode_tps"))
                                          or [None])[len([c for c in calls if c.get("decode_tps")]) // 2],
                "llm_tokens_out_per_call_median": sorted(c["output_tokens"] for c in calls)[len(calls) // 2]
                if calls else None,
                "llm_cache_hits": sum(1 for c in calls if c.get("cached")),
                "latency_scale": self.latency_scale,
                "llm_tokens_out": sum(c["output_tokens"] for c in calls),
            })
        if self.grid is not None:
            rep["summary"].update(self.safety_summary())
            rep["summary"]["tier"] = self.scenario.get("tier")
            rep["summary"]["complexity"] = self.scenario.get("complexity", {}).get("score")
            rep["safety_events"] = self.safety_events
            rep["traffic_events"] = self.traffic_events
        return rep


def robot_robot_collisions(collisions: dict, robot_ids, window_s: float = 0.5) -> list[dict]:
    raw = []
    for rid, evs in collisions.items():
        for e in evs:
            other = next((o for o in robot_ids if o != rid and f"/{o}/" in e.get("other", "")), None)
            if other:
                raw.append((e["t"], tuple(sorted((rid, other)))))
    merged = []
    for t, pair in sorted(raw):
        if merged and merged[-1]["pair"] == list(pair) and t - merged[-1]["t"] <= window_s:
            continue
        merged.append({"t": t, "pair": list(pair)})
    return merged


def failure_recovery_from_events(failures: list[dict], events: list[dict]) -> list[dict]:
    out = []
    for f in failures:
        rid, t_fail = f["robot"], f["t"]
        det = next((e for e in events if e["type"] == "event_detected" and e["event"] == "ROBOT_FAILED"
                    and e["robot"] == rid), None)
        orphans = [e["task"] for e in events if e["type"] == "task_orphaned" and e["robot"] == rid]
        t_det = det["t"] if det else None
        first_assign, last_assign, started, done = {}, {}, {}, {}
        for e in events:
            tid = e.get("task")
            if tid not in orphans or t_det is None or e["t"] < t_det:
                continue
            if e["type"] == "task_assigned" and e["robot"] != rid:
                first_assign.setdefault(tid, e["t"])
                last_assign[tid] = e["t"]
            elif e["type"] == "robot_state" and e["to"] == "MOVING" and e["robot"] != rid:
                started.setdefault(tid, e["t"])
            elif e["type"] == "task_done":
                done[tid] = e["t"]

        def span(d):
            return round(max(d[o] for o in orphans) - t_fail, 3) if orphans and all(o in d for o in orphans) else None

        t_reassign = min(first_assign.values()) if first_assign else None
        out.append({
            "robot": rid, "t_fail": t_fail, "t_detect": t_det,
            "detection_latency_s": round(t_det - t_fail, 3) if t_det is not None else None,
            "orphans": orphans, "t_reassign": t_reassign,
            "reassignment_latency_s": round(t_reassign - t_det, 3) if t_reassign is not None else None,
            "recovery_time_s": span(started),
            "plan_restored_s": span(last_assign),
            "orphans_delivered_s": span(done),
            "orphan_start_s": {o: round(started[o] - t_fail, 3) for o in orphans if o in started},
            "recovered": (span(started) is not None) if orphans else None,
        })
    return out


def recovery_metrics(scenario: dict, tm, decisions: list[dict], detected_events: list[dict]) -> dict:
    return {
        "failures": failure_recovery_from_events(scenario.get("failures", []), tm.events),
        "overload_events": [{"t": e["t"], "robot": e["robot"], "reasons": e["details"]["reasons"]}
                            for e in detected_events if e["type"] == "OVERLOAD"],
        "stuck_events": [{"t": e["t"], "robot": e["robot"]} for e in detected_events if e["type"] == "STUCK"],
        "spare_activations": [e for e in tm.events if e["type"] == "spare_activated"],
        "n_reassignments": sum(t.n_reassignments for t in tm.tasks.values()),
        "n_decisions": len(decisions),
        "n_invalid_decisions": sum(1 for d in decisions if not d["valid"]),
    }


def build_report(scenario: dict, tm, path_length: dict, timeline: list, t_end: float,
                 collisions: dict | None = None, extra: dict | None = None,
                 decisions: list | None = None, detected_events: list | None = None) -> dict:
    all_tasks = {tid: task.to_dict() for tid, task in tm.tasks.items()}
    tasks = {tid: t for tid, t in all_tasks.items() if t.get("kind", "delivery") != "rescue"}
    done = [t for t in tasks.values() if t["status"] == "DONE"]
    task_durations = {tid: round(t["t_done"] - t["t_assigned"], 3) for tid, t in tasks.items()
                      if t["t_done"] is not None}
    task_exec = {tid: round(t["t_done"] - t["t_started"], 3) for tid, t in tasks.items()
                 if t["t_done"] is not None}
    collisions = collisions or {}
    rr = robot_robot_collisions(collisions, list(tm.robots))
    summary = {
        "scenario": scenario["name"],
        "n_tasks": len(tasks),
        "n_done": len(done),
        "success_rate": round(len(done) / len(tasks), 3) if tasks else None,
        "makespan_s": round(max(t["t_done"] for t in done), 3) if done else None,
        "task_duration_s": task_durations,
        "task_exec_s": task_exec,
        "mean_task_duration_s": round(sum(task_durations.values()) / len(task_durations), 3)
        if task_durations else None,
        "path_length_m": {rid: round(v, 3) for rid, v in path_length.items()},
        "collisions_per_robot": {rid: len(collisions.get(rid, [])) for rid in tm.robots},
        "robot_robot_collisions": len(rr),
        "robot_env_collisions": sum(1 for evs in collisions.values() for e in evs
                                    if not any(f"/{o}/" in e.get("other", "") for o in tm.robots)),
        "final_states": {rid: r.state.value for rid, r in tm.robots.items()},
        "n_events": len(tm.events),
        "sim_time_s": round(t_end, 3),
    }
    rec = recovery_metrics(scenario, tm, decisions or [], detected_events or [])
    missed = [tid for tid, t in tasks.items() if t["deadline_s"] is not None
              and (t["t_done"] is None or t["t_done"] > t["deadline_s"])]
    summary.update({
        "deadline_missed": missed,
        "n_deadline_missed": len(missed),
        "recovery": rec["failures"],
        "n_overload_events": len(rec["overload_events"]),
        "n_stuck_events": len(rec["stuck_events"]),
        "n_spare_activations": len(rec["spare_activations"]),
        "n_reassignments": rec["n_reassignments"],
        "n_decisions": rec["n_decisions"],
        "n_invalid_decisions": rec["n_invalid_decisions"],
    })
    return {"summary": summary, "tasks": all_tasks, "events": tm.events, "collisions": collisions,
            "robot_robot_collisions": rr, "decisions": decisions or [], "overloads": rec["overload_events"],
            "stuck": rec["stuck_events"], "timeline": timeline, "extra": extra or {}}
