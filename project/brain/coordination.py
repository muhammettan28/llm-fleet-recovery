import copy
import json
import math

from .grid_map import ROUTE_MODES
from .load_model import LoadModel
from .task_manager import RobotState, TaskManager, TaskStatus


class SafetyContext:

    def __init__(self, lm: LoadModel, budget: int | None = None):
        self.lm, self.budget, self.used = lm, budget, 0

    def left(self):
        return None if self.budget is None else self.budget - self.used

    def crossings(self, tm: TaskManager, tid: str, rid: str, mode: str = "direct") -> int:
        g = self.lm.grid
        if g is None:
            return 0
        task = tm.tasks[tid]
        pts = [tm.robots[rid].pose[:2]] + ([task.pickup] if tm.needs_pickup(tid) else []) + [task.goal]
        n = 0
        for a, b in zip(pts, pts[1:]):
            cells = g.route(g.to_cell(*a), g.to_cell(*b), mode) or []
            prev = None
            for c in cells:
                z = g._zone_of.get(c)
                if z and z != prev:
                    n += 1
                prev = z
        return n


def route_options(tm: TaskManager, lm: LoadModel, rid: str, tid: str, t: float, safety=None) -> dict:
    out = {}
    queued = tid in tm.robots[rid].queue or tm.robots[rid].current_task == tid
    for mode in ROUTE_MODES:
        sched = lm.schedule(tm, rid, t, extra_tasks=[] if queued else [tid], modes={tid: mode})
        finish = next((e for x, e in sched if x == tid), None)
        out[mode] = {"finish": round(finish, 1) if finish is not None else None,
                     "hazard_zones": (safety or SafetyContext(lm)).crossings(tm, tid, rid, mode)}
    return out


def validate(decision: dict, tm: TaskManager, capacity: int, safety: SafetyContext | None = None,
             hysteresis_s: float | None = None, now: float | None = None) -> list[str]:
    errors = []
    if not isinstance(decision, dict) or not isinstance(decision.get("assignments", []), list):
        return ["karar formatı geçersiz"]
    act = decision.get("activate", [])
    if not isinstance(act, list) or any(not isinstance(r, str) for r in act):
        return ["biçim hatası: 'activate' robot adlarından oluşan bir liste olmalı"]
    for a in decision.get("assignments", []):
        if not isinstance(a, dict) or not isinstance(a.get("task"), str) or not isinstance(a.get("robot"), str) \
                or not isinstance(a.get("route", "safe"), str):
            return [f"biçim hatası: her atama {{\"task\": str, \"robot\": str, \"route\": str}} nesnesi olmalı, "
                    f"gelen: {json.dumps(a, ensure_ascii=False)[:80]}"]
    activate = set(act)
    for rid in activate:
        if rid not in tm.robots:
            errors.append(f"bilinmeyen robot {rid}")
        elif tm.robots[rid].role == "rescuer":
            errors.append(f"{rid} kurtarıcı; teslimat filosuna aktive edilemez")
        elif tm.robots[rid].state == RobotState.FAILED:
            errors.append(f"{rid} arızalı, aktive edilemez")
    load = {rid: tm.load(rid) for rid in tm.robots}
    seen = set()
    for a in decision.get("assignments", []):
        tid, rid = a.get("task"), a.get("robot")
        if tid not in tm.tasks:
            errors.append(f"bilinmeyen görev {tid}")
            continue
        if tid in seen:
            errors.append(f"{tid} iki kez atanmış")
        seen.add(tid)
        task = tm.tasks[tid]
        if task.status not in (TaskStatus.PENDING, TaskStatus.ASSIGNED):
            errors.append(f"{tid} durumu {task.status.value}, atanamaz")
            continue
        if task.status == TaskStatus.ASSIGNED:
            owner = tm.robots[task.assigned_robot]
            if tid == owner.current_task:
                errors.append(f"{tid} {owner.id}'in mevcut görevi, taşınamaz")
                continue
            if owner.id == rid:
                errors.append(f"{tid} zaten {rid}'de")
                continue
            if hysteresis_s and now is not None and task.t_moved is not None and now - task.t_moved < hysteresis_s:
                errors.append(f"{tid} {now - task.t_moved:.0f} s önce taşındı; {hysteresis_s:.0f} s dolmadan "
                              f"yeniden taşınamaz (histerezis)")
                continue
            load[owner.id] -= 1
        if rid not in tm.robots:
            errors.append(f"bilinmeyen robot {rid}")
            continue
        robot = tm.robots[rid]
        if robot.state == RobotState.FAILED:
            errors.append(f"{tid} arızalı robota ({rid}) atanmış")
            continue
        if task.kind == "rescue" and robot.role != "rescuer":
            errors.append(f"{tid} kurtarma görevi; {rid} kurtarıcı değil")
            continue
        if task.kind != "rescue" and robot.role == "rescuer":
            errors.append(f"{rid} kurtarıcı; teslimat görevi ({tid}) alamaz")
            continue
        if robot.role == "spare" and rid not in activate:
            errors.append(f"{rid} yedek; önce activate listesine eklenmeli")
        load[rid] += 1
    for rid, l in load.items():
        if l > capacity and any(a.get("robot") == rid for a in decision.get("assignments", [])):
            errors.append(f"{rid} kapasite aşımı ({l}>{capacity})")
    need = 0
    for a in decision.get("assignments", []):
        mode = a.get("route", "safe")
        if mode not in ROUTE_MODES:
            errors.append(f"{a.get('task')} rota modu geçersiz: {mode}")
        elif mode == "direct" and safety is not None and a.get("task") in tm.tasks and a.get("robot") in tm.robots:
            need += safety.crossings(tm, a["task"], a["robot"], "direct")
    if safety is not None and safety.budget is not None and need > safety.left():
        errors.append(f"tehlike bütçesi aşımı: direct rotalar {need} geçiş istiyor, kalan {safety.left()}")
    return errors


def planned_crossings(decision: dict, tm: TaskManager, safety: SafetyContext) -> int:
    return sum(safety.crossings(tm, a["task"], a["robot"], "direct")
               for a in decision.get("assignments", []) if a.get("route") == "direct")


def apply(decision: dict, tm: TaskManager, t: float):
    for rid in decision.get("activate", []):
        if tm.robots[rid].role == "spare":
            tm.activate(rid, t)
    for a in decision.get("assignments", []):
        task = tm.tasks[a["task"]]
        route = a.get("route", "safe")
        if task.status == TaskStatus.PENDING:
            tm.assign(a["task"], a["robot"], t, route=route)
        else:
            tm.reassign(a["task"], a["robot"], t, route=route)


def plan_score(tm: TaskManager, lm: LoadModel, t: float) -> tuple[int, float]:
    misses, finish = 0, t
    for rid, r in tm.robots.items():
        if r.removed or r.state == RobotState.FAILED or r.role == "rescuer":
            continue
        for tid, eta in lm.schedule(tm, rid, t):
            dl = tm.tasks[tid].deadline_s
            misses += dl is not None and eta > dl
            finish = max(finish, eta)
    return misses, finish


def improvement_guard(decision: dict, tm: TaskManager, lm: LoadModel, t: float, tol_s: float = 1.0):
    sim = copy.deepcopy(tm)
    activate = [rid for rid in decision.get("activate", []) if sim.robots[rid].role == "spare"]
    keep, rejected = [], []
    score = plan_score(sim, lm, t)
    for a in decision.get("assignments", []):
        trial = copy.deepcopy(sim)
        apply({"assignments": [a], "activate": [a["robot"]] if a["robot"] in activate else []}, trial, t)
        new = plan_score(trial, lm, t)
        if new[0] < score[0] or (new[0] == score[0] and new[1] <= score[1] + tol_s):
            keep.append(a)
            sim, score = trial, new
        else:
            rejected.append(dict(a, misses=[score[0], new[0]], finish=[round(score[1], 1), round(new[1], 1)]))
    used = {a["robot"] for a in keep}
    out = dict(decision, assignments=keep, activate=[rid for rid in decision.get("activate", []) if rid in used])
    return out, rejected


class RuleCoordinator:

    name = "rule_c0"

    def __init__(self, load_model: LoadModel, route_policy: str = "deadline"):
        self.lm = load_model
        self.route_policy = route_policy
        self.safety: SafetyContext | None = None
        self.name = "rule_c0" if route_policy == "deadline" else f"rule_c0_{route_policy}"

    def _route(self, tm, rid, tid, t, budget_used: list) -> str:
        if self.route_policy == "safe" or self.lm.grid is None:
            return "safe"
        dl = tm.tasks[tid].deadline_s
        if dl is None and self.route_policy == "deadline":
            return "safe"
        opt = route_options(tm, self.lm, rid, tid, t, self.safety)
        s, d = opt["safe"], opt["direct"]
        left = None if self.safety is None or self.safety.budget is None else self.safety.left() - budget_used[0]
        if self.route_policy == "deadline":
            want = (s["finish"] is None or s["finish"] > dl) and d["finish"] is not None and d["finish"] <= dl
        else:
            want = d["finish"] is not None and (s["finish"] is None or d["finish"] < s["finish"] - 1.0)
        if want and d["hazard_zones"] > 0 and (left is None or d["hazard_zones"] <= left):
            budget_used[0] += d["hazard_zones"]
            return "direct"
        return "safe"

    def decide(self, event: dict, tm: TaskManager, t: float) -> dict:
        if event["type"] in ("ROBOT_FAILED", "UNASSIGNED", "RESCUE_NEEDED"):
            return self._reassign_orphans(tm, t)
        if event["type"] == "OVERLOAD":
            return self._relieve(event["robot"], tm, t)
        return {"assignments": [], "activate": [], "reason": f"{event['type']}: eylem yok"}

    def _active_candidates(self, tm):
        return [rid for rid, r in tm.robots.items() if r.state != RobotState.FAILED and r.role == "active"]

    def _reassign_orphans(self, tm, t):
        load = {rid: tm.load(rid) for rid in tm.robots}
        out, activate, used = [], [], [0]
        for tid in sorted(x for x in tm.pending_tasks() if tm.tasks[x].kind == "rescue"):
            gx, gy = tm.tasks[tid].goal
            rescuers = [r for r, rr in tm.robots.items() if rr.role == "rescuer" and rr.state != RobotState.FAILED
                        and load[r] < self.lm.capacity]
            if rescuers:
                r = min(rescuers, key=lambda r: (math.hypot(tm.robots[r].pose[0] - gx, tm.robots[r].pose[1] - gy), r))
                out.append({"task": tid, "robot": r, "route": "safe"})
                load[r] += 1
        orphans = sorted((x for x in tm.pending_tasks() if tm.tasks[x].kind != "rescue"),
                         key=lambda tid: (tm.tasks[tid].deadline_s or math.inf, tid))
        spares = [r for r, rr in tm.robots.items() if rr.role == "spare" and rr.state == RobotState.IDLE]
        for tid in orphans:
            gx, gy = tm.tasks[tid].goal
            cands = [rid for rid in self._active_candidates(tm) + activate if load[rid] < self.lm.capacity]
            if not cands and spares:
                activate.append(spares.pop(0))
                cands = [activate[-1]]
            if not cands:
                break
            rid = min(cands, key=lambda r: (math.hypot(tm.robots[r].pose[0] - gx, tm.robots[r].pose[1] - gy), r))
            out.append({"task": tid, "robot": rid, "route": self._route(tm, rid, tid, t, used)})
            load[rid] += 1
        return {"assignments": out, "activate": activate,
                "reason": "sahipsiz görevler en yakın uygun (yük<kapasite) aktif robota; yer yoksa yedeğe"}

    def _relieve(self, rid, tm, t):
        robot = tm.robots[rid]
        movable = list(reversed(robot.queue))
        spares = [r for r, rr in tm.robots.items() if rr.role == "spare" and rr.state == RobotState.IDLE]
        out, activate, moved, used = [], [], [], [0]
        for tid in movable:
            remaining = [q for q in robot.queue if q not in moved and q != tid]
            if spares:
                target = spares[0]
                if target not in activate:
                    activate.append(target)
            else:
                cands = [r for r in self._active_candidates(tm) if r != rid and tm.load(r) < self.lm.capacity
                         and not self.lm.overload_reasons(tm, r, t, extra_tasks=[tid])]
                if not cands:
                    break
                target = min(cands, key=lambda r: (tm.load(r), r))
            out.append({"task": tid, "robot": target, "route": self._route(tm, target, tid, t, used)})
            moved.append(tid)
            if not self._still_overloaded(tm, rid, t, remaining):
                break
        return {"assignments": out, "activate": activate,
                "reason": f"{rid} aşırı yüklü: kuyruğun sonundan görev taşındı"}

    def _still_overloaded(self, tm, rid, t, remaining_queue):
        robot = tm.robots[rid]
        saved = robot.queue
        robot.queue = remaining_queue
        try:
            return bool(self.lm.overload_reasons(tm, rid, t))
        finally:
            robot.queue = saved


class AuctionCoordinator(RuleCoordinator):

    def __init__(self, load_model: LoadModel, route_policy: str = "deadline"):
        super().__init__(load_model, route_policy)
        self.name = "auction_ssi" if route_policy == "deadline" else f"auction_ssi_{route_policy}"

    def decide(self, event: dict, tm: TaskManager, t: float) -> dict:
        if event["type"] in ("ROBOT_FAILED", "UNASSIGNED", "RESCUE_NEEDED"):
            rescue = super()._reassign_orphans(tm, t) if any(
                tm.tasks[x].kind == "rescue" for x in tm.pending_tasks()) else {"assignments": [], "activate": []}
            rescues = [a for a in rescue["assignments"] if tm.tasks[a["task"]].kind == "rescue"]
            orphans = [x for x in tm.pending_tasks() if tm.tasks[x].kind != "rescue"]
            d = self._auction(tm, t, orphans, owners={})
            d["assignments"] = rescues + d["assignments"]
            return d
        if event["type"] == "OVERLOAD":
            rid = event["robot"]
            queued = list(tm.robots[rid].queue)
            return self._auction(tm, t, queued, owners={tid: rid for tid in queued})
        return {"assignments": [], "activate": [], "reason": f"{event['type']}: eylem yok"}

    def _bidders(self, tm):
        return [rid for rid, r in tm.robots.items() if r.state != RobotState.FAILED and not r.removed
                and r.role in ("active", "spare")]

    def _bid(self, tm, rid, tid, t, won, owners):
        robot = tm.robots[rid]
        saved = robot.queue
        robot.queue = [q for q in saved if owners.get(q) != rid]
        try:
            sched = self.lm.schedule(tm, rid, t, extra_tasks=won[rid] + [tid])
        finally:
            robot.queue = saved
        miss = sum(1 for x, eta in sched if tm.tasks[x].deadline_s is not None and eta > tm.tasks[x].deadline_s)
        return (miss, sched[-1][1] if sched else t)

    def _auction(self, tm, t, tasks, owners):
        bidders = self._bidders(tm)
        won = {rid: [] for rid in bidders}
        load = {rid: tm.load(rid) - sum(1 for q, o in owners.items() if o == rid) for rid in bidders}
        open_tasks = sorted(tasks, key=lambda x: (tm.tasks[x].deadline_s or math.inf, x))
        result = {}
        while open_tasks:
            best = None
            for tid in open_tasks:
                for rid in bidders:
                    if load[rid] + len(won[rid]) >= self.lm.capacity:
                        continue
                    b = self._bid(tm, rid, tid, t, won, owners)
                    key = (b, tid, rid)
                    if best is None or key < best[0]:
                        best = (key, tid, rid)
            if best is None:
                break
            _, tid, rid = best
            won[rid].append(tid)
            result[tid] = rid
            open_tasks.remove(tid)
        out, activate, used = [], [], [0]
        for tid in sorted(result, key=lambda x: (tm.tasks[x].deadline_s or math.inf, x)):
            rid = result[tid]
            if owners.get(tid) == rid:
                continue
            if tm.robots[rid].role == "spare" and tm.robots[rid].state == RobotState.IDLE and rid not in activate:
                activate.append(rid)
            out.append({"task": tid, "robot": rid, "route": self._route(tm, rid, tid, t, used)})
        return {"assignments": out, "activate": activate,
                "reason": "SSI açık artırma: (kaçan teslim tarihi, plan bitişi) en küçük teklif kazanır"}


class ExhaustiveCoordinator(AuctionCoordinator):

    MAX_TASKS = 8

    def __init__(self, load_model: LoadModel, route_policy: str = "deadline"):
        super().__init__(load_model, route_policy)
        self.name = "exhaustive_c1star" if route_policy == "deadline" else f"exhaustive_c1star_{route_policy}"
        self.stats = {"searches": 0, "assignments_scored": 0, "fallback_to_auction": 0, "differs_from_auction": 0}

    def _robot_eval(self, tm, rid, t, tasks, extra):
        sched = self.lm.schedule(tm, rid, t, extra_tasks=extra, exclude=tasks)
        miss = sum(1 for x, eta in sched if tm.tasks[x].deadline_s is not None and eta > tm.tasks[x].deadline_s)
        return miss, (sched[-1][1] if sched else t), sum(eta for _, eta in sched)

    def _auction(self, tm, t, tasks, owners):
        import itertools
        tasks = sorted(tasks, key=lambda x: (tm.tasks[x].deadline_s or math.inf, x))
        if len(tasks) > self.MAX_TASKS:
            self.stats["fallback_to_auction"] += 1
            return super()._auction(tm, t, tasks, owners)
        bidders = self._bidders(tm)
        free = {rid: self.lm.capacity - (tm.load(rid) - sum(1 for o in owners.values() if o == rid)) for rid in bidders}
        cache = {}

        def ev(rid, sub):
            k = (rid, sub)
            if k not in cache:
                cache[k] = self._robot_eval(tm, rid, t, set(tasks), list(sub))
            return cache[k]

        best, n = None, 0
        for combo in itertools.product(bidders + [None], repeat=len(tasks)):
            per = {rid: tuple(tid for tid, r in zip(tasks, combo) if r == rid) for rid in bidders}
            if any(len(per[rid]) > free[rid] for rid in bidders):
                continue
            n += 1
            vals = [ev(rid, per[rid]) for rid in bidders]
            assigned = sum(r is not None for r in combo)
            moves = sum(1 for tid, r in zip(tasks, combo) if r is not None and owners.get(tid) != r)
            key = (-assigned, sum(v[0] for v in vals), max([t] + [v[1] for v in vals]), sum(v[2] for v in vals),
                   moves, tuple(bidders.index(r) if r else -1 for r in combo))
            if best is None or key < best[0]:
                best = (key, combo)
        self.stats["searches"] += 1
        self.stats["assignments_scored"] += n
        result = {tid: r for tid, r in zip(tasks, best[1]) if r is not None} if best else {}
        greedy = super()._auction(tm, t, tasks, owners)
        if {a["task"]: a["robot"] for a in greedy["assignments"]} != {tid: r for tid, r in result.items()
                                                                       if owners.get(tid) != r}:
            self.stats["differs_from_auction"] += 1
        out, activate, used = [], [], [0]
        for tid in tasks:
            rid = result.get(tid)
            if rid is None or owners.get(tid) == rid:
                continue
            if tm.robots[rid].role == "spare" and tm.robots[rid].state == RobotState.IDLE and rid not in activate:
                activate.append(rid)
            out.append({"task": tid, "robot": rid, "route": self._route(tm, rid, tid, t, used)})
        return {"assignments": out, "activate": activate,
                "reason": f"tam arama: {n} atama, (atanan, kaçan teslim, filo bitişi, toplam teslim) en iyi"}
