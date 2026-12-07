import copy
import random
import time

from . import coordination
from .coordination import AuctionCoordinator, RuleCoordinator, plan_score
from .grid_map import ROUTE_MODES
from .llm_coordinator import LLM_EVENTS
from .load_model import LoadModel
from .task_manager import RobotState, TaskManager, TaskStatus


class GuardedProposer:
    def __init__(self, load_model: LoadModel, mode: str = "random", seed: int = 0, base: str = "rule",
                 hysteresis_s: float | None = 30.0, max_rounds: int = 10):
        if mode not in ("random", "local") or base not in ("rule", "auction"):
            raise ValueError(f"mode random|local, base rule|auction; got {mode!r}, {base!r}")
        self.lm, self.mode, self.base, self.max_rounds = load_model, mode, base, max_rounds
        self.hybrid, self.guard, self.hysteresis_s = True, True, hysteresis_s
        self.fallback = AuctionCoordinator(load_model) if base == "auction" else RuleCoordinator(load_model)
        self.safety = None
        self.rng = random.Random(seed)
        self.name = f"proposer_{mode}" + ("_c1base" if base == "auction" else "")
        self.last_llm_info = None

    def _options(self, tm: TaskManager):
        movable = [tid for tid, task in tm.tasks.items() if task.status == TaskStatus.PENDING or
                   (task.status == TaskStatus.ASSIGNED and tid != tm.robots[task.assigned_robot].current_task)]
        out = {}
        for tid in movable:
            task = tm.tasks[tid]
            for rid, r in tm.robots.items():
                if r.state == RobotState.FAILED or r.removed:
                    continue
                if (task.kind == "rescue") != (r.role == "rescuer"):
                    continue
                if task.assigned_robot == rid and task.status == TaskStatus.ASSIGNED:
                    continue
                for mode in ROUTE_MODES:
                    out.setdefault(tid, []).append({"task": tid, "robot": rid, "route": mode})
        return out

    def _decision(self, tm, assignments):
        act = sorted({a["robot"] for a in assignments if tm.robots[a["robot"]].role == "spare"})
        return {"assignments": list(assignments), "activate": act}

    def _valid(self, tm, assignments, t):
        return not coordination.validate(self._decision(tm, assignments), tm, self.lm.capacity, self.safety,
                                         hysteresis_s=self.hysteresis_s, now=t)

    def _random(self, tm, opts, t):
        keep = []
        tids = list(opts)
        self.rng.shuffle(tids)
        for tid in tids:
            a = self.rng.choice(opts[tid])
            if self._valid(tm, keep + [a], t):
                keep.append(a)
        return keep

    def _local(self, tm, opts, t):
        sim, keep = copy.deepcopy(tm), []
        score = plan_score(sim, self.lm, t)
        for _ in range(self.max_rounds):
            best = None
            for tid, cands in opts.items():
                if any(k["task"] == tid for k in keep):
                    continue
                for a in cands:
                    if not self._valid(tm, keep + [a], t):
                        continue
                    trial = copy.deepcopy(sim)
                    coordination.apply(self._decision(sim, [a]), trial, t)
                    new = plan_score(trial, self.lm, t)
                    if new < score and (best is None or new < best[0]):
                        best = (new, a, trial)
            if best is None:
                break
            score, a, sim = best
            keep.append(a)
        return keep

    def decide(self, event: dict, tm: TaskManager, t: float) -> dict:
        self.last_llm_info = None
        if event["type"] not in LLM_EVENTS:
            return {"assignments": [], "activate": [], "reason": f"{event['type']}: no action"}
        opts = self._options(tm)
        if not opts:
            return {"assignments": [], "activate": [], "reason": "no movable task (proposer not called)"}
        w0 = time.perf_counter()
        props = self._random(tm, opts, t) if self.mode == "random" else self._local(tm, opts, t)
        wall = time.perf_counter() - w0
        self.last_llm_info = {"model": self.name, "prompt": self.mode, "repaired": False, "fallback": False,
                              "infra_error": False, "deadline_exceeded": False, "first_valid": True,
                              "calls": [{"latency_s": 0.0, "wall_s": round(wall, 4), "prompt_tokens": 0,
                                         "output_tokens": 0, "cached": False}]}
        d = self._decision(tm, props)
        d["reason"] = f"[{self.name}] {len(props)} proposals"
        return d
