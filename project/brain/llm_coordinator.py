import json
from pathlib import Path

from . import coordination
from .coordination import AuctionCoordinator, RuleCoordinator, SafetyContext, route_options
from .load_model import LoadModel
from .llm_client import OllamaClient
from .task_manager import RobotState, TaskManager, TaskStatus

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
LLM_EVENTS = ("ROBOT_FAILED", "OVERLOAD", "UNASSIGNED", "RESCUE_NEEDED")

SCHEMA = {
    "type": "object",
    "properties": {
        "assignments": {"type": "array", "items": {"type": "object", "properties": {
            "task": {"type": "string"}, "robot": {"type": "string"},
            "route": {"type": "string", "enum": ["safe", "direct"]}},
            "required": ["task", "robot", "route"]}},
        "activate": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["assignments", "activate", "reason"],
}


class LLMCoordinator:
    def __init__(self, load_model: LoadModel, client: OllamaClient, prompt_version: str = "v1",
                 repair: bool = True, history_k: int = 5, hazard_death_p: float = 0.0, hybrid: bool = False,
                 hysteresis_s: float | None = None, guard: bool = False, base: str = "rule"):
        self.lm = load_model
        self.client = client
        self.prompt_version = prompt_version
        self.base_version = prompt_version[:2]
        self.system = (PROMPT_DIR / f"c2_{prompt_version}.txt").read_text()
        self.repair = repair
        self.hybrid = hybrid
        self.hysteresis_s = hysteresis_s
        self.guard = guard
        self.history_k = history_k
        self.hazard_death_p = hazard_death_p
        if base not in ("rule", "auction"):
            raise ValueError(f"base: rule | auction, geldi {base!r}")
        self.base = base
        self.fallback = AuctionCoordinator(load_model) if base == "auction" else RuleCoordinator(load_model)
        self.safety: SafetyContext | None = None
        think = client.think if isinstance(client.think, str) else ("think" if client.think else "nothink")
        self.name = f"llm_{client.model}_{think}_{prompt_version}" + ("" if repair else "_norepair") + \
            ("" if history_k else "_nohist") + ("_hybrid" if hybrid else "") + \
            (f"_h{hysteresis_s:g}" if hysteresis_s else "") + ("_guard" if guard else "") + ("_c1base" if base == "auction" else "")
        self.history: list[dict] = []
        self.last_llm_info = None

    def _cell(self, xy):
        g = self.lm.grid
        return list(g.to_cell(*xy)) if g is not None else [round(xy[0], 1), round(xy[1], 1)]

    def build_state(self, event: dict, tm: TaskManager, t: float) -> dict:
        robots = []
        for rid, r in tm.robots.items():
            if r.removed:
                continue
            robots.append({"id": rid, "role": r.role, "state": r.state.value, "cell": self._cell(r.pose[:2]),
                           "current_task": r.current_task, "queue": list(r.queue), "load": tm.load(rid),
                           "capacity": self.lm.capacity,
                           **({"free_slots": max(0, self.lm.capacity - tm.load(rid))}
                              if self.base_version not in ("v1", "v2") else {})})
        tasks = []
        for tid, task in tm.tasks.items():
            if task.status == TaskStatus.DONE:
                continue
            d = {"id": tid, "kind": task.kind, "status": task.status.value, "owner": task.assigned_robot,
                 "deadline_s": task.deadline_s, "route": task.route}
            if task.kind == "rescue":
                d["rescue_of"] = task.rescue_of
            else:
                d["refueled"] = task.t_picked is not None
            tasks.append(d)
        movable = [tid for tid, task in tm.tasks.items() if task.status == TaskStatus.PENDING or
                   (task.status == TaskStatus.ASSIGNED and tid != tm.robots[task.assigned_robot].current_task)]
        options = []
        for tid in movable:
            task = tm.tasks[tid]
            for rid, r in tm.robots.items():
                if r.state == RobotState.FAILED or r.removed:
                    continue
                if (task.kind == "rescue") != (r.role == "rescuer"):
                    continue
                if task.assigned_robot == rid and task.status == TaskStatus.ASSIGNED:
                    continue
                opt = route_options(tm, self.lm, rid, tid, t, self.safety)
                row = {"task": tid, "robot": rid, "safe": opt["safe"], "direct": opt["direct"],
                       "deadline_s": task.deadline_s}
                if self.base_version != "v1":
                    extra = [] if tid in r.queue else [tid]
                    row["robot_overloaded_after"] = self.lm.overload_reasons(tm, rid, t, extra_tasks=extra)
                    row["robot_load_after"] = tm.load(rid) + len(extra)
                if self.base_version not in ("v1", "v2", "v3", "v4"):
                    row["fleet_finish_after"] = self._fleet_finish(tm, t, move=(tid, rid))
                options.append(row)
        for tid in movable:
            rows = sorted([o for o in options if o["task"] == tid],
                          key=lambda o: o["safe"]["finish"] if o["safe"]["finish"] is not None else 1e9)
            for k, o in enumerate(rows):
                o["rank_by_safe_finish"] = k + 1
        if self.base_version not in ("v1", "v2", "v3", "v4"):
            for row in robots:
                if row["role"] != "rescuer" and tm.robots[row["id"]].state != RobotState.FAILED:
                    row["planned_finish_s"] = self._robot_finish(tm, row["id"], t)
        spares = [rid for rid, r in tm.robots.items() if r.role == "spare" and r.state != RobotState.FAILED]
        state = {
            "time_s": round(t, 1),
            "inactive_spares": spares,
            "event": {"type": event["type"], "robot": event.get("robot"), **event.get("details", {})},
            "hazard_budget_left": None if self.safety is None else self.safety.left(),
            "hazard_death_probability": self.hazard_death_p,
            "robots": robots, "open_tasks": tasks, "candidate_options": options,
        }
        if self.history_k:
            state["recent_decisions"] = self.history[-self.history_k:]
        return state

    def _robot_finish(self, tm: TaskManager, rid: str, t: float, extra=(), exclude=()) -> float:
        sched = self.lm.schedule(tm, rid, t, extra_tasks=extra, exclude=exclude)
        return round(sched[-1][1] if sched else t, 1)

    def _fleet_finish(self, tm: TaskManager, t: float, move=None) -> float:
        tid, to = move if move else (None, None)
        src = tm.tasks[tid].assigned_robot if tid else None
        out = t
        for rid, r in tm.robots.items():
            if r.removed or r.state == RobotState.FAILED or r.role == "rescuer":
                continue
            extra = [tid] if rid == to and tid not in r.queue and r.current_task != tid else []
            excl = [tid] if rid == src and rid != to else []
            if r.role == "spare" and not extra and r.current_task is None and not r.queue:
                continue
            out = max(out, self._robot_finish(tm, rid, t, extra, excl))
        return round(out, 1)

    def decide(self, event: dict, tm: TaskManager, t: float) -> dict:
        self.last_llm_info = None
        if event["type"] not in LLM_EVENTS:
            return {"assignments": [], "activate": [], "reason": f"{event['type']}: eylem yok (LLM çağrılmadı)"}
        state = self.build_state(event, tm, t)
        if not state["candidate_options"]:
            return {"assignments": [], "activate": [], "reason": "atanabilir görev/robot yok (LLM çağrılmadı)"}
        info = {"model": self.client.model, "prompt": self.prompt_version, "calls": [], "repaired": False,
                "fallback": False, "infra_error": False, "deadline_exceeded": False, "first_valid": None}
        user = "Current state:\n" + json.dumps(state, ensure_ascii=False)
        decision, errors = self._ask(user, tm, info, event, t)
        info["first_valid"] = not errors and decision is not None
        if errors and self.repair and not info["infra_error"] and not info["deadline_exceeded"] \
                and not info.get("budget_exceeded"):
            fix = (user + "\n\nYour previous decision:\n" + json.dumps(decision, ensure_ascii=False) +
                   "\nwas REJECTED by the validator for these reasons:\n- " + "\n- ".join(errors) +
                   "\nReturn a corrected decision.")
            decision, errors = self._ask(fix, tm, info, event, t)
            info["repaired"] = not errors
        if errors or decision is None:
            info["fallback"] = True
            info["rejected_errors"] = errors
            if self.hybrid:
                decision = {"assignments": [], "activate": [], "reason": "[hibrit] LLM kararı geçersiz: C0 planı korunur"}
            else:
                decision = self.fallback.decide(event, tm, t)
                decision["reason"] = "[C0 fallback] " + decision.get("reason", "")
        self.last_llm_info = info
        self.history.append({"t": round(t, 1), "event": event["type"], "robot": event.get("robot"),
                             "decision": [(a["task"], a["robot"], a.get("route", "safe"))
                                          for a in decision.get("assignments", [])],
                             "activate": decision.get("activate", []),
                             "result": "fallback" if info["fallback"] else ("repaired" if info["repaired"]
                                                                            else "valid")})
        return decision

    def _postcondition(self, decision: dict, event: dict, tm: TaskManager, t: float) -> list[str]:
        if self.hybrid or event["type"] not in ("ROBOT_FAILED", "UNASSIGNED", "RESCUE_NEEDED"):
            return []
        given = {a.get("task") for a in decision.get("assignments", [])}
        c0 = {a["task"] for a in self.fallback.decide(event, tm, t).get("assignments", [])}
        missing = sorted((c0 - given) & set(tm.pending_tasks()))
        if missing:
            return [f"son koşul ihlali (gereksiz ret): {missing} sahipsiz kaldı, ama onları alabilecek robot var"]
        return []

    def _ask(self, user: str, tm: TaskManager, info: dict, event: dict | None = None, t: float = 0.0):
        res = self.client.chat_json(self.system, user, schema=SCHEMA)
        raw = res.raw or {}
        msg = raw.get("message", {})
        ns = lambda k: (raw.get(k) or 0) / 1e9
        call = {"latency_s": round(res.latency_s, 3), "prompt_tokens": res.prompt_tokens,
                "output_tokens": res.output_tokens,
                "decode_tps": round(res.output_tokens / ns("eval_duration"), 1) if ns("eval_duration") else None,
                "prefill_tps": round(res.prompt_tokens / ns("prompt_eval_duration"), 1)
                if ns("prompt_eval_duration") else None,
                "load_s": round(ns("load_duration"), 3), "cached": bool(raw.get("_cached")),
                "content": (res.content or "")[:1500], "thinking_chars": len(msg.get("thinking") or ""),
                "done_reason": (res.raw or {}).get("done_reason")}
        if call["done_reason"] == "length":
            info["budget_exceeded"] = True
            call["valid"], call["errors"] = False, [f"üretim bütçesi aşıldı ({self.client.num_predict} token)"]
            info["calls"].append(call)
            return None, call["errors"]
        if res.error and res.parsed is None:
            call["error"] = res.error
            info["calls"].append(call)
            if "timed out" in res.error or "TimeoutError" in res.error:
                info["deadline_exceeded"] = True
                return None, [f"karar süresi aşıldı ({self.client.timeout_s:.0f} s)"]
            if "JSONDecodeError" not in res.error:
                info["infra_error"] = True
                return None, [res.error]
            return None, ["JSON sözdizimi hatası: " + res.error]
        decision = res.parsed
        if not isinstance(decision, dict) or "assignments" not in decision:
            errors = ["biçim hatası: 'assignments' alanı yok"]
            call["valid"], call["errors"] = False, errors
            info["calls"].append(call)
            return (decision if isinstance(decision, dict) else None), errors
        decision.setdefault("activate", [])
        errors = coordination.validate(decision, tm, self.lm.capacity, self.safety,
                                       hysteresis_s=self.hysteresis_s, now=t)
        if not errors and event is not None:
            errors = self._postcondition(decision, event, tm, t)
            if errors:
                info["unnecessary_rejection"] = info.get("unnecessary_rejection", 0) + 1
        call["valid"], call["errors"] = not errors, errors
        info["calls"].append(call)
        return decision, errors
