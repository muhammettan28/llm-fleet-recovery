import json
from pathlib import Path

from .coordination import RuleCoordinator
from .llm_coordinator import LLM_EVENTS
from .proposers import GuardedProposer


def llm_delays(run_dir) -> list[float]:
    decisions = json.load(open(Path(run_dir) / "fleet_run.json"))["decisions"]
    out = []
    for r in decisions:
        llm = r.get("llm")
        if not llm or r.get("layer") in ("fast", "fast_safe") or str(r.get("coordinator", "")).endswith("_fast"):
            continue
        out.append(round(sum(c["latency_s"] for c in llm.get("calls", [])), 6))
    return out


class _Schedule:
    def __init__(self, delays: list[float], fill: float):
        self.delays, self.fill, self.k, self.n_fill = list(delays), float(fill), 0, 0

    def next(self) -> tuple[float, bool]:
        if self.k < len(self.delays):
            d, matched = self.delays[self.k], True
        else:
            d, matched = self.fill, False
            self.n_fill += 1
        self.k += 1
        return d, matched


def _mark(info: dict, delay: float, matched: bool, index: int):
    info["calls"][0]["latency_s"] = delay
    info["matched_delay"] = {"index": index, "matched": matched, "delay_s": delay}


class DelayedProposer(GuardedProposer):
    def __init__(self, load_model, delays: list[float], fill: float, **kw):
        super().__init__(load_model, **kw)
        self.schedule = _Schedule(delays, fill)
        self.name += "_delayed"

    def decide(self, event, tm, t):
        d = super().decide(event, tm, t)
        if self.last_llm_info is not None:
            delay, matched = self.schedule.next()
            _mark(self.last_llm_info, delay, matched, self.schedule.k - 1)
        return d


class DelayedRule(RuleCoordinator):
    def __init__(self, load_model, delays: list[float], fill: float, route_policy: str = "deadline"):
        super().__init__(load_model, route_policy=route_policy)
        self.schedule = _Schedule(delays, fill)
        self.fallback = self
        self.hybrid, self.guard, self.hysteresis_s = False, False, None
        self.name += "_delayed"
        self.last_llm_info = None

    def decide(self, event, tm, t):
        self.last_llm_info = None
        d = super().decide(event, tm, t)
        if event["type"] in LLM_EVENTS and GuardedProposer._options(self, tm):
            delay, matched = self.schedule.next()
            self.last_llm_info = {"model": self.name, "prompt": "delayed_c0", "repaired": False, "fallback": True,
                                  "infra_error": False, "deadline_exceeded": False, "first_valid": True,
                                  "calls": [{"latency_s": 0.0, "wall_s": 0.0, "prompt_tokens": 0,
                                             "output_tokens": 0, "cached": False}]}
            _mark(self.last_llm_info, delay, matched, self.schedule.k - 1)
        return d
