import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.llm_client import LLMResult
from brain.llm_coordinator import LLMCoordinator
from brain.load_model import LoadModel
from brain.task_manager import TaskManager


class FakeClient:

    model, think, num_predict, timeout_s = "fake", False, 8192, 300

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat_json(self, system, user, schema=None):
        self.calls += 1
        r = self.replies.pop(0)
        if r == "timeout":
            return LLMResult("", None, 300.0, 0, 0, "fake", error="TimeoutError: timed out")
        if r == "length":
            return LLMResult("", None, 125.0, 2000, 8192, "fake", error="JSONDecodeError: x",
                             raw={"done_reason": "length", "message": {"thinking": "..." * 10}})
        content = json.dumps(r) if isinstance(r, dict) else r
        try:
            parsed, err = json.loads(content), None
        except json.JSONDecodeError as e:
            parsed, err = None, f"JSONDecodeError: {e}"
        return LLMResult(content, parsed, 1.0, 100, 20, "fake", error=err, raw={"done_reason": "stop"})


def world():
    tm = TaskManager()
    for rid, role in (("R1", "active"), ("R2", "active"), ("R4", "spare")):
        tm.add_robot(rid, role=role)
    for tid in ("T1", "T2"):
        tm.add_task(tid, (1.0, 1.0))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R2", 0.0)
    tm.fail("R1", 1.0)
    return tm


EVENT = {"type": "ROBOT_FAILED", "robot": "R1"}
GOOD = {"assignments": [{"task": "T1", "robot": "R2", "route": "safe"}], "activate": [], "reason": "ok"}


def coord(replies, **kw):
    c = LLMCoordinator(LoadModel(), FakeClient(replies), prompt_version="v3", **kw)
    return c


def test_valid_first_try():
    c = coord([GOOD])
    d = c.decide(EVENT, world(), 1.0)
    assert d["assignments"] == GOOD["assignments"] and c.last_llm_info["first_valid"]


def test_missing_assignments_is_format_error_then_repair():
    c = coord([{}, GOOD])
    d = c.decide(EVENT, world(), 1.0)
    assert c.client.calls == 2 and c.last_llm_info["repaired"] and d["assignments"] == GOOD["assignments"]
    assert "biçim hatası" in c.last_llm_info["calls"][0]["errors"][0]


def test_malformed_assignment_is_format_error_not_crash():
    for bad in ({"assignments": [["T1", "R2"]], "activate": [], "reason": "x"},
                {"assignments": [{"task": ["T1"], "robot": "R2"}], "activate": [], "reason": "x"},
                {"assignments": [], "activate": [["R4"]], "reason": "x"}):
        c = coord([bad, bad])
        d = c.decide(EVENT, world(), 1.0)
        assert c.last_llm_info["fallback"] and "biçim hatası" in c.last_llm_info["calls"][0]["errors"][0]
        assert d["assignments"]


def test_unnecessary_rejection_counts_and_falls_back():
    empty = {"assignments": [], "activate": [], "reason": "no"}
    c = coord([empty, empty])
    d = c.decide(EVENT, world(), 1.0)
    info = c.last_llm_info
    assert info["fallback"] and info["unnecessary_rejection"] == 2
    assert [a["task"] for a in d["assignments"]] == ["T1"]


def test_budget_exceeded_no_repair():
    c = coord(["length"])
    c.decide(EVENT, world(), 1.0)
    assert c.client.calls == 1 and c.last_llm_info["budget_exceeded"] and c.last_llm_info["fallback"]


def test_deadline_exceeded_no_repair_not_infra():
    c = coord(["timeout"])
    c.decide(EVENT, world(), 1.0)
    i = c.last_llm_info
    assert c.client.calls == 1 and i["deadline_exceeded"] and not i["infra_error"] and i["fallback"]


def test_hybrid_empty_keeps_plan():
    empty = {"assignments": [], "activate": [], "reason": "keep"}
    c = coord([empty], hybrid=True)
    d = c.decide(EVENT, world(), 1.0)
    assert d["assignments"] == [] and not c.last_llm_info["fallback"]


def test_extract_last_json():
    from brain.llm_client import extract_last_json
    txt = 'We think {"a": 1} ... final answer: {"assignments": [{"task": "T1", "robot": "R2"}], "activate": []}'
    assert extract_last_json(txt)["assignments"][0]["robot"] == "R2"
    assert extract_last_json("no json here") is None


def test_ollama_cache_replay(tmp_path, monkeypatch):
    import io
    import urllib.request
    from brain.llm_client import OllamaClient
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req)
        body = {"message": {"content": '{"assignments": [], "activate": []}'}, "eval_count": 5,
                "prompt_eval_count": 9, "eval_duration": 1e9, "prompt_eval_duration": 1e8, "done_reason": "stop"}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    c = OllamaClient("m", cache_dir=str(tmp_path))
    a = c.chat_json("s", "u")
    b = c.chat_json("s", "u")
    assert len(sent) == 1 and b.content == a.content and b.raw.get("_cached") and c.cache_hits == 1
    c.chat_json("s", "different")
    assert len(sent) == 2

    def boom(req, timeout=None):
        raise TimeoutError("timed out")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    c.chat_json("s", "x")
    assert not any("x" in p.read_text() for p in tmp_path.iterdir())


def test_latency_scale_divides_delay():
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from brain.fleet_brain import FleetBrain
    from brain.controllers import GoToGoalController
    from brain.scenario_gen import generate
    sc = generate("easy", 0)
    assert FleetBrain(dict(sc, _latency_scale=5.0), GoToGoalController()).latency_scale == 5.0
    assert FleetBrain(sc, GoToGoalController()).latency_scale == 1.0


def test_hysteresis_blocks_recent_move():
    from brain.coordination import validate
    tm = TaskManager()
    for rid in ("R1", "R2", "R3"):
        tm.add_robot(rid)
    for tid in ("T1", "T2", "T3"):
        tm.add_task(tid, (1.0, 1.0))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T3", "R2", 0.0)
    tm.assign("T2", "R1", 0.0)
    tm.reassign("T2", "R2", 10.0)
    move_back = {"assignments": [{"task": "T2", "robot": "R3"}]}
    assert validate(move_back, tm, 3, hysteresis_s=30, now=20.0)
    assert not validate(move_back, tm, 3, hysteresis_s=30, now=45.0)
    assert not validate(move_back, tm, 3, now=20.0)


def test_v5_fleet_finish_after():
    tm = TaskManager()
    for rid, role in (("R1", "active"), ("R2", "active"), ("R4", "spare")):
        tm.add_robot(rid, role=role)
    tm.robots["R4"].pose = (20.0, 0.0, 0.0)
    for tid in ("T1", "T2", "T3"):
        tm.add_task(tid, (5.0, 0.0))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R1", 0.0)
    tm.assign("T3", "R2", 0.0)
    c = LLMCoordinator(LoadModel(), FakeClient([]), prompt_version="v5")
    st = c.build_state({"type": "OVERLOAD", "robot": "R1"}, tm, 0.0)
    r1 = next(r for r in st["robots"] if r["id"] == "R1")
    opts = {o["robot"]: o for o in st["candidate_options"] if o["task"] == "T2"}
    base = c._fleet_finish(tm, 0.0)
    assert r1["planned_finish_s"] == base
    assert opts["R2"]["fleet_finish_after"] <= base
    assert opts["R4"]["fleet_finish_after"] > opts["R2"]["fleet_finish_after"]
    assert "fleet_finish_after" not in coord([]).build_state(EVENT, world(), 1.0)["candidate_options"][0]


def test_improvement_guard_rejects_worse_plan():
    from brain.coordination import improvement_guard
    tm = TaskManager()
    for rid, role in (("R1", "active"), ("R2", "active"), ("R4", "spare")):
        tm.add_robot(rid, role=role)
    tm.robots["R4"].pose = (20.0, 0.0, 0.0)
    for tid in ("T1", "T2", "T3"):
        tm.add_task(tid, (5.0, 0.0))
    tm.assign("T1", "R1", 0.0)
    tm.assign("T2", "R1", 0.0)
    tm.assign("T3", "R2", 0.0)
    lm = LoadModel()
    worse = {"assignments": [{"task": "T2", "robot": "R4", "route": "safe"}], "activate": ["R4"]}
    out, rej = improvement_guard(worse, tm, lm, 0.0)
    assert out["assignments"] == [] and out["activate"] == [] and rej[0]["task"] == "T2"
    tm.tasks["T2"].deadline_s = lm.schedule(tm, "R1", 0.0)[-1][1] - 1.0
    rescue = {"assignments": [{"task": "T2", "robot": "R2", "route": "safe"}], "activate": []}
    out, rej = improvement_guard(rescue, tm, lm, 0.0)
    assert out["assignments"] == rescue["assignments"] and not rej
    assert tm.tasks["T2"].assigned_robot == "R1"


def test_prompt_variants_share_base_state():
    st = {v: LLMCoordinator(LoadModel(), FakeClient([]), prompt_version=v).build_state(EVENT, world(), 1.0)
          for v in ("v3", "v3e", "v3p")}
    assert st["v3"] == st["v3e"] == st["v3p"]
    sys_ = {v: LLMCoordinator(LoadModel(), FakeClient([]), prompt_version=v).system for v in ("v3", "v3e", "v3p")}
    assert len(set(sys_.values())) == 3


def test_normalized_latency_client(monkeypatch):
    from brain.llm_client import OllamaClient
    from isaac_body.latency import NormalizedLatencyClient
    reply = {"latency": 50.0, "out": 1000}

    def fake(self, system, user, schema=None):
        return LLMResult('{"assignments": []}', {"assignments": []}, reply["latency"], 2000, reply["out"], "m",
                         raw={"done_reason": "stop"})
    monkeypatch.setattr(OllamaClient, "chat_json", fake)
    c = NormalizedLatencyClient({"decode_tps": 100.0, "prefill_tps": 2000.0, "load_s": 0.0}, model="m",
                                timeout_s=300.0)
    r = c.chat_json("s", "u")
    assert abs(r.latency_s - 11.0) < 1e-9 and c.shared_log[-1]["shared_s"] == 50.0
    assert c.timeout_s == 1200.0 and c.norm_timeout_s == 300.0
    reply["out"] = 40000
    r = c.chat_json("s", "u")
    assert r.parsed is None and "timed out" in r.error and r.latency_s == 300.0
