import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(__file__).resolve().parents[1] / "runs"
NUM = ["n_done", "n_tasks", "makespan_s", "sim_time_s", "recovery_time_max_s", "n_deadline_missed", "total_path_m",
       "fuel_m", "traffic_wait_s", "hazard_entries", "hazard_deaths", "robot_robot_collisions", "llm_decisions",
       "llm_calls", "llm_first_valid", "llm_repaired", "llm_fallbacks", "llm_deadline_exceeded", "llm_budget_exceeded",
       "llm_stale", "llm_guard_rejected", "llm_latency_mean_s", "llm_latency_total_s", "llm_tokens_out",
       "llm_cache_hits", "n_decisions", "n_failures", "complexity", "seed", "traffic_stuck", "n_rescues"]


def _read(batch):
    return list(csv.DictReader(open(batch)))


def _derive(df):
    for c in NUM:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["complete"] = df["n_done"] == df["n_tasks"]
    df["T_H"] = np.where(df["complete"], df["makespan_s"], df["sim_time_s"])
    df["makespan"] = df["makespan_s"].where(df["complete"])
    rec = [recovery_from_log(d) for d in df["run_dir"]]
    df["recovery"] = [r[0] for r in rec]
    df["n_failures_with_orphans"] = [r[1] for r in rec]
    df["seed"] = df["seed"].astype(int)
    return df


def recovery_from_log(run_dir):
    recs = json.load(open(Path(run_dir) / "fleet_run.json"))["summary"].get("recovery") or []
    times = []
    for r in recs:
        if not r.get("orphans"):
            continue
        t = r.get("recovery_time_s")
        if t is None:
            return np.nan, sum(1 for q in recs if q.get("orphans"))
        times.append(t)
    return (max(times) if times else np.nan), len(times)


def reruns():
    out = {}
    for r in json.load(open(RUNS / "queue" / "reruns.json")):
        rows = {x["run_dir"]: x for x in _read(r["rerun_batch"])}
        out[r["original_run_dir"]] = rows[r["rerun_run_dir"]]
    return out


def job_meta(job_id):
    g = job_id.split("_")[0]
    rest = job_id[len(g) + 1:]
    k = None
    m = re.search(r"_k(\d+)$", rest)
    if g == "G5" and m:
        k = int(m.group(1))
        rest = rest[: m.start()]
    return g, rest, k


def gpu():
    state = json.load(open(RUNS / "queue" / "state.json"))["done"]
    rr = reruns()
    rows, replaced = [], 0
    for job, v in state.items():
        g, rest, k = job_meta(job)
        for x in _read(v["batch"]):
            if x.get("run_dir") in rr:
                x = dict(rr[x["run_dir"]], run=x["run"])
                replaced += 1
            x.update(job=job, group=g, variant=rest, k=k)
            rows.append(x)
    df = _derive(pd.DataFrame(rows))
    df.attrs["replaced"] = replaced
    return df


def cpu():
    rows = []
    for f in sorted((RUNS / "queue").glob("cpu_*.log")):
        hits = re.findall(r"(\S*?/batch\.csv)", f.read_text(errors="ignore"))
        if not hits:
            continue
        b = Path(hits[-1])
        kind = b.parent.name.split("_", 2)[2]
        s = {"ablation": "generator", "ablation_fixed": "fixed", "ablation_stress": "stress_gen",
             "ablation_stress_fixed": "stress_fixed"}.get(kind, kind)
        for x in _read(b):
            m = re.search(r"_p([0-9.]+)_", x["run"] + "_")
            x.update(set=s, p=float(m.group(1)) if m else np.nan, cpu_job=f.stem)
            rows.append(x)
    return _derive(pd.DataFrame(rows))
