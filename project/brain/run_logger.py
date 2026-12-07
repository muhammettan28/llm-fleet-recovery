import json
import math
from datetime import datetime
from pathlib import Path


class EpisodeLog:
    def __init__(self, run_id: str, episode: int, start, goal, controller_name: str, params: dict,
                 name: str | None = None, scenario: dict | None = None):
        self.data = {
            "run_id": run_id,
            "episode": episode,
            "name": name or f"ep{episode:02d}",
            "scenario": scenario or {},
            "controller": controller_name,
            "controller_params": params,
            "start": list(start),
            "goal": list(goal),
            "success": False,
            "end_reason": None,
            "duration_s": 0.0,
            "path_length_m": 0.0,
            "final_distance_m": None,
            "n_collisions": 0,
            "collisions": [],
            "wheel_distance_m": None,
            "odom_error_m": None,
            "odom_yaw_error_deg": None,
            "trajectory": [],
        }
        self._last_xy = None

    def record(self, t: float, x: float, y: float, yaw: float, v: float, w: float, keep_sample: bool):
        if self._last_xy is not None:
            self.data["path_length_m"] += math.hypot(x - self._last_xy[0], y - self._last_xy[1])
        self._last_xy = (x, y)
        self.data["duration_s"] = t
        if keep_sample:
            self.data["trajectory"].append([round(t, 3), round(x, 4), round(y, 4), round(yaw, 4), round(v, 3), round(w, 3)])

    def finish(self, success: bool, reason: str, final_distance: float, collisions: list | None = None,
               wheel_distance: float | None = None, odom_error: float | None = None,
               odom_yaw_error: float | None = None):
        self.data["success"] = success
        self.data["end_reason"] = reason
        self.data["final_distance_m"] = round(final_distance, 4)
        self.data["path_length_m"] = round(self.data["path_length_m"], 4)
        self.data["duration_s"] = round(self.data["duration_s"], 3)
        self.data["collisions"] = collisions or []
        self.data["n_collisions"] = len(self.data["collisions"])
        if wheel_distance is not None:
            self.data["wheel_distance_m"] = round(wheel_distance, 4)
        if odom_error is not None:
            self.data["odom_error_m"] = round(odom_error, 4)
        if odom_yaw_error is not None:
            self.data["odom_yaw_error_deg"] = round(math.degrees(odom_yaw_error), 2)

    def save(self, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"episode_{self.data['episode']:02d}.json"
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        return path


def new_run_dir(runs_root: Path, tag: str) -> tuple[str, Path]:
    base = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    runs_root.mkdir(parents=True, exist_ok=True)
    for k in range(1, 1000):
        run_id = base if k == 1 else f"{base}_{k}"
        try:
            (runs_root / run_id).mkdir()
            return run_id, runs_root / run_id
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a run folder: {base}")


def summarize(run_id: str, results: list[dict], config: dict) -> dict:
    ok = [r for r in results if r["success"]]

    def stats(key, rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return {"mean": round(mean, 3), "std": round(std, 3), "min": round(min(vals), 3), "max": round(max(vals), 3)}

    return {
        "run_id": run_id,
        "config": config,
        "n_episodes": len(results),
        "n_success": len(ok),
        "success_rate": round(len(ok) / len(results), 3) if results else None,
        "duration_s": stats("duration_s", ok),
        "path_length_m": stats("path_length_m", ok),
        "total_collisions": sum(r.get("n_collisions", 0) for r in results),
        "episodes_with_collision": sum(1 for r in results if r.get("n_collisions", 0) > 0),
        "odom_error_m": stats("odom_error_m", results),
        "odom_yaw_error_deg": stats("odom_yaw_error_deg", results),
        "failures": [{"episode": r["episode"], "name": r.get("name"), "reason": r["end_reason"],
                      "final_distance_m": r["final_distance_m"]}
                     for r in results if not r["success"]],
    }


def save_summary(run_dir: Path, summary: dict, filename: str = "summary.json") -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / filename
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return path


def save_fleet_report(run_dir: Path, report: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "fleet_run.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                            encoding="utf-8", errors="replace")
    return save_summary(run_dir, report["summary"])


BATCH_COLUMNS = ["run", "scenario", "tier", "condition", "complexity", "coordinator", "seed", "t_fail", "end_reason", "n_done", "n_tasks",
                 "success_rate", "makespan_s", "n_deadline_missed", "detection_latency_s", "reassignment_latency_s",
                 "recovery_time_s", "plan_restored_s", "orphans_delivered_s", "recovered", "n_reassignments", "n_overload_events", "n_spare_activations",
                 "n_decisions", "n_invalid_decisions", "robot_robot_collisions", "robot_env_collisions",
                 "total_path_m", "n_failures", "recovery_time_max_s", "all_recovered", "hazard_entries",
                 "hazard_time_s", "wall_intrusions", "n_rescues", "rescue_time_max_s", "fuel_m", "traffic_wait_s",
                 "llm_model", "llm_prompt", "llm_decisions", "llm_calls", "llm_first_valid", "llm_repaired",
                 "llm_fallbacks", "llm_infra_errors", "llm_deadline_exceeded", "llm_budget_exceeded", "llm_stale", "llm_guard_rejected", "llm_unnecessary_rejections", "llm_latency_mean_s", "llm_latency_total_s",
                 "llm_tokens_in", "llm_tokens_out", "llm_decode_tps_median", "llm_tokens_out_per_call_median",
                 "llm_cache_hits", "latency_scale", "sim_time_s", "wall_time_s", "run_dir", "hazard_p", "hazard_deaths", "direct_routes", "traffic_stuck", "paths_blocked_by_failed", "n_rescue_requests"]


def batch_row(summary: dict, meta: dict) -> dict:
    rec = (summary.get("recovery") or [{}])[0]
    row = {**{k: summary.get(k) for k in BATCH_COLUMNS}, **meta}
    row.update({k: rec.get(k) for k in ("detection_latency_s", "reassignment_latency_s", "recovery_time_s",
                                         "plan_restored_s", "orphans_delivered_s", "recovered")})
    row["t_fail"] = rec.get("t_fail", meta.get("t_fail"))
    row["total_path_m"] = round(sum((summary.get("path_length_m") or {}).values()), 3)
    recs = summary.get("recovery") or []
    row["n_failures"] = len(recs)
    times = [r.get("recovery_time_s") for r in recs]
    row["recovery_time_max_s"] = max(times) if recs and all(x is not None for x in times) else None
    row["all_recovered"] = all(r.get("recovered") is not False for r in recs) if recs else None
    return row


def save_batch(batch_dir: Path, rows: list[dict]) -> Path:
    import csv
    batch_dir.mkdir(parents=True, exist_ok=True)
    path = batch_dir / "batch.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BATCH_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (batch_dir / "batch.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return path
