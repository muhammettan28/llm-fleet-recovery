import argparse
import csv
import json
from pathlib import Path

import pandas as pd

import load

OUT = Path(__file__).resolve().parent / "out"


def run_contacts(run_dir, run, tier, seed, cond):
    d = json.loads((run_dir / "fleet_run.json").read_text())
    ev = d["events"]
    removed = [(e["t"], e["robot"], e["by"]) for e in ev if e["type"] == "robot_removed"]
    roles = {r: v["role"] for r, v in d["extra"]["scenario"]["robots"].items()}
    mk = d["summary"]["makespan_s"]
    tl = d["timeline"]

    def state(rid, t):
        s = None
        for ts, x in tl:
            if ts > t:
                break
            s = x.get(rid, [None] * 4)[3]
        return s

    rows = []
    events = [(c["t"], tuple(sorted(c["pair"])), "robot") for c in d["robot_robot_collisions"]]
    events += [(c["t"], (rid,), "env") for rid, lst in d["collisions"].items() for c in lst if c["kind"] == "env"]
    for t, robots, kind in sorted(events):
        before = [r for r in removed if r[0] <= t and (r[2] in robots or r[1] in robots)]
        last = before[-1] if before else None
        rows.append(dict(run=run, tier=tier, seed=seed, condition=cond, t=t, kind=kind, robots="-".join(robots),
                         roles="-".join(roles.get(r, "?") for r in robots),
                         states="-".join(str(state(r, t)) for r in robots),
                         after_release=last is not None,
                         released_robot=last[1] if last else None,
                         s_after_release=round(t - last[0], 1) if last else None,
                         pair_is_rescuer_and_released=bool(last) and kind == "robot" and set(robots) == {last[1], last[2]},
                         delivery_robot_involved=any(state(r, t) in ("ASSIGNED", "MOVING") and roles.get(r) != "rescuer"
                                                     for r in robots),
                         makespan_s=mk))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", help="Isaac run folder (default: the latest runs/*_isaac_runs)")
    a = ap.parse_args()
    d = Path(a.isaac) if a.isaac else sorted(p for p in load.RUNS.glob("2*_isaac_runs") if p.is_dir())[-1]
    ex = list(csv.DictReader(open(d / "isaac_extra.csv")))
    rows = []
    for r in ex:
        rows += run_contacts(d / r["run"], r["run"], r["tier"], int(r["seed"]), r["condition"])
    c = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    c.to_csv(OUT / "isaac_contacts.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Isaac folder: {d.name}, {len(ex)} runs; {len(c)} contact events in {c.run.nunique()} runs")
    print(c.groupby(["condition", "kind"]).agg(events=("t", "size"), runs=("run", "nunique"),
                                               after_release=("after_release", "sum"),
                                               rescuer_and_released=("pair_is_rescuer_and_released", "sum"),
                                               delivery_robot=("delivery_robot_involved", "sum"),
                                               s_min=("s_after_release", "min"),
                                               s_max=("s_after_release", "max")).to_string())
    print("\nby tier:", c.groupby("tier").size().to_dict(), " seeds:", sorted(c.seed.unique()))
    print("roles / states:", c.groupby(["kind", "roles", "states"]).size().to_dict())


if __name__ == "__main__":
    main()
