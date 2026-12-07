import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAUSE = PROJECT_ROOT / "runs" / "QUEUE_PAUSE"


def log(msg: str, path: Path):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def main():
    jobs_path = Path(sys.argv[1]).resolve()
    qdir = jobs_path.parent
    state_path, log_path = qdir / "state.json", qdir / "queue.log"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": {}}
    jobs = json.loads(jobs_path.read_text())
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "job ids must be unique"
    log(f"queue: {len(jobs)} jobs, {len(state['done'])} done", log_path)
    for job in jobs:
        if job["id"] in state["done"]:
            continue
        while PAUSE.exists():
            log(f"paused ({PAUSE.name} exists); {job['id']} waiting", log_path)
            while PAUSE.exists():
                time.sleep(30)
            log("resumed", log_path)
        log(f"start {job['id']}", log_path)
        t0 = time.time()
        out = qdir / f"{job['id']}.log"
        with out.open("w") as f:
            tool = job.get("tool", "run_llm_pilot.py")
            rc = subprocess.call([sys.executable, str(PROJECT_ROOT / "tools" / tool), *job["args"]],
                                 stdout=f, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)
        lines = out.read_text(errors="replace").strip().splitlines()
        batch = lines[-1][3:].strip() if lines and lines[-1].startswith("-> ") else None
        mins = round((time.time() - t0) / 60, 1)
        if rc != 0 or batch is None:
            log(f"ERROR {job['id']} rc={rc} ({mins} min), last line: {lines[-1] if lines else ''}", log_path)
            continue
        state["done"][job["id"]] = {"batch": batch, "minutes": mins, "finished": time.strftime("%Y-%m-%d %H:%M")}
        state_path.write_text(json.dumps(state, indent=1, ensure_ascii=False))
        log(f"done {job['id']} ({mins} min) -> {batch}", log_path)
    log("QUEUE FINISHED", log_path)


if __name__ == "__main__":
    main()
