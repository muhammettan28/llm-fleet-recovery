import argparse
import json
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ref_for(batch_dir: Path) -> dict:
    dec, pre, load = [], [], []
    for f in batch_dir.glob("*/fleet_run.json"):
        for d in json.loads(f.read_text()).get("decisions", []):
            for c in (d.get("llm") or {}).get("calls", []):
                if c.get("cached") or not c.get("decode_tps") or not c.get("prefill_tps"):
                    continue
                dec.append(c["decode_tps"])
                pre.append(c["prefill_tps"])
                load.append(c.get("load_s") or 0.0)
    if not dec:
        raise ValueError(f"{batch_dir}: no uncached call")
    return {"decode_tps": statistics.median(dec), "prefill_tps": statistics.median(pre),
            "load_s": statistics.median(load), "n_calls": len(dec), "source": str(batch_dir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["nemotron-3-nano:4b", "deepseek-r1:8b"])
    a = ap.parse_args()
    done = json.loads((PROJECT_ROOT / "runs" / "queue" / "state.json").read_text())["done"]
    out = {}
    for m in a.models:
        job = f"G2_{m.replace(':', '-')}"
        if job not in done:
            print(f"{m}: {job} not finished yet")
            continue
        out[m] = ref_for(Path(done[job]["batch"]).parent)
        print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[m].items() if k != "source"})
    path = PROJECT_ROOT / "runs" / "isaac" / "latency_ref.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **out}, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
