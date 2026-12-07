import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS = [("qwen3:8b", "false"), ("ministral-3:14b", "false"), ("nemotron-3-nano:4b", "true"),
          ("qwen3:14b", "true"), ("gemma4:26b", "true"), ("gemma4:12b", "true"), ("qwen3.5:4b", "true"),
          ("qwen3.5:9b", "true"), ("deepseek-r1:8b", "true"), ("phi4-reasoning:plus", "true")]
SLOW = ["qwen3:14b", "gemma4:26b", "gemma4:12b", "qwen3.5:4b", "qwen3.5:9b", "deepseek-r1:8b", "phi4-reasoning:plus"]
REPRESENTATIVE = ["ministral-3:14b", "nemotron-3-nano:4b", "qwen3:14b", "deepseek-r1:8b"]
D19_MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b", "qwen3:14b"]
TIERS = ["easy", "medium", "hard"]
BASE = ["--tiers", *TIERS, "--seeds", "30", "--seed0", "500"]


def short(m):
    return m.replace(":", "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2-prompt", required=True)
    ap.add_argument("--hybrid-prompt", required=True)
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--hysteresis", default="30")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "queue" / "jobs.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="smoke test: one seed per job type (900, outside the test set), one fast model (qwen3:8b), no duplicates")
    a = ap.parse_args()
    global BASE
    if a.smoke:
        BASE = ["--tiers", *TIERS, "--seeds", "1", "--seed0", "900"]
    think = dict(MODELS)
    hyb = ["--hybrid", "--hysteresis", a.hysteresis] + (["--guard"] if a.guard else [])
    jobs = []

    def add(jid, model, *extra, c0=False):
        jobs.append({"id": jid, "args": [*BASE, "--model", model, "--think", think[model], *extra,
                                         *([] if c0 else ["--no-c0"])]})

    for i, (m, _) in enumerate(MODELS):
        add(f"G2_{short(m)}", m, "--prompt", a.c2_prompt, c0=(i == 0))
    for m, _ in MODELS:
        add(f"G3_{short(m)}", m, "--prompt", a.hybrid_prompt, *hyb)
    for m, _ in MODELS:
        add(f"G4_{short(m)}", m, "--prompt", a.c2_prompt, "--no-delay")
    e_c2, e_hyb = a.c2_prompt[:2] + "e", a.hybrid_prompt[:2] + "e"
    for m in D19_MODELS:
        add(f"G6_{short(m)}_eff_p0_c2", m, "--prompt", e_c2)
        add(f"G6_{short(m)}_eff_p0_hyb", m, "--prompt", e_hyb, *hyb)
        add(f"G6_{short(m)}_safe_p0.3_c2", m, "--prompt", a.c2_prompt, "--hazard-p", "0.3", c0=(m == D19_MODELS[0]))
        add(f"G6_{short(m)}_safe_p0.3_hyb", m, "--prompt", a.hybrid_prompt, *hyb, "--hazard-p", "0.3")
        add(f"G6_{short(m)}_eff_p0.3_c2", m, "--prompt", e_c2, "--hazard-p", "0.3")
        add(f"G6_{short(m)}_eff_p0.3_hyb", m, "--prompt", e_hyb, *hyb, "--hazard-p", "0.3")
    for m in ["qwen3:8b", "qwen3:14b"]:
        for obj, pr in (("safe", a.c2_prompt), ("eff", e_c2)):
            jobs.append({"id": f"G6R_{short(m)}_{obj}", "tool": "run_repeated.py",
                         "args": [*BASE, "--p", "0.3", "--model", m, "--think", think[m], "--prompt", pr]})
    for m in ["qwen3:8b", "ministral-3:14b", "qwen3:14b", "gemma4:26b"]:
        add(f"G7_{short(m)}_norepair", m, "--prompt", a.c2_prompt, "--no-repair")
    for m in ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b", "qwen3:14b", "gemma4:26b"]:
        add(f"G8_{short(m)}_nohyst", m, "--prompt", a.hybrid_prompt, "--hybrid", *(["--guard"] if a.guard else []))
    for m in ["qwen3:8b", "qwen3:14b"]:
        for r in (1, 2, 3):
            add(f"G9_{short(m)}_T0.7_r{r}", m, "--prompt", a.c2_prompt, "--temperature", "0.7", "--llm-seed", str(r))
    for m in ["qwen3:8b", "qwen3:14b"]:
        add(f"G10_{short(m)}_paraphrase", m, "--prompt", a.c2_prompt[:2] + "p")
    for i, m in enumerate(REPRESENTATIVE):
        add(f"G11_{short(m)}_c2", m, "--prompt", a.c2_prompt, "--fixed", c0=(i == 0))
        add(f"G11_{short(m)}_hyb", m, "--prompt", a.hybrid_prompt, *hyb, "--fixed")
    for m in ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b"]:
        for pr, g in (("v4", False), ("v5", False), ("v5", True)):
            add(f"G12_{short(m)}_{pr}{'_guard' if g else ''}", m, "--prompt", pr, "--hybrid", "--hysteresis",
                a.hysteresis, *(["--guard"] if g else []))
    G13_MODELS = ["qwen3:8b", "ministral-3:14b", "nemotron-3-nano:4b", "deepseek-r1:8b"]
    for fam, tiers in (("gen", ["medium", "hard"]), ("fixed", ["easy", "medium", "hard"])):
        base = ["--tiers", *tiers, "--seeds", BASE[BASE.index("--seeds") + 1], "--seed0", BASE[BASE.index("--seed0") + 1]]
        for i, m in enumerate(G13_MODELS):
            extra = ["--stress"] + (["--fixed"] if fam == "fixed" else [])
            jobs.append({"id": f"G13_{fam}_{short(m)}_c2", "args": [*base, "--model", m, "--think", think[m],
                                                                     "--prompt", a.c2_prompt, *extra,
                                                                     *([] if i == 0 else ["--no-c0"])]})
            jobs.append({"id": f"G13_{fam}_{short(m)}_hyb", "args": [*base, "--model", m, "--think", think[m],
                                                                      "--prompt", a.hybrid_prompt, *hyb, *extra, "--no-c0"]})
    for m in SLOW:
        for k in ("2", "5", "10"):
            add(f"G5_{short(m)}_k{k}", m, "--prompt", a.c2_prompt, "--latency-scale", k)
    if a.smoke:
        seen, smoke = set(), []
        for j in jobs:
            args = list(j["args"])
            i = args.index("--model")
            args[i + 1], args[i + 3] = "qwen3:8b", "false"
            key = (j.get("tool"), tuple(args))
            if key not in seen:
                seen.add(key)
                smoke.append(dict(j, id="SMOKE_" + j["id"].split("_")[0] + f"_{len(smoke)}", args=args))
        jobs = smoke
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} jobs -> {out}")


if __name__ == "__main__":
    main()
