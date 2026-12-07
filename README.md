# llm-fleet-recovery

Simulation testbed for multi-robot failure recovery comparing rule-based, auction, LLM and guarded hybrid coordinators, with decision latency counted on the simulated clock.

This repository contains the code and the data behind every number, table and figure of the paper *Language-model coordinators in multi-robot failure recovery: latency sets the cost, the deterministic layer supplies the gain* (under review).

## Contents

| Path | What it is |
|---|---|
| `project/brain/` | Fleet brain: scenario generator, grid planner, traffic rules, rescue, coordinators (C0 rule-based, C1 auction, C2 LLM, hybrid), verifier, improvement guard, control proposers, LLM client and prompts |
| `project/tools/` | Experiment drivers |
| `project/analysis/` | Statistical analysis; `out/` holds the resulting CSV files |
| `project/isaac_body/`, `project/sim/` | NVIDIA Isaac Sim robot bodies, towing and map scenes (physics validation) |
| `project/tests/` | Unit tests |
| `maps/` | The three hand-designed maps (easy, medium, hard) |
| `data/paper1_runs.tar.xz` | Run data used by the analysis (about 12 MB; 25,954 files) |

## Reproducing the analysis

Requirements: Python 3.14 with numpy 2.4, pandas 3.0, scipy 1.18, statsmodels 0.14 and matplotlib 3.11 (the versions used for the paper). No GPU is needed.

```bash
tar -xJf data/paper1_runs.tar.xz          # creates project/runs/
for s in analyze_main attribution robustness pvalue_sensitivity mixed_latency g14_hybrid_c1 \
         g15_proposers g16_exhaustive g17_validation g18_delayed isaac_validation isaac_contacts \
         supp_tables render_results; do
  python project/analysis/$s.py
done
```

Run the scripts from the repository root and in this order (`supp_tables.py` and `render_results.py` read the CSV files written by the others). The full analysis takes about five minutes on a desktop CPU.

Outputs:
- `project/analysis/out/*.csv`: all statistics reported in the paper (paired differences, bootstrap confidence intervals, Holm-adjusted p-values, non-inferiority tests);
- `paper/tables/sN_*.tex`: Supplementary Table S(N-1);
- `paper/figures/res_*.pdf`: the result figures.

Running the scripts on the included data reproduces the CSV files in `project/analysis/out/` exactly.

### About the data

Each run directory under `project/runs/` holds one batch of runs (`batch.csv`, one row per run) and one folder per run with its log `fleet_run.json`. To keep the archive small, a run log keeps only the parts the analysis reads: the run summary and the coordinator decisions; the Isaac Sim runs also keep events, collisions and the timeline samples at which a robot's state changes. `project/runs/queue*/` holds the job lists of all experimental conditions and the index of the finished jobs.

Job and folder names carry a condition label:

| Label | Condition |
|---|---|
| G2 | LLM coordinator C2, ten models, test set |
| G3 | Guarded hybrid on C0 |
| G4 | C2 without decision delay (counterfactual) |
| G5 | C2 with modelled hardware speed-ups (k = 2, 5, 10) |
| G6, G6R | Objective (safety or efficiency prompt) and hazard-zone loss probability; repeated rounds |
| G7 | C2 without the repair round |
| G8 | Guarded hybrid without hysteresis |
| G9 | Sampling temperature and repetitions |
| G10 | Paraphrased prompt |
| G11 | Hand-designed maps |
| G12 | Hybrid with and without the improvement guard |
| G13 | Targeted stress sets |
| G14 | Guarded hybrid on the auction C1 |
| G15 | Random and local-search proposers behind the guard |
| G16 | Exhaustive reference C1* |
| G17 | Validation set (seeds 530–589) |
| G18 | Latency-matched controls (delayed random proposer, delayed C0) |

### Validator messages

The validator's messages and the coordinators' decision rationales are in Turkish, exactly as they were produced in the experiments. The validator's messages were returned to the model in the repair round, inside an English prompt, and `project/analysis/robustness.py` classifies them by these texts (Supplementary Table S12). The prompts and the state given to the models are in English (`project/brain/prompts/`).

| Message (as logged) | Meaning |
|---|---|
| `biçim hatası: …`, `karar formatı geçersiz` | format error: … / invalid decision format |
| `JSON sözdizimi hatası: …`, `cevapta JSON nesnesi yok` | JSON syntax error / no JSON object in the answer |
| `bilinmeyen görev X` | unknown task X |
| `X iki kez atanmış` | X assigned twice |
| `T arızalı robota (R) atanmış` | T assigned to the failed robot R |
| `X kurtarma görevi; R kurtarıcı değil` | X is a rescue task; R is not the rescuer |
| `RS kurtarıcı; teslimat görevi (T) alamaz` | RS is the rescuer; it cannot take delivery task T |
| `RS kurtarıcı; teslimat filosuna aktive edilemez` | RS is the rescuer; it cannot join the delivery fleet |
| `R yedek; önce activate listesine eklenmeli` | R is a spare; it must first be listed in `activate` |
| `R arızalı, aktive edilemez` | R has failed and cannot be activated |
| `R kapasite aşımı (a>b)` | R over capacity (a > b) |
| `T rota modu geçersiz: …` | invalid route mode for T |
| `T R'in mevcut görevi, taşınamaz` | T is R's current task and cannot be moved |
| `T n s önce taşındı; m s dolmadan yeniden taşınamaz (histerezis)` | T was moved n s ago and cannot be moved again within m s (hysteresis) |
| `tehlike bütçesi aşımı: direct rotalar n geçiş istiyor, kalan m` | hazard budget exceeded: the direct routes need n crossings, m are left |
| `son koşul ihlali (gereksiz ret): [...] sahipsiz kaldı, ama onları alabilecek robot var` | postcondition violated: tasks left unassigned although a robot could take them |
| `üretim bütçesi aşıldı (n token)` | output budget exceeded (n tokens) |
| `karar süresi aşıldı (n s)` | decision time limit exceeded (n s) |
| `sahipsiz görevler en yakın uygun (yük<kapasite) aktif robota; yer yoksa yedeğe` | C0: orphaned tasks to the nearest eligible active robot (load < capacity), otherwise to the spare |
| `R aşırı yüklü: kuyruğun sonundan görev taşındı` | C0: R overloaded, a task moved from the end of its queue |
| `SSI açık artırma: …` | C1: sequential single-item auction, lowest bid wins |
| `tam arama: …` | C1*: exhaustive search |
| `[C0 fallback] …`, `[C0 fallback: karar bayatladı] …` | decision taken by the C0 fallback (because the LLM decision was invalid or stale) |
| `[hibrit] LLM kararı geçersiz: C0 planı korunur` | hybrid: LLM decision invalid, the C0 plan is kept |
| `atanabilir görev/robot yok (LLM çağrılmadı)` | nothing to assign (LLM not called) |

## Re-running the experiments

The experiments need [Ollama](https://ollama.com) 0.35.0 with the ten models listed in the paper (4-bit `Q4_K_M` quantisations; model digests in Supplementary Table S6) and a GPU with 16 GB of memory; the paper's runs used one NVIDIA GeForce RTX 5060 Ti.

- LLM conditions: the job lists in `project/runs/queue*/jobs.json` are run by `project/tools/gpu_queue.py`, one job at a time, through `project/tools/run_llm_pilot.py`.
- Conditions without an LLM: `project/tools/run_ablation.py` (rule ablations and robustness sets), `run_proposer.py` (control proposers), `run_delayed.py` (latency-matched controls), `run_exhaustive.py` (exhaustive reference) and `run_repeated.py` (repeated rounds).
- Physics validation: `project/tools/isaac_map_tests.py` (map tests) and `project/tools/isaac_runs.py` (coordinator runs) with NVIDIA Isaac Sim 6.0.0; set `ISAACSIM_PATH` to the Isaac Sim installation.

Seeds: test set 500–529 and validation set 530–589, 30 and 60 scenarios per difficulty tier.

## License

MIT License (see `LICENSE`); the code and the data are released under the same license.
