import sys, json
sys.path.insert(0, 'project'); sys.path.insert(0, 'project/tools')
from brain.llm_client import OllamaClient
from brain.scenario_gen import generate, generate_fixed
from run_mock_fleet import run
ROOT = 'project'
job = [j for j in json.load(open(ROOT + '/runs/queue/jobs.json')) if j['id'] == sys.argv[1]][0]
a = job['args']; get = lambda f, d=None: a[a.index(f) + 1] if f in a else d
model, think = get('--model'), {'true': True, 'false': False}.get(get('--think', 'false'), get('--think'))
structured = "extract" if model.startswith("phi4-reasoning") else ((think is False) and not model.startswith("deepseek-r1"))
c = OllamaClient(model=model, think=think, timeout_s=300.0 * float(get('--latency-scale', 1)), structured=structured,
                 cache_dir=ROOT + '/runs/llm_cache', temperature=float(get('--temperature', 0)), seed=int(get('--llm-seed', 0)))
c.url = 'http://127.0.0.1:9'
coord = {"client": c, "prompt": get('--prompt'), "repair": '--no-repair' not in a, "history_k": 5, "hybrid": '--hybrid' in a,
         "latency_scale": float(get('--latency-scale', 1)), "hysteresis_s": float(get('--hysteresis')) if get('--hysteresis') else None,
         "no_delay": '--no-delay' in a, "guard": '--guard' in a, "cold_start_latency_s": 0.0}
tier, seed = sys.argv[2], int(sys.argv[3])
sc = generate_fixed(tier, seed) if '--fixed' in a else generate(tier, seed)
if '--stress' in a:
    from run_ablation import bridge_stress; sc = bridge_stress(sc)
sc = dict(sc, hazard_fail_p=float(get('--hazard-p', 0)))
b, w = run(sc, coord, timeout=4 * sc['nominal_makespan_s'], return_world=True)
s = b.report()['summary']
print('tasks', s['n_done'], '/', s['n_tasks'], 'sim', s['sim_time_s'], 'mk', s['makespan_s'], 'cache hits', c.cache_hits, 'infrastructure errors', s.get('llm_infra_errors'))
