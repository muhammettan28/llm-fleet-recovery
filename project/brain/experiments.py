import random

from .scenario_gen import TIERS, generate
from .scenarios import ip3_chain, ip3_nofail

T_FAIL_RANGE = (5.0, 15.0)


def t_fail_for(seed: int) -> float:
    return round(random.Random(seed).uniform(*T_FAIL_RANGE), 2)


def ip3_batch(n_seeds: int = 10, seed0: int = 0) -> list[dict]:
    runs = [{"scenario": ip3_nofail(), "coordinator": "rule", "tag": "E0_nofail",
             "meta": {"condition": "E0", "seed": None}}]
    for seed in range(seed0, seed0 + n_seeds):
        tf = t_fail_for(seed)
        runs.append({"scenario": ip3_chain(tf), "coordinator": "rule", "tag": f"E1_seed{seed}",
                     "meta": {"condition": "E1", "seed": seed, "t_fail": tf}})
    tf = t_fail_for(seed0)
    runs.append({"scenario": ip3_chain(tf), "coordinator": "none", "tag": f"NOREC_seed{seed0}", "timeout_s": 90.0,
                 "meta": {"condition": "NO_RECOVERY", "seed": seed0, "t_fail": tf}})
    return runs


def grid_tiers(n_seeds: int = 10, seed0: int = 0, tiers=tuple(TIERS), with_e0: bool = True,
               with_norec: bool = True) -> list[dict]:
    runs = []
    for tier in tiers:
        for seed in range(seed0, seed0 + n_seeds):
            sc = generate(tier, seed)
            meta = {"tier": tier, "seed": seed, "complexity": sc["complexity"]["score"],
                    "t_fail": [f["t"] for f in sc["failures"]]}
            timeout = max(300.0, 4.0 * sc["nominal_makespan_s"])
            if with_e0:
                e0 = dict(sc, name=sc["name"] + "_nofail", failures=[])
                runs.append({"scenario": e0, "coordinator": "rule", "tag": f"{tier}_s{seed}_E0",
                             "timeout_s": timeout, "meta": {**meta, "condition": "E0"}})
            runs.append({"scenario": sc, "coordinator": "rule", "tag": f"{tier}_s{seed}_E1", "timeout_s": timeout,
                         "meta": {**meta, "condition": "E1"}})
            if with_norec:
                runs.append({"scenario": sc, "coordinator": "none", "tag": f"{tier}_s{seed}_NOREC",
                             "timeout_s": timeout, "meta": {**meta, "condition": "NO_RECOVERY"}})
    return runs


EXPERIMENTS = {"ip3_batch": ip3_batch, "grid_tiers": grid_tiers}
