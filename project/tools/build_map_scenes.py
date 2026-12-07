import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from isaac_body.map_scene import ROOT, SCENE, rasterize, write_scene

GROUND_MAX_Z = 0.02
TIERS = {"easy": "proposal_easy", "medium": "proposal_medium", "hard": "proposal_hard"}


def check(tier: str) -> list[str]:
    src = REPO / "maps" / f"{TIERS[tier]}.json"
    out = PROJECT_ROOT / "sim" / "scenes" / f"map_{tier}.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    data = json.loads(src.read_text())
    summary = write_scene(src, out)
    back = rasterize(out)
    errs = []
    rows = data["map"]["rows"]
    targets = {tuple(x) for x in data["target_cells"]}
    fuel = {tuple(x) for x in data["fuel_cells"]}
    for r, row in enumerate(rows):
        for c, k in enumerate(row):
            want = k
            if (c, r) in targets:
                want = "G"
            if (c, r) in fuel:
                want = "F"
            got = back["grid"][(c, r)]
            if got != want:
                errs.append(f"cell ({c},{r}): map '{want}', scene '{got}'")
    for path, (col, top, has_mat) in back["collide"].items():
        if not has_mat and "/Water/Block" not in path:
            errs.append(f"{path}: material missing in the scene")
        solid = "/Walls/" in path or "/Water/Block" in path
        if solid and not col:
            errs.append(f"{path} must have collision enabled")
        if not solid and (col or top > GROUND_MAX_Z):
            errs.append(f"{path} painted surface: collision={col}, top={top} (must not exceed {GROUND_MAX_Z})")
    from brain.scenario_gen import generate_fixed
    sc = generate_fixed(tier, 500, maps_dir=REPO / "maps")
    for rid, (x, y) in summary["starts"].items():
        mx, my = sc["robots"][rid]["start"][:2]
        if abs(mx - x) > 1e-9 or abs(my - y) > 1e-9:
            errs.append(f"{rid} start: scene ({x},{y}) MockWorld ({mx},{my})")
    raster = {"width": len(rows[0]), "height": len(rows), "cell": data["map"]["cell"],
              "grid": {f"{c},{r}": k for (c, r), k in back["grid"].items()}, "starts": summary["starts"],
              "n_walls": len(summary["walls"]), "n_water": len(summary["water"]),
              "patches": {k: len(v) for k, v in summary["patches"].items()}, "scene": SCENE}
    (out.parent / f"map_{tier}_raster.json").write_text(json.dumps(raster))
    print(f"{tier:6} -> {out.name}: wall boxes {len(summary['walls'])}, water {len(summary['water'])}, "
          f"painted {raster['patches']} | {'OK (identical cell by cell)' if not errs else f'{len(errs)} ERRORS'}")
    for e in errs[:10]:
        print("   ", e)
    return errs


if __name__ == "__main__":
    bad = sum(len(check(t)) for t in TIERS)
    sys.exit(1 if bad else 0)
