import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

SCENE = {
    "WALL_H": 0.30,
    "WATER_H": 0.30,
    "PATCH_Z": 0.001,
    "BORDER_T": 0.10,
    "MARGIN": 3.0,
}
COLORS = {
    "#": (0.12, 0.12, 0.12), "~": (0.24, 0.68, 1.0), "=": (0.40, 0.18, 0.08), "H": (0.95, 0.28, 0.13),
    "F": (1.0, 0.79, 0.26), "G": (0.40, 0.84, 0.46), "S": (0.55, 0.55, 0.55), "floor": (0.92, 0.92, 0.92),
    "border": (0.46, 0.46, 0.46),
}
ROOT = "/World/Map"


def merge_rects(cells: set) -> list[tuple]:
    left, out = set(cells), []
    while left:
        c0, r0 = min(left, key=lambda x: (x[1], x[0]))
        w = 1
        while (c0 + w, r0) in left:
            w += 1
        h = 1
        while all((c, r0 + h) in left for c in range(c0, c0 + w)):
            h += 1
        for c in range(c0, c0 + w):
            for r in range(r0, r0 + h):
                left.discard((c, r))
        out.append((c0, r0, w, h))
    return sorted(out)


def _matte(stage, color) -> UsdShade.Material:
    name = "M_" + "_".join(f"{int(v * 255):03d}" for v in color)
    if stage.GetPrimAtPath(f"/World/Looks/{name}").IsValid():
        return UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/{name}"))
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _box(stage, path, center, size, color, collide: bool, visible: bool = True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_matte(stage, color))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if not visible:
        UsdGeom.Imageable(cube).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return cube


def build(data: dict, stage: Usd.Stage, root: str = ROOT) -> dict:
    m = data["map"]
    W, H, cell = m["width"], m["height"], m["cell"]
    ox, oy = m.get("origin", [0.0, 0.0])
    rows = m["rows"]

    def kind(c, r):
        return rows[r][c]

    UsdGeom.Xform.Define(stage, root)
    cells = {}
    for r in range(H):
        for c in range(W):
            cells.setdefault(kind(c, r), set()).add((c, r))
    targets = {tuple(x) for x in data.get("target_cells", [])}
    fuel = {tuple(x) for x in data.get("fuel_cells", [])}
    starts = {rid: tuple(v["start_cell"]) for rid, v in data["robots"].items()}
    summary = {"walls": [], "water": [], "patches": {}, "starts": {}}

    def center_of(c0, r0, w, h, z, hz):
        return (ox + (c0 + w / 2) * cell, oy + (r0 + h / 2) * cell, z + hz / 2)

    mg = SCENE["MARGIN"]
    _box(stage, f"{root}/Floor", (ox + W * cell / 2, oy + H * cell / 2, -0.05),
         (W * cell + 2 * mg, H * cell + 2 * mg, 0.1), COLORS["floor"], collide=True)
    for i, (c0, r0, w, h) in enumerate(merge_rects(cells.get("#", set()))):
        _box(stage, f"{root}/Walls/W{i:03d}", center_of(c0, r0, w, h, 0.0, SCENE["WALL_H"]),
             (w * cell, h * cell, SCENE["WALL_H"]), COLORS["#"], collide=True)
        summary["walls"].append((c0, r0, w, h))
    for i, (c0, r0, w, h) in enumerate(merge_rects(cells.get("~", set()))):
        _box(stage, f"{root}/Water/Surface{i:03d}", center_of(c0, r0, w, h, 0.0, SCENE["PATCH_Z"]),
             (w * cell, h * cell, SCENE["PATCH_Z"]), COLORS["~"], collide=False)
        _box(stage, f"{root}/Water/Block{i:03d}", center_of(c0, r0, w, h, 0.0, SCENE["WATER_H"]),
             (w * cell, h * cell, SCENE["WATER_H"]), COLORS["~"], collide=True, visible=False)
        summary["water"].append((c0, r0, w, h))
    painted = {"Bridges": ("=", cells.get("=", set())), "DeadZones": ("H", cells.get("H", set())),
               "Fuel": ("F", fuel), "Target": ("G", targets), "Starts": ("S", set(starts.values()))}
    for name, (k, cs) in painted.items():
        summary["patches"][k] = []
        for i, (c0, r0, w, h) in enumerate(merge_rects(cs)):
            _box(stage, f"{root}/{name}/P{i:03d}", center_of(c0, r0, w, h, 0.0, SCENE["PATCH_Z"]),
                 (w * cell, h * cell, SCENE["PATCH_Z"]), COLORS[k], collide=False)
            summary["patches"][k].append((c0, r0, w, h))
    t, Wm, Hm = SCENE["BORDER_T"], W * cell, H * cell
    for name, ctr, size in (("S", (ox + Wm / 2, oy - t / 2), (Wm + 2 * t, t)),
                            ("N", (ox + Wm / 2, oy + Hm + t / 2), (Wm + 2 * t, t)),
                            ("W", (ox - t / 2, oy + Hm / 2), (t, Hm)),
                            ("E", (ox + Wm + t / 2, oy + Hm / 2), (t, Hm))):
        _box(stage, f"{root}/Border/{name}", (*ctr, SCENE["WALL_H"] / 2), (*size, SCENE["WALL_H"]),
             COLORS["border"], collide=True)
    for rid, (c, r) in starts.items():
        summary["starts"][rid] = (ox + (c + 0.5) * cell, oy + (r + 0.5) * cell)
    UsdLux.DomeLight.Define(stage, f"{root}/Dome").CreateIntensityAttr(800.0)
    sun = UsdLux.DistantLight.Define(stage, f"{root}/Sun")
    sun.CreateIntensityAttr(400.0)
    sun.CreateAngleAttr(5.0)
    info = stage.GetPrimAtPath(root)
    info.CreateAttribute("fleet:map_json", Sdf.ValueTypeNames.String).Set(json.dumps(
        {"rows": rows, "zones": m.get("zones"), "bridges": m.get("bridges"), "starts": starts,
         "target_cells": sorted(targets), "fuel_cells": sorted(fuel), "cell": cell, "origin": [ox, oy]}))
    return summary


def write_scene(map_json: Path, out_usd: Path) -> dict:
    data = json.loads(Path(map_json).read_text())
    stage = Usd.Stage.CreateNew(str(out_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    summary = build(data, stage)
    stage.GetRootLayer().Save()
    return summary


def rasterize(usd_path: Path) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    info = json.loads(stage.GetPrimAtPath(ROOT).GetAttribute("fleet:map_json").Get())
    cell, (ox, oy) = info["cell"], info["origin"]
    H, W = len(info["rows"]), len(info["rows"][0])
    grid = {(c, r): "." for c in range(W) for r in range(H)}
    order = [("Water/Block", "~"), ("Walls/", "#"), ("Bridges/", "="), ("DeadZones/", "H"), ("Fuel/", "F"),
             ("Target/", "G"), ("Starts/", "S")]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    collide = {}
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        for key, k in order:
            if p.startswith(f"{ROOT}/{key}") and prim.IsA(UsdGeom.Cube):
                rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                lo, hi = rng.GetMin(), rng.GetMax()
                c0, c1 = round((lo[0] - ox) / cell), round((hi[0] - ox) / cell)
                r0, r1 = round((lo[1] - oy) / cell), round((hi[1] - oy) / cell)
                for c in range(c0, c1):
                    for r in range(r0, r1):
                        grid[(c, r)] = k
                mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                collide[p] = (prim.HasAPI(UsdPhysics.CollisionAPI), round(hi[2], 4),
                              bool(mat) and mat.GetPrim().IsValid())
    return {"grid": grid, "collide": collide, "info": info}
