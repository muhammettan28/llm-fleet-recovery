import omni.usd
from pxr import Gf, Sdf, UsdPhysics

from .fleet import robot_path

TOW_ROOT = "/World/Tow"
_SAVED: dict = {}


def _stage():
    return omni.usd.get_context().get_stage()


def free_wheels(rid: str):
    stage = _stage()
    n = 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(robot_path(rid) + "/"):
            continue
        if prim.HasAPI(UsdPhysics.DriveAPI):
            for inst in ("angular", "linear"):
                drive = UsdPhysics.DriveAPI.Get(prim, inst)
                if drive and drive.GetDampingAttr().IsValid():
                    key = (str(prim.GetPath()), inst)
                    _SAVED.setdefault(key, (drive.GetDampingAttr().Get(), drive.GetStiffnessAttr().Get(),
                                            drive.GetMaxForceAttr().Get()))
                    drive.GetDampingAttr().Set(0.0)
                    drive.GetStiffnessAttr().Set(0.0)
                    drive.GetMaxForceAttr().Set(0.0)
                    n += 1
    return n


def hitch(rescuer: str, failed: str, length: float, hitch_back: float, towed_offset: float = 0.0) -> str:
    stage = _stage()
    path = f"{TOW_ROOT}/{failed}"
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    j = UsdPhysics.DistanceJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([Sdf.Path(f"{robot_path(rescuer)}/chassis")])
    j.CreateBody1Rel().SetTargets([Sdf.Path(f"{robot_path(failed)}/chassis")])
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(-hitch_back, 0.0, 0.0))
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(float(towed_offset), 0.0, 0.0))
    j.CreateMinDistanceAttr().Set(float(length))
    j.CreateMaxDistanceAttr().Set(float(length))
    j.CreateCollisionEnabledAttr().Set(False)
    j.CreateExcludeFromArticulationAttr().Set(True)
    free_wheels(failed)
    return path


def release(failed: str):
    stage = _stage()
    path = f"{TOW_ROOT}/{failed}"
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)


def reset_all():
    stage = _stage()
    if stage.GetPrimAtPath(TOW_ROOT).IsValid():
        stage.RemovePrim(TOW_ROOT)
    for (path, inst), (damp, stiff, maxf) in list(_SAVED.items()):
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(path), inst)
        if drive:
            drive.GetDampingAttr().Set(damp)
            drive.GetStiffnessAttr().Set(stiff)
            drive.GetMaxForceAttr().Set(maxf)
    _SAVED.clear()


def apply_events(events: list[dict]):
    for ev in events:
        if ev["type"] == "hitch":
            hitch(ev["rescuer"], ev["failed"], ev["length"], ev["hitch_back"], ev.get("towed_offset", 0.0))
        elif ev["type"] == "release":
            release(ev["failed"])
