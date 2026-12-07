from collections import defaultdict

import omni.usd
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom

GROUND_MAX_Z = 0.02
DEBOUNCE_S = 0.5


class CollisionMonitor:
    def __init__(self, robot_path: str, link_names, clock):
        self.robot_path = robot_path.rstrip("/") + "/"
        self.clock = clock
        self.enabled = False
        self.events = []
        self._active = defaultdict(int)
        self._last_lost = {}
        self._ground = {}
        stage = omni.usd.get_context().get_stage()
        self._bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for name in link_names:
            prim = stage.GetPrimAtPath(self.robot_path + name)
            if not prim.IsValid():
                raise RuntimeError(f"link not found: {prim.GetPath()}")
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)

    def reset(self):
        self.events = []

    def close(self):
        self.sub = None

    def _is_ground(self, collider_path: str) -> bool:
        if collider_path not in self._ground:
            prim = omni.usd.get_context().get_stage().GetPrimAtPath(collider_path)
            rng = self._bbox.ComputeWorldBound(prim).ComputeAlignedRange() if prim.IsValid() else None
            self._ground[collider_path] = rng is not None and not rng.IsEmpty() and rng.GetMax()[2] < GROUND_MAX_Z
        return self._ground[collider_path]

    def _on_contacts(self, headers, data):
        for h in headers:
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            own0, own1 = a0.startswith(self.robot_path), a1.startswith(self.robot_path)
            if own0 == own1:
                continue
            c0 = str(PhysicsSchemaTools.intToSdfPath(h.collider0))
            c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            other_actor, other_col, own_col = (a1, c1, c0) if own0 else (a0, c0, c1)
            if self._is_ground(other_col):
                continue
            t = self.clock()
            if h.type == ContactEventType.CONTACT_FOUND:
                if self.enabled and self._active[other_actor] == 0 and \
                        t - self._last_lost.get(other_actor, -1e9) > DEBOUNCE_S:
                    pos = None
                    if h.num_contact_data > 0:
                        p = data[h.contact_data_offset].position
                        pos = [round(p[0], 3), round(p[1], 3), round(p[2], 3)]
                    self.events.append({"t": round(t, 3), "other": other_col, "robot_part": own_col, "pos": pos})
                self._active[other_actor] += 1
            elif h.type == ContactEventType.CONTACT_LOST:
                self._active[other_actor] = max(0, self._active[other_actor] - 1)
                self._last_lost[other_actor] = t
