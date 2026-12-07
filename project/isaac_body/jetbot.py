import math

import numpy as np
import omni.usd

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.storage.native import get_assets_root_path

JETBOT_ASSET = "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
WHEEL_RADIUS = 0.0335
WHEEL_BASE = 0.1205
SPAWN_Z = 0.035
BODY_LINKS = ("chassis", "left_wheel", "right_wheel")


def ensure_jetbot(path: str, position=(0.0, 0.0, SPAWN_Z)) -> bool:
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(path).IsValid():
        return False
    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Isaac Sim asset root not found.")
    stage_utils.add_reference_to_stage(usd_path=assets_root + JETBOT_ASSET, path=path)
    XformPrim(path, reset_xform_op_properties=True).set_world_poses(positions=[list(position)])
    return True


def yaw_to_quat_wxyz(yaw: float):
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def yaw_from_quat_wxyz(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class JetBotBody:

    def __init__(self, path: str):
        self.path = path
        self.robot = Articulation(path)
        self.wheel_idx = None
        self.wheel_names = None

    def ready(self) -> bool:
        return self.robot.is_physics_tensor_entity_valid()

    def resolve_wheels(self):
        names = list(self.robot.dof_names)
        left = [n for n in names if "left" in n.lower()]
        right = [n for n in names if "right" in n.lower()]
        if len(left) != 1 or len(right) != 1:
            raise RuntimeError(f"could not identify the wheel joints: {names}")
        self.wheel_names = (left[0], right[0])
        self.wheel_idx = self.robot.get_dof_indices(list(self.wheel_names)).numpy().tolist()

    def set_wheels(self, left: float, right: float):
        self.robot.set_dof_velocity_targets(np.array([[left, right]], dtype=np.float32), dof_indices=self.wheel_idx)

    def wheel_angles(self):
        q = self.robot.get_dof_positions(dof_indices=self.wheel_idx).numpy()[0]
        return float(q[0]), float(q[1])

    def pose(self):
        pos, quat = self.robot.get_world_poses()
        p, q = pos.numpy()[0], quat.numpy()[0]
        return float(p[0]), float(p[1]), yaw_from_quat_wxyz(*map(float, q))

    def teleport(self, x: float, y: float, yaw_deg: float, z: float = SPAWN_Z):
        self.robot.set_world_poses(positions=[[x, y, z]], orientations=[yaw_to_quat_wxyz(math.radians(yaw_deg))])
        self.robot.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        self.set_wheels(0.0, 0.0)
