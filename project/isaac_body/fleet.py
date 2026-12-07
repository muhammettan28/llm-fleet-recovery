import numpy as np

from isaacsim.robot.experimental.wheeled_robots.controllers.differential_controller import DifferentialController

from . import jetbot

FLEET_ROOT = "/World/Fleet"


def robot_path(rid: str) -> str:
    return f"{FLEET_ROOT}/{rid}"


def ensure_fleet(robots: dict) -> list[str]:
    added = []
    for rid, r in robots.items():
        if jetbot.ensure_jetbot(robot_path(rid), position=(r["start"][0], r["start"][1], jetbot.SPAWN_Z)):
            added.append(rid)
    return added


class FleetBody:

    def __init__(self, robot_ids):
        self.bodies = {rid: jetbot.JetBotBody(robot_path(rid)) for rid in robot_ids}
        self.diff_drive = DifferentialController(wheel_radius=jetbot.WHEEL_RADIUS, wheel_base=jetbot.WHEEL_BASE,
                                                 max_wheel_speed=20.0)
        self._resolved = False

    def ready(self) -> bool:
        if not all(b.ready() for b in self.bodies.values()):
            return False
        if not self._resolved:
            for b in self.bodies.values():
                b.resolve_wheels()
            self._resolved = True
        return True

    def teleport(self, robots: dict):
        for rid, r in robots.items():
            self.bodies[rid].teleport(*r["start"])

    def poses(self) -> dict:
        return {rid: b.pose() for rid, b in self.bodies.items()}

    def apply(self, cmds: dict):
        for rid, (v, w) in cmds.items():
            left, right = self.diff_drive.forward(np.array([v, w]))
            self.bodies[rid].set_wheels(float(left), float(right))

    def stop_all(self):
        for b in self.bodies.values():
            b.set_wheels(0.0, 0.0)
