import math
from dataclasses import dataclass


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat_wxyz(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class GoToGoalController:

    max_linear: float = 0.25
    max_angular: float = 1.5
    k_linear: float = 0.8
    k_angular: float = 2.5
    goal_tolerance: float = 0.05
    turn_in_place_angle: float = 0.6

    def compute(self, x: float, y: float, yaw: float, goal_x: float, goal_y: float):
        dx, dy = goal_x - x, goal_y - y
        dist = math.hypot(dx, dy)
        if dist < self.goal_tolerance:
            return 0.0, 0.0, True

        heading_err = wrap_angle(math.atan2(dy, dx) - yaw)
        w = max(-self.max_angular, min(self.max_angular, self.k_angular * heading_err))

        if abs(heading_err) > self.turn_in_place_angle:
            v = 0.0
        else:
            v = min(self.max_linear, self.k_linear * dist) * math.cos(heading_err)
        return v, w, False
