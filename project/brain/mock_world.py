import math

CONTACT_DIST_M = 0.19


class MockWorld:
    def __init__(self, robots: dict, failures=()):
        self.state = {rid: [r["start"][0], r["start"][1], math.radians(r["start"][2])] for rid, r in robots.items()}
        self.failures = {f["robot"]: f["t"] for f in failures}
        self.t = 0.0
        self.contacts: list[dict] = []
        self.towed: dict[str, tuple] = {}
        self._in_contact: set = set()

    def failed(self, rid: str) -> bool:
        return rid in self.failures and self.t >= self.failures[rid]

    def alive(self) -> dict:
        return {rid: not self.failed(rid) for rid in self.state}

    def hitch(self, rescuer: str, failed: str, length: float, hitch_back: float, towed_offset: float = 0.0):
        self.towed[failed] = (rescuer, length, hitch_back, towed_offset)

    def release(self, failed: str):
        self.towed.pop(failed, None)

    def _tow(self):
        for f, (rs, L, back, off) in self.towed.items():
            rx, ry, ryaw = self.state[rs]
            hx, hy = rx - back * math.cos(ryaw), ry - back * math.sin(ryaw)
            s = self.state[f]
            ex, ey = s[0] + off * math.cos(s[2]), s[1] + off * math.sin(s[2])
            dx, dy = ex - hx, ey - hy
            d = math.hypot(dx, dy)
            if d > L:
                ex, ey = hx + L * dx / d, hy + L * dy / d
            a = abs(off)
            cx, cy = s[0] - ex, s[1] - ey
            c = math.hypot(cx, cy)
            if a > 1e-9 and c > 1e-9:
                s[0], s[1] = ex + a * cx / c, ey + a * cy / c
                s[2] = math.atan2(ey - s[1], ex - s[0]) if off > 0 else math.atan2(s[1] - ey, s[0] - ex)
            else:
                s[0], s[1] = ex, ey

    def poses(self) -> dict:
        return {rid: tuple(s) for rid, s in self.state.items()}

    def step(self, cmds: dict, dt: float):
        for rid, (v, w) in cmds.items():
            if self.failed(rid):
                continue
            s = self.state[rid]
            s[0] += v * math.cos(s[2]) * dt
            s[1] += v * math.sin(s[2]) * dt
            s[2] = math.atan2(math.sin(s[2] + w * dt), math.cos(s[2] + w * dt))
        self._tow()
        self.t += dt
        hitched = {frozenset((f, v[0])) for f, v in self.towed.items()}
        ids = sorted(self.state)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                d = math.hypot(self.state[a][0] - self.state[b][0], self.state[a][1] - self.state[b][1])
                if frozenset((a, b)) in hitched:
                    continue
                if d < CONTACT_DIST_M and (a, b) not in self._in_contact:
                    self._in_contact.add((a, b))
                    self.contacts.append({"t": round(self.t, 3), "pair": [a, b],
                                          "pos": [round(self.state[a][0], 3), round(self.state[a][1], 3)]})
                elif d >= CONTACT_DIST_M:
                    self._in_contact.discard((a, b))

    def collisions_by_robot(self) -> dict:
        out = {rid: [] for rid in self.state}
        for c in self.contacts:
            a, b = c["pair"]
            out[a].append({"t": c["t"], "other": f"/World/Fleet/{b}/mock", "pos": c["pos"]})
            out[b].append({"t": c["t"], "other": f"/World/Fleet/{a}/mock", "pos": c["pos"]})
        return out
