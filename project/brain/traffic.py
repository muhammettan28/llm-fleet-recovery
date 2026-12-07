from .grid_map import GridMap

LOOKAHEAD = 2


def _corner(a: tuple, c: tuple):
    if a[0] != c[0] and a[1] != c[1]:
        return ("K", max(a[0], c[0]), max(a[1], c[1]))
    return None
BODY_R = 0.12


class Traffic:
    def __init__(self, grid: GridMap, lookahead: int = LOOKAHEAD, body_r: float = BODY_R, off=()):
        self.g = grid
        self.off = set(off)
        self.L = lookahead
        self.body_r = body_r
        self.holder: dict[tuple, str] = {}
        self.mine: dict[str, set] = {}
        self.bridge_holder: dict[str, str] = {}
        self.bridge_cells: dict[str, dict[str, set]] = {}
        self.blocked_by: dict[str, str | None] = {}
        self.dead: set = set()
        self.keep_out: dict[tuple, str] = {}
        self.rescuers: set = set()
        self.towing: dict[str, str] = {}
        self.lane_pass: set = set()

    def set_keep_out(self, failed: str, radius: int = 1):
        cells = {c for c in self.mine.get(failed, ()) if len(c) == 2}
        for c, r in cells:
            for dc in range(-radius, radius + 1):
                for dr in range(-radius, radius + 1):
                    n = (c + dc, r + dr)
                    if self.g.passable(*n) and n not in cells:
                        self.keep_out.setdefault(n, failed)

    def set_keep_out_cells(self, failed: str, cells):
        mine = {c for c in self.mine.get(failed, ()) if len(c) == 2}
        for n in cells:
            if self.g.passable(*n) and n not in mine:
                self.keep_out.setdefault(tuple(n), failed)

    def clear_keep_out(self, failed: str):
        self.keep_out = {c: f for c, f in self.keep_out.items() if f != failed}

    def mark_dead(self, rid: str):
        self.dead.add(rid)
        for bid in list(self.bridge_cells.pop(rid, {})):
            if self.bridge_holder.get(bid) == rid:
                del self.bridge_holder[bid]

    def bridge_cells_held_by_others(self, rid: str) -> set:
        return {c for b, h in self.bridge_holder.items() if h != rid for c in self.g.bridges[b]}

    def occupancy(self, x: float, y: float) -> set:
        r = self.body_r
        return {self.g.to_cell(x + dx, y + dy) for dx in (-r, 0.0, r) for dy in (-r, 0.0, r)}

    def occupy(self, rid: str, x: float, y: float):
        for c in self.occupancy(x, y):
            if self._free_for(rid, c):
                self._take(rid, c)

    def _take(self, rid: str, c: tuple):
        self.holder[c] = rid
        self.mine.setdefault(rid, set()).add(c)

    def _free_for(self, rid: str, c: tuple) -> bool:
        return self.holder.get(c) in (None, rid)

    def update(self, rid: str, x: float, y: float, path=None, idx: int = 0, active: bool = True) -> int:
        occ = self.occupancy(x, y)
        keep = set()
        for c in occ:
            if self._free_for(rid, c):
                keep.add(c)
                self._take(rid, c)
        k = 0
        self.blocked_by[rid] = None
        if path and active:
            for j in range(idx + 1, min(len(path), idx + 1 + self.L)):
                c = path[j]
                dead_side = self._dead_side(rid, path[j - 1], c) if "traffic" not in self.off else None
                if dead_side is not None:
                    self.blocked_by[rid] = dead_side
                    break
                if c in self.mine.get(rid, ()) and ("bridge_mutex" in self.off or self.g.bridge_of(c) is None or
                                                     self.bridge_holder.get(self.g.bridge_of(c)) == rid):
                    keep.add(c)
                    corner = _corner(path[j - 1], c)
                    if corner and self.holder.get(corner) == rid:
                        keep.add(corner)
                    k += 1
                    continue
                ok, need, bid, who = self._can_take(rid, path, j)
                if not ok:
                    self.blocked_by[rid] = who
                    break
                for n in need:
                    self._take(rid, n)
                    keep.add(n)
                if bid:
                    self.bridge_holder[bid] = rid
                    self.bridge_cells.setdefault(rid, {})[bid] = set(need)
                k += 1
        for bid, cells in list(self.bridge_cells.get(rid, {}).items()) if rid not in self.dead else []:
            inside = any(self.g.bridge_of(c) == bid for c in occ)
            ahead = path and any(self.g.bridge_of(c) == bid for c in path[idx:idx + 2])
            if inside or ahead:
                keep |= {c for c in cells if self.holder.get(c) == rid}
            else:
                del self.bridge_cells[rid][bid]
                if self.bridge_holder.get(bid) == rid:
                    del self.bridge_holder[bid]
        for c in list(self.mine.get(rid, ())):
            if c not in keep:
                self.mine[rid].discard(c)
                if self.holder.get(c) == rid:
                    del self.holder[c]
        return k

    def _dead_side(self, rid, a, c):
        if not self.dead or "corner" in self.off or a[0] == c[0] or a[1] == c[1]:
            return None
        towed = set(self.towing.values())
        for n in ((a[0], c[1]), (c[0], a[1])):
            h = self.holder.get(n)
            if h in self.dead and h != rid and h not in towed:
                return h
        return None

    def _can_take(self, rid, path, j):
        c = path[j]
        if "traffic" in self.off:
            return True, [c], None, None
        if c in self.keep_out and rid not in self.rescuers and rid not in self.lane_pass:
            return False, None, None, self.keep_out[c]
        side = []
        if j > 0 and "corner" not in self.off:
            corner = _corner(path[j - 1], c)
            if corner:
                side = [corner]
        partner = self.towing.get(rid)
        if side:
            h = self._dead_side(rid, path[j - 1], c)
            if h is not None:
                return False, None, None, h
        for n in [c] + side:
            if not self._free_for(rid, n) and self.holder.get(n) != partner:
                return False, None, None, self.holder.get(n)
        bid = None if "bridge_mutex" in self.off else self.g.bridge_of(c)
        if bid is None or self.bridge_holder.get(bid) == rid:
            return True, [n for n in [c] + side if self.holder.get(n) != partner or partner is None], None, None
        if self.bridge_holder.get(bid) not in (None, rid):
            return False, None, None, self.bridge_holder[bid]
        need, i = [], j
        while i < len(path) and self.g.bridge_of(path[i]) == bid:
            need.append(path[i])
            i += 1
        if i < len(path):
            need.append(path[i])
        need += side
        for n in need:
            if not self._free_for(rid, n) and self.holder.get(n) != partner:
                return False, None, None, self.holder.get(n)
        return True, [n for n in need if self.holder.get(n) != partner or partner is None], bid, None

    def hold_cells(self, rid: str, cells):
        for c in cells:
            if self._free_for(rid, c) and self.g.passable(*c):
                self._take(rid, c)

    def release_robot(self, rid: str):
        for c in self.mine.pop(rid, set()):
            if self.holder.get(c) == rid:
                del self.holder[c]
        for bid in list(self.bridge_cells.pop(rid, {})):
            if self.bridge_holder.get(bid) == rid:
                del self.bridge_holder[bid]

    def cells_of_others(self, rid: str) -> set:
        return {c for c, h in self.holder.items() if h != rid}
