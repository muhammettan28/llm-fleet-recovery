import heapq
import math

FREE, WALL, HAZARD, DEPOT, GOAL, START = ".", "#", "H", "D", "G", "S"
WATER, BRIDGE, FUEL = "~", "=", "F"
HAZARD_COST = 5.0
ROUTE_MODES = ("safe", "direct")
_SQ2 = math.sqrt(2.0)
_MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, _SQ2), (1, -1, _SQ2), (-1, 1, _SQ2), (-1, -1, _SQ2)]


class GridMap:
    def __init__(self, width: int = 20, height: int = 20, cell: float = 0.5, origin=(0.0, 0.0),
                 hazard_cost: float = HAZARD_COST):
        self.w, self.h, self.cell = width, height, cell
        self.ox, self.oy = origin
        self.hazard_cost = hazard_cost
        self.grid = [[FREE] * width for _ in range(height)]
        self.zones: dict[str, list[tuple]] = {}
        self._zone_of: dict[tuple, str] = {}
        self.bridges: dict[str, list[tuple]] = {}
        self._bridge_of: dict[tuple, str] = {}
        self._cache: dict[tuple, list | None] = {}

    def set(self, c: int, r: int, kind: str):
        self.grid[r][c] = kind
        self._cache.clear()

    def get(self, c: int, r: int) -> str:
        return self.grid[r][c]

    def add_zone(self, zid: str, cells):
        self.zones[zid] = [tuple(x) for x in cells]
        for c, r in self.zones[zid]:
            self.set(c, r, HAZARD)
            self._zone_of[(c, r)] = zid

    def add_bridge(self, bid: str, cells):
        self.bridges[bid] = [tuple(x) for x in cells]
        for c in self.bridges[bid]:
            self._bridge_of[c] = bid

    def bridge_of(self, cell: tuple) -> str | None:
        return self._bridge_of.get(cell)

    def detect_bridges(self, extra: list | None = None):
        narrow = set()
        for r in range(self.h):
            for c in range(self.w):
                if not self.passable(c, r):
                    continue
                if (not self.passable(c - 1, r) and not self.passable(c + 1, r)) or \
                        (not self.passable(c, r - 1) and not self.passable(c, r + 1)):
                    narrow.add((c, r))
                    continue
                nb = [(dc, dr) for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)) if self.passable(c + dc, r + dr)]
                if len(nb) == 2 and nb[0][0] != -nb[1][0] and nb[0][1] != -nb[1][1]:
                    dc, dr = nb[0][0] + nb[1][0], nb[0][1] + nb[1][1]
                    if not self.passable(c + dc, r + dr):
                        narrow.add((c, r))
        groups = [set(map(tuple, g)) for g in (extra or [])]
        pool = set(narrow) - set().union(*groups) if groups else set(narrow)
        while pool:
            seed = pool.pop()
            comp, stack = {seed}, [seed]
            while stack:
                c, r = stack.pop()
                for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
                    if n in pool:
                        pool.discard(n)
                        comp.add(n)
                        stack.append(n)
            groups.append(comp)
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if any((c + dc, r + dr) in groups[j] for c, r in groups[i]
                           for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        groups[i] |= groups.pop(j)
                        merged = True
                        break
                if merged:
                    break
        self.bridges, self._bridge_of = {}, {}
        for k, g in enumerate(sorted(groups, key=lambda g: min(g))):
            self.add_bridge(f"B{k + 1}", sorted(g))

    def cells_of(self, kind: str) -> list[tuple]:
        return [(c, r) for r in range(self.h) for c in range(self.w) if self.grid[r][c] == kind]

    def inside(self, c: int, r: int) -> bool:
        return 0 <= c < self.w and 0 <= r < self.h

    def passable(self, c: int, r: int) -> bool:
        return self.inside(c, r) and self.grid[r][c] not in (WALL, WATER)

    def to_world(self, c: int, r: int) -> tuple:
        return ((c + 0.5) * self.cell + self.ox, (r + 0.5) * self.cell + self.oy)

    def to_cell(self, x: float, y: float) -> tuple:
        return (min(self.w - 1, max(0, int((x - self.ox) // self.cell))),
                min(self.h - 1, max(0, int((y - self.oy) // self.cell))))

    def zone_at(self, x: float, y: float, inset: float = 0.0) -> str | None:
        z = self._zone_of.get(self.to_cell(x, y))
        if z is None or inset <= 0:
            return z
        for dx, dy in ((inset, 0), (-inset, 0), (0, inset), (0, -inset)):
            if self._zone_of.get(self.to_cell(x + dx, y + dy)) != z:
                return None
        return z

    def is_wall_xy(self, x: float, y: float) -> bool:
        c, r = int((x - self.ox) // self.cell), int((y - self.oy) // self.cell)
        return not self.passable(c, r)

    def astar(self, a: tuple, b: tuple, avoid_hazard: bool = False, use_cost: bool = True,
              blocked_cells: frozenset = frozenset()) -> list[tuple] | None:
        key = (a, b, avoid_hazard, use_cost)
        if not blocked_cells and key in self._cache:
            return self._cache[key]
        blocked = (lambda c, r: not self.passable(c, r) or (avoid_hazard and self.grid[r][c] == HAZARD)
                   or (c, r) in blocked_cells)
        if not self.passable(*b) or b in blocked_cells:
            return None

        def h(n):
            dx, dy = abs(n[0] - b[0]), abs(n[1] - b[1])
            return (dx + dy) + (_SQ2 - 2) * min(dx, dy)

        openq = [(h(a), 0.0, a)]
        g = {a: 0.0}
        parent = {a: None}
        while openq:
            _, gc, n = heapq.heappop(openq)
            if n == b:
                path = []
                while n is not None:
                    path.append(n)
                    n = parent[n]
                path.reverse()
                if not blocked_cells:
                    self._cache[key] = path
                return path
            if gc > g.get(n, math.inf):
                continue
            for dc, dr, step in _MOVES:
                m = (n[0] + dc, n[1] + dr)
                if not self.inside(*m) or (blocked(*m) and m != b):
                    continue
                if dc and dr and (blocked(n[0] + dc, n[1]) or blocked(n[0], n[1] + dr)):
                    continue
                cost = step
                if use_cost and self.grid[m[1]][m[0]] == HAZARD:
                    cost *= self.hazard_cost
                ng = gc + cost
                if ng < g.get(m, math.inf):
                    g[m], parent[m] = ng, n
                    heapq.heappush(openq, (ng + h(m), ng, m))
        if not blocked_cells:
            self._cache[key] = None
        return None

    def route(self, a: tuple, b: tuple, mode: str = "safe", blocked_cells: frozenset = frozenset(),
              strict: bool = False):
        if mode == "direct":
            return self.astar(a, b, use_cost=False, blocked_cells=blocked_cells)
        p = self.astar(a, b, avoid_hazard=True, blocked_cells=blocked_cells)
        if p is not None or strict:
            return p
        return self.astar(a, b, blocked_cells=blocked_cells)

    def plan(self, start_xy, goal_xy, **kw) -> list[tuple] | None:
        cells = self.astar(self.to_cell(*start_xy), self.to_cell(*goal_xy), **kw)
        if cells is None:
            return None
        pts = []
        for i in range(1, len(cells) - 1):
            d0 = (cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1])
            d1 = (cells[i + 1][0] - cells[i][0], cells[i + 1][1] - cells[i][1])
            if d0 != d1:
                pts.append(self.to_world(*cells[i]))
        pts.append(tuple(goal_xy))
        return pts

    def cell_path_length(self, cells: list[tuple]) -> float:
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])) * self.cell

    def hazard_cells_on(self, cells: list[tuple]) -> list[tuple]:
        return [c for c in cells if self.grid[c[1]][c[0]] == HAZARD]

    def ascii(self, marks: dict | None = None) -> str:
        marks = marks or {}
        return "\n".join("".join(marks.get((c, r), self.grid[r][c]) for c in range(self.w))
                         for r in reversed(range(self.h)))

    def to_dict(self) -> dict:
        return {"width": self.w, "height": self.h, "cell": self.cell, "origin": [self.ox, self.oy],
                "hazard_cost": self.hazard_cost,
                "rows": ["".join(row) for row in self.grid],
                "zones": {z: [list(c) for c in cells] for z, cells in self.zones.items()},
                "bridges": {b: [list(c) for c in cells] for b, cells in self.bridges.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "GridMap":
        m = cls(d["width"], d["height"], d["cell"], tuple(d.get("origin", (0.0, 0.0))),
                d.get("hazard_cost", HAZARD_COST))
        m.grid = [list(row) for row in d["rows"]]
        for z, cells in d.get("zones", {}).items():
            m.add_zone(z, cells)
        for b, cells in d.get("bridges", {}).items():
            m.add_bridge(b, cells)
        return m
