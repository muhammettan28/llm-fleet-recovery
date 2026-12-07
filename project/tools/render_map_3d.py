import json
import math
import random
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
from matplotlib.patches import Polygon

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "project"))
from brain.scenario_gen import TIERS

OUT = REPO / "maps" / "illustrations"

AZ, EL = math.radians(27), math.radians(36)
CA, SA, CE, SE = math.cos(AZ), math.sin(AZ), math.cos(EL), math.sin(EL)
SLAB, DEPTH, WL = 0.7, 0.5, 0.16
WALL_H, DECK_Z, RAIL_H = 1.25, 0.12, 0.42
SHADOW = (-0.42, -0.22)

C = {
    "floor": "#EFECE5", "grid": "#DCD7CC", "slab_s": "#CBC5B8", "slab_w": "#B2AB9C",
    "water": "#6DB3E6", "water_cut": "#3F86C0", "ripple": "#B5DBF5", "bank": "#B8B0A0",
    "wall": ("#AEB4BC", "#878F99", "#6C737D"),
    "deck": ("#C59661", "#94693A", "#7E5830"), "plank": "#A57A47", "rail": "#5B626C",
    "hazard": "#F7DDD5", "hazard_s": "#D9472F",
    "safe": "#E7DDF3", "safe_s": "#8E5BB5",
    "goal": "#D6EDD8", "goal_s": "#3F9B54",
    "fuel": "#FCEBC0", "fuel_s": "#D49A16", "pump": ("#C9473A", "#A3362B", "#8A2C23"),
    "start_s": "#6B7280", "passage": "#E2E6F2", "passage_s": "#4D5B85",
    "active": ("#4F86C6", "#3A6CA7", "#2F5A8D"), "spare": ("#F0A63A", "#C9852A", "#AA6F22"),
    "rescuer": ("#25A190", "#1C8173", "#176C60"),
    "wheel": "#2B2F36", "lidar": ("#3B4048", "#2B2F36"), "beacon": "#F4C430",
    "cone": "#F07A26", "cone_band": "#FFFFFF", "text": "#262A31",
}


LABEL_OFF = {
    "medium": {"Z1": (1.6, -2.4), "Z4": (0, -1.6), "Z5": (2.2, 1.2), "B1": (0, 1.3), "fuel": (-0.8, -2.6),
               "river": (4.6, -2.2)},
    "hard": {"Z1": (-1.6, 1.2), "Z3": (0, -1.6), "Z4": (-2.6, 1.4), "Z5": (1.6, 1.2), "B1": (1.5, -2.6),
             "B2": (-2.4, 1.4), "B3": (2.6, -1.9), "river": (4.6, -2.2), "fuel": (0.4, -1.6)},
}
PAPER_OFF = {
    "hard": {"Z1": (0, -1.9), "fuel": (1.0, 1.0), "river": (5.0, -1.5)},
}


def P(x, y, z=0.0):
    return (x * CA - y * SA, (x * SA + y * CA) * SE + z * CE)


def depth(x, y):
    return x * SA + y * CA


def shade(hex_color, f):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(max(0, min(255, int(v * f))) for v in (r, g, b))


class Canvas:
    def __init__(self, ax):
        self.ax = ax
        self.items = []

    def poly(self, pts3, fc, ec=None, lw=0.35, alpha=1.0, z=1, **kw):
        p = Polygon([P(*q) for q in pts3], closed=True, facecolor=fc, edgecolor=ec or fc, lw=lw, alpha=alpha,
                    joinstyle="round", zorder=z, **kw)
        self.ax.add_patch(p)
        return p

    def line(self, pts3, color, lw=0.6, z=1, **kw):
        xs, ys = zip(*(P(*q) for q in pts3))
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="round", **kw)

    def box(self, x0, y0, x1, y1, z0, z1, cols, ec=None, lw=0.35):
        top, south, west = cols
        self.poly([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], west, ec, lw)
        self.poly([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], south, ec, lw)
        self.poly([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], top, ec, lw)

    def cylinder(self, cx, cy, r, z0, z1, side, top, n=28):
        ring = lambda z: [(cx + r * math.cos(t), cy + r * math.sin(t), z) for t in
                          (2 * math.pi * i / n for i in range(n))]
        hull = _hull([P(*q) for q in ring(z0) + ring(z1)])
        self.ax.add_patch(Polygon(hull, closed=True, fc=side, ec=side, lw=0.3, zorder=1))
        self.poly(ring(z1), top, lw=0.3)

    def cone(self, cx, cy, r, h):
        self.poly([(cx - r * 1.25, cy - r * 1.25, 0), (cx + r * 1.25, cy - r * 1.25, 0),
                   (cx + r * 1.25, cy + r * 1.25, 0), (cx - r * 1.25, cy + r * 1.25, 0)], shade(C["cone"], 0.8))
        ring = lambda rr, z: [(cx + rr * math.cos(t), cy + rr * math.sin(t), z) for t in
                              (2 * math.pi * i / 24 for i in range(24))]
        body = _hull([P(*q) for q in ring(r, 0.02)] + [P(cx, cy, h)])
        self.ax.add_patch(Polygon(body, closed=True, fc=C["cone"], ec=shade(C["cone"], 0.85), lw=0.3, zorder=1))
        z1, z2 = h * 0.42, h * 0.62
        band = _hull([P(*q) for q in ring(r * (1 - z1 / h), z1) + ring(r * (1 - z2 / h), z2)])
        self.ax.add_patch(Polygon(band, closed=True, fc=C["cone_band"], ec=C["cone_band"], lw=0.2, zorder=1))

    def later(self, x, y, fn, sub=0):
        self.items.append((depth(x, y), sub, fn))

    def flush(self):
        for _d, _s, fn in sorted(self.items, key=lambda t: (-t[0], t[1])):
            fn()


def _hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def bbox(cells):
    xs, ys = [c for c, _ in cells], [r for _, r in cells]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def shadow(cv, x0, y0, x1, y1, h, alpha=0.16):
    dx, dy = SHADOW[0] * h, SHADOW[1] * h
    foot = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    hull = _hull([P(x, y) for x, y in foot] + [P(x + dx, y + dy) for x, y in foot])
    cv.ax.add_patch(Polygon(hull, closed=True, fc="#000000", ec="none", alpha=alpha, zorder=1))


def stripes(cv, x0, y0, x1, y1, color, step=0.55, width=0.2, alpha=0.55):
    clip = cv.poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], "none", ec="none")
    k = x0 - y1
    while k < x1 - y0:
        band = cv.poly([(k + y0, y0, 0), (k + width + y0, y0, 0), (k + width + y1, y1, 0), (k + y1, y1, 0)],
                       color, alpha=alpha, lw=0)
        band.set_clip_path(clip)
        k += step


def outline(cv, x0, y0, x1, y1, color, lw=1.0, dashed=False, inset=0.06):
    x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
    cv.line([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x0, y0, 0)], color, lw=lw,
            ls=(0, (3, 2)) if dashed else "-")


def robot(cv, c, r, role, name):
    cols = C[role]
    cx, cy, s = c + 0.5, r + 0.5, 0.36
    x0, y0, x1, y1 = cx - s, cy - s, cx + s, cy + s
    for wx, wy in ((x0 + 0.06, y0 - 0.04), (x1 - 0.22, y0 - 0.04), (x0 - 0.04, y0 + 0.08), (x0 - 0.04, y1 - 0.24)):
        cv.box(wx, wy, wx + 0.16, wy + 0.16, 0, 0.14, (C["wheel"],) * 3)
    cv.box(x0, y0, x1, y1, 0.07, 0.36, cols, ec=shade(cols[2], 0.8), lw=0.3)
    cv.box(x0 + 0.08, y0 + 0.08, x1 - 0.08, y1 - 0.08, 0.36, 0.39, (shade(cols[0], 1.12),) + cols[1:])
    cv.cylinder(x1 - 0.17, cy, 0.1, 0.39, 0.5, *C["lidar"])
    if role == "rescuer":
        cv.box(x0 - 0.34, cy - 0.05, x0, cy + 0.05, 0.16, 0.24, (C["rail"], shade(C["rail"], 0.85), C["wheel"]))
        cv.box(x0 - 0.42, cy - 0.11, x0 - 0.3, cy + 0.11, 0.08, 0.3, (C["wheel"],) * 3)
        cv.cylinder(x0 + 0.17, cy, 0.07, 0.39, 0.52, shade(C["beacon"], 0.85), C["beacon"])


def draw(tier, ax, fs=1.0, paper=False):
    data = json.loads((REPO / "maps" / f"proposal_{tier}.json").read_text())
    m = data["map"]
    W, H, rows = m["width"], m["height"], m["rows"]
    at = lambda c, r: rows[r][c] if 0 <= c < W and 0 <= r < H else None

    def over_water(c, r):
        for step in (1, -1):
            rr = r
            while at(c, rr) == "=":
                rr += step
            if at(c, rr) == "~":
                return True
        return False

    wet = {(c, r) for r in range(H) for c in range(W)
           if at(c, r) == "~" or (at(c, r) == "=" and over_water(c, r))}

    ax.set_aspect("equal")
    ax.axis("off")
    cv = Canvas(ax)

    for c in range(W):
        if (c, 0) in wet:
            cv.poly([(c, 0, -SLAB), (c + 1, 0, -SLAB), (c + 1, 0, -DEPTH), (c, 0, -DEPTH)], C["slab_s"])
            cv.poly([(c, 0, -DEPTH), (c + 1, 0, -DEPTH), (c + 1, 0, -WL), (c, 0, -WL)], C["water_cut"])
        else:
            cv.poly([(c, 0, -SLAB), (c + 1, 0, -SLAB), (c + 1, 0, 0), (c, 0, 0)], C["slab_s"])
    cv.poly([(0, 0, -SLAB), (0, H, -SLAB), (0, H, 0), (0, 0, 0)], C["slab_w"])

    for c, r in wet:
        cv.poly([(c, r, -WL), (c + 1, r, -WL), (c + 1, r + 1, -WL), (c, r + 1, -WL)], C["water"])
    rng = random.Random(7)
    for c, r in sorted(wet):
        if rng.random() < 0.55:
            x, y = c + rng.uniform(0.1, 0.5), r + rng.uniform(0.15, 0.85)
            cv.line([(x + 0.12 * i, y + 0.04 * math.sin(i * 1.6), -WL) for i in range(4)], C["ripple"], lw=0.7)
    for c, r in wet:
        if (c + 1, r) not in wet and c + 1 < W:
            cv.poly([(c + 1, r, -WL), (c + 1, r + 1, -WL), (c + 1, r + 1, 0), (c + 1, r, 0)], C["bank"])
        if (c, r + 1) not in wet and r + 1 < H:
            cv.poly([(c, r + 1, -WL), (c + 1, r + 1, -WL), (c + 1, r + 1, 0), (c, r + 1, 0)],
                    shade(C["bank"], 1.08))

    tint = {"H": C["hazard"], "G": C["goal"], "F": C["fuel"]}
    for r in range(H):
        for c in range(W):
            if (c, r) not in wet:
                cv.poly([(c, r, 0), (c + 1, r, 0), (c + 1, r + 1, 0), (c, r + 1, 0)],
                        tint.get(at(c, r), C["floor"]), ec=C["grid"], lw=0.3)
    safe = bbox(data["safe_cells"])
    cv.poly([(safe[0], safe[1], 0), (safe[2], safe[1], 0), (safe[2], safe[3], 0), (safe[0], safe[3], 0)],
            C["safe"], ec="none")
    stripes(cv, *safe, C["safe_s"], alpha=0.22)
    outline(cv, *safe, C["safe_s"], lw=1.1)
    zones = {name: bbox(cells) for name, cells in m.get("zones", {}).items()}
    for z in zones.values():
        stripes(cv, *z, C["hazard_s"], alpha=0.45)
        outline(cv, *z, C["hazard_s"], lw=1.1)
    goal = bbox(data["target_cells"])
    outline(cv, *goal, C["goal_s"], lw=1.1, dashed=True)
    fuel = bbox(data["fuel_cells"])
    outline(cv, *fuel, C["fuel_s"], lw=1.1)
    starts = {rid: tuple(v["start_cell"]) for rid, v in data["robots"].items()}
    sb = bbox(starts.values())
    sb = (sb[0] - 0.35, sb[1] - 0.6, sb[2] + 0.35, sb[3] + 0.6)
    outline(cv, *sb, C["start_s"], lw=0.9, dashed=True, inset=0)

    bridges, passages = {}, {}
    for name, cells in m.get("bridges", {}).items():
        (bridges if all(at(c, r) == "=" for c, r in cells) else passages)[name] = bbox(cells)
    for x0, y0, x1, y1 in passages.values():
        cv.poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], C["passage"], ec="none")
        outline(cv, x0, y0, x1, y1, C["passage_s"], lw=0.9, dashed=True)
        horiz = x1 - x0 >= y1 - y0
        n = max(x1 - x0, y1 - y0)
        for i in range(n):
            cx, cy = (x0 + i + 0.5, (y0 + y1) / 2) if horiz else ((x0 + x1) / 2, y0 + i + 0.5)
            d = (0.16, 0) if horiz else (0, 0.16)
            e = (0, 0.13) if horiz else (0.13, 0)
            cv.line([(cx - d[0] + e[0], cy - d[1] + e[1], 0), (cx + d[0], cy + d[1], 0),
                     (cx - d[0] - e[0], cy - d[1] - e[1], 0)], C["passage_s"], lw=0.6)

    walls = [(c, r) for r in range(H) for c in range(W) if at(c, r) == "#"]
    for c, r in walls:
        shadow(cv, c, r, c + 1, r + 1, WALL_H, alpha=0.11)
    for c, r in starts.values():
        shadow(cv, c + 0.14, r + 0.14, c + 0.86, r + 0.86, 0.45, alpha=0.13)

    for c, r in walls:
        cv.later(c + 0.5, r + 0.5, lambda c=c, r=r: cv.box(c, r, c + 1, r + 1, 0, WALL_H, C["wall"]))
    for bx0, by0, bx1, by1 in bridges.values():
        for r in range(by0, by1):
            for c in range(bx0, bx1):
                def deck(c=c, r=r, south=r == by0, north=r == by1 - 1, bx0=bx0, bx1=bx1):
                    z0 = -0.08 if (c, r) in wet else 0.0
                    if north:
                        rail(c, r + 1, bx0, bx1)
                    cv.box(c, r, c + 1, r + 1, z0, DECK_Z, C["deck"])
                    for i in range(1, 4):
                        x = c + i / 4
                        cv.line([(x, r, DECK_Z), (x, r + 1, DECK_Z)], C["plank"], lw=0.35)
                    if south:
                        rail(c, r, bx0, bx1)
                cv.later(c + 0.5, r + 0.5, deck)

    def rail(c, y, bx0, bx1):
        y = y - 0.06 if y > 0 else y
        for x in [c + 0.5] + ([c + 0.04] if c == bx0 else []) + ([c + 0.96] if c == bx1 - 1 else []):
            cv.box(x - 0.04, y, x + 0.04, y + 0.06, DECK_Z, DECK_Z + RAIL_H, (C["rail"],) * 3)
        cv.box(c, y, c + 1, y + 0.06, DECK_Z + RAIL_H - 0.07, DECK_Z + RAIL_H,
               (shade(C["rail"], 1.3), C["rail"], C["rail"]))

    fw = fuel[2] - fuel[0]
    for x in (fuel[0] + 0.3 * fw, fuel[2] - 0.3 * fw):
        y = (fuel[1] + fuel[3]) / 2
        shadow(cv, x - 0.18, y - 0.14, x + 0.18, y + 0.14, 0.6, alpha=0.13)
        cv.later(x, y, lambda x=x, y=y: (cv.box(x - 0.18, y - 0.14, x + 0.18, y + 0.14, 0, 0.62, C["pump"]),
                                         cv.box(x - 0.12, y - 0.15, x + 0.12, y - 0.14, 0.38, 0.54,
                                                ("#DDE3EA", "#DDE3EA", "#DDE3EA"))))
    for x0, y0, x1, y1 in zones.values():
        for x, y in ((x0 + 0.3, y0 + 0.3), (x1 - 0.3, y0 + 0.3), (x0 + 0.3, y1 - 0.3), (x1 - 0.3, y1 - 0.3)):
            cv.later(x, y, lambda x=x, y=y: cv.cone(x, y, 0.13, 0.42))

    for rid, (c, r) in starts.items():
        role = data["robots"][rid].get("role", "active")
        cv.later(c + 0.5, r + 0.5, lambda c=c, r=r, role=role, rid=rid: robot(cv, c, r, role, rid))
    cv.flush()

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    offs = {**LABEL_OFF.get(tier, {}), **(PAPER_OFF.get(tier, {}) if paper else {})}

    def label(text, at3, off=(0, 0), size=7, weight="semibold", color=C["text"], ha="center", key=None):
        off = offs.get(key, off)
        if off[0] > 0.5 and key:
            ha = "left"
        elif off[0] < -0.5 and key:
            ha = "right"
        size *= fs
        ax_, ay_ = P(*at3)
        tx, ty = ax_ + off[0], ay_ + off[1]
        below = off[1] < 0
        if off != (0, 0):
            ax.plot([ax_, tx], [ay_, ty + (0.15 if below else -0.15)], color="#7A808A", lw=0.5, zorder=3)
            ax.plot([ax_], [ay_], "o", ms=1.6, color="#7A808A", zorder=3)
        ax.text(tx, ty, text, ha=ha, va="top" if below else "bottom", fontsize=size, fontweight=weight, color=color, zorder=4,
                family="Inter", path_effects=halo)

    role_name = {"active": "active", "spare": "spare", "rescuer": "rescuer"}
    for rid, (c, r) in starts.items():
        role = data["robots"][rid].get("role", "active")
        shown = "RS" if role == "rescuer" else rid
        txt = shown if role == "active" else f"{shown} · {role_name[role]}"
        label(txt, (c + 0.1, r + 0.5, 0.45), off=(-2.6, 0.3), size=6.5, ha="right",
              color=shade(C[role][1], 0.8))
    label("Start bay", (sb[0], sb[1], 0), off=(-1.6, -1.6), size=6.5, weight="medium", ha="right")
    label("Safe zone", ((safe[0] + safe[2]) / 2, (safe[1] + safe[3]) / 2, 0), off=(-1.2, -1.7), size=6.5,
          weight="medium", ha="right", color=shade(C["safe_s"], 0.8))
    for name, (x0, y0, x1, y1) in zones.items():
        label(f"Hazard zone {name}", ((x0 + x1) / 2, (y0 + y1) / 2, 0.45), off=(0, 1.0), size=6.5,
              color=shade(C["hazard_s"], 0.8), key=name)
    for name, (x0, y0, x1, y1) in bridges.items():
        label(f"Bridge {name}", ((x0 + x1) / 2, y1, DECK_Z + RAIL_H), off=(0, 0.9), size=6.5, key=name)
    for name, (x0, y0, x1, y1) in passages.items():
        label(f"Narrow passage {name}", ((x0 + x1) / 2, y0 + 0.5, 0), off=(0, 1.0), size=6.5,
              color=shade(C["passage_s"], 0.9), key=name)
    wx = sum(c for c, _ in wet) / len(wet)
    label("River (impassable)", (wx + 0.5, 0.6, -WL), off=(3.2, -2.2), size=6.5, weight="medium", ha="left",
          color=shade(C["water_cut"], 0.8), key="river")
    label("Resupply stop" if paper else "Resupply stop (pickup)", ((fuel[0] + fuel[2]) / 2, fuel[3], 0.62),
          off=(0, 0.6), size=6.5,
          color=shade(C["fuel_s"], 0.75), key="fuel")
    label("Delivery area", ((goal[0] + goal[2]) / 2, goal[3], 0), off=(0, 0.9), size=6.5,
          color=shade(C["goal_s"], 0.8))
    wc = max(walls, key=lambda q: q[1]) if walls else None
    if wc:
        label("Barrier", (wc[0] + 0.5, wc[1] + 1, WALL_H), off=(0, 0.7), size=6.5, weight="medium")
    ax.text(P(W, 0)[0], -0.5, "1 cell = 0.5 m", ha="right", va="top", fontsize=5.5 * fs, color="#7A808A",
            family="Inter")


def render(tier, fs: float = 1.0, suffix: str = "", exts=("png", "pdf", "svg")):
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    draw(tier, ax, fs=fs, paper=bool(suffix))
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y0 - 0.8, y1 + 0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        fig.savefig(OUT / f"{tier}_3d{suffix}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return OUT / f"{tier}_3d{suffix}.png"


CAPTION = (
    "Fixed evaluation maps (32 × 19 cells, 0.5 m per cell). Five robots start in the start bay: three active "
    "AGVs (R1–R3), a spare (R4) that can take over the tasks of a failed robot, and a rescuer (RS) that tows a "
    "failed robot to the safe zone. Each task picks up at the resupply stop and delivers to a cell in the delivery "
    "area. The river is impassable; bridges and narrow passages admit one robot at a time. Hazard zones are "
    "passable at five times the step cost; in (b) and (c) a hazard zone replaces part of the right-hand barrier "
    "as a risky shortcut. Failures stop a robot permanently at a random time. The main experiments use "
    "procedurally generated 20 × 20 maps of the same three tiers; these hand-designed maps are used in the "
    "fixed-map runs."
)


def combined(caption: bool = True):
    fig = plt.figure(figsize=(8.27, 11.69))
    names = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}
    h, top = 0.272, 0.955
    for i, tier in enumerate(("easy", "medium", "hard")):
        ax = fig.add_axes([0.05, top - (i + 1) * h - i * 0.012, 0.9, h])
        draw(tier, ax, fs=0.95)
        ax.set_xlim(-10.6, 32.4)
        ax.set_ylim(-3.4, 19.4)
        p = TIERS[tier]
        fail = "1 robot failure" if p["failures"] == 1 else f"{p['failures']} robot failures"
        ax.set_title(f"({'abc'[i]}) {names[tier]}", loc="left", fontsize=9.5, fontweight="bold", family="Inter",
                     color=C["text"], pad=2)
        ax.text(1.0, 1.0, f"{p['n_tasks']} tasks · {fail} · deadline slack {p['slack']}× nominal ETA",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, family="Inter", color="#5B626C")
    OUT.mkdir(parents=True, exist_ok=True)
    if not caption:
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"maps_3d_panels.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        return OUT / "maps_3d_panels.pdf"
    fig.text(0.1, 0.035, textwrap.fill(CAPTION, 128), ha="left", va="bottom", fontsize=7.2, family="Inter",
             color=C["text"], linespacing=1.45)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"maps_3d_combined.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    return OUT / "maps_3d_combined.pdf"


if __name__ == "__main__":
    args = sys.argv[1:] or ["easy"]
    if "--combined" in args:
        print(combined())
    if "--panels" in args:
        print(combined(caption=False))
    paper = "--paper" in args
    for t in (a for a in args if a not in ("--combined", "--panels", "--paper")):
        print(render(t, fs=1.15, suffix="_paper", exts=("png", "pdf")) if paper else render(t))
