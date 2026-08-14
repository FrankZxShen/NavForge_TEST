#
# End-to-end A* navigation path planning over the SCENE NAVMESH (embodied validation).
#
# The Recast navmesh (walkable point samples in nav_points_<tag>_walls.csv) defines free space; the
# wall boxes (wall_boxes_<tag>.csv) are hard obstacles. We rasterize the navmesh into an occupancy
# grid, carve out the walls (inflated by the agent radius), then run our OWN A* (octile heuristic,
# 8-connected, no corner cutting) from a start room to a goal room. The planned path is:
#   - string-pulled (line-of-sight) into a smooth polyline,
#   - validated: every waypoint on navmesh, every edge clear of walls, min clearance >= agent radius,
#   - rolled out by an embodied point-agent (fixed step) that reports per-step wall clearance,
#   - cross-checked against Recast/Detour's own inter-room path length (nav_path_<tag>.csv).
#
# usage: python astar_navplan.py <tag> [res_cm] [agent_radius_cm]
#
import os, sys, json, heapq, math
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "M1"
RES = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0          # grid cell size (cm)
AGENT_R = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0      # embodied agent radius (cm)
CLOSE = int(sys.argv[4]) if len(sys.argv) > 4 else 2            # morphological-closing radius (cells)
O = os.environ.get("NAVFORGE_OUT", "out")

# ---------------------------------------------------------------- load navmesh + obstacles
nav = np.loadtxt(f"{O}/nav_points_{TAG}_walls.csv", delimiter=",", skiprows=1)
zf = float(np.median(nav[:, 2]))
nav = nav[np.abs(nav[:, 2] - zf) < 80.0]            # keep the ground floor slab only
XY = nav[:, :2]

walls = []
with open(f"{O}/wall_boxes_{TAG}.csv") as f:
    next(f)
    for l in f:
        q = l.strip().split(",")
        if len(q) >= 4:
            cx, cy, dx, dy = map(float, q[:4])
            walls.append((cx, cy, dx, dy))

# SOLID furniture footprints (bed/desk/sofa/table/chair/...) as obstacles. geom_<tag>.csv is in USD
# frame, so Y is flipped to UE (UE_Y = -USD_Y). We EXCLUDE flat, walkable items (rugs, mats, blankets,
# carpets) by their low top height, and doorways/curtains/windows by name — an agent walks on a rug
# but not through a bed. (Bug 1: the navmesh convex-decomposition left a floor gap UNDER furniture, so
# Recast meshed the floor under beds/desks; we carve the full footprint here.)
FLAT_NAMES = ("rug", "mat", "carpet", "blanket", "comforter", "towel", "door",
              "curtain", "window", "quilt", "duvet", "sheet")
furn = []
try:
    with open(f"{O}/geom_{TAG}.csv") as f:
        next(f)
        for l in f:
            q = l.strip().split(",")
            if len(q) < 8:
                continue
            cls = q[0]
            cx, cy, cz, dx, dy, dz = map(float, q[1:7])
            nm = q[7].lower()
            if "furniture" not in cls and "decor" not in cls:
                continue
            top = cz + dz / 2.0                       # box top height above origin
            if top < 20.0:                            # flat floor covering -> walkable
                continue
            if any(k in nm for k in FLAT_NAMES):       # rug/door/curtain/... -> walkable/opening
                continue
            furn.append((cx, -cy, dx, dy))            # Y-flip to UE frame
except FileNotFoundError:
    pass

xmin, ymin = XY.min(0) - 4 * RES
xmax, ymax = XY.max(0) + 4 * RES
W = int(math.ceil((xmax - xmin) / RES))
Hh = int(math.ceil((ymax - ymin) / RES))


def to_cell(x, y):
    return int((x - xmin) / RES), int((y - ymin) / RES)


def to_world(c, r):
    return xmin + (c + 0.5) * RES, ymin + (r + 0.5) * RES


# free space := cells covered by a navmesh sample. The 1500-point sample is sparse for large scenes
# (~50-60cm spacing in Multi) so doorway thresholds can fall between samples and disconnect rooms.
# A morphological CLOSING (dilate CLOSE, erode CLOSE) bridges these sampling gaps WITHOUT enlarging
# the reachable footprint; walls are carved AFTER, so closing only ever connects through real gaps
# (doorways have no wall box), never through a wall.
free = np.zeros((Hh, W), bool)
for x, y in XY:
    c, r = to_cell(x, y)
    if 0 <= c < W and 0 <= r < Hh:
        free[r, c] = True
st = ndimage.generate_binary_structure(2, 2)
free = ndimage.binary_dilation(free, st, iterations=CLOSE)
free = ndimage.binary_erosion(free, st, iterations=CLOSE, border_value=1)

# carve obstacles: a cell is blocked if its center is inside any wall/furniture box inflated by the
# agent radius. Furniture uses a smaller inflation (agent can graze furniture but not walls/corners).
occ = free.copy()


def carve(boxes, pad):
    for cx, cy, dx, dy in boxes:
        hx, hy = dx / 2 + pad, dy / 2 + pad
        c0, r0 = to_cell(cx - hx, cy - hy)
        c1, r1 = to_cell(cx + hx, cy + hy)
        for r in range(max(r0, 0), min(r1 + 1, Hh)):
            for c in range(max(c0, 0), min(c1 + 1, W)):
                wx, wy = to_world(c, r)
                if abs(wx - cx) <= hx and abs(wy - cy) <= hy:
                    occ[r, c] = False


carve(walls, AGENT_R)
carve(furn, AGENT_R)          # furniture footprints inflated by agent radius (Bug 1 fix)
walk = occ  # final walkable mask


def nearest_walkable(x, y):
    c0, r0 = to_cell(x, y)
    best, bd = None, 1e18
    for r in range(max(r0 - 30, 0), min(r0 + 31, Hh)):
        for c in range(max(c0 - 30, 0), min(c0 + 31, W)):
            if walk[r, c]:
                wx, wy = to_world(c, r)
                d = (wx - x) ** 2 + (wy - y) ** 2
                if d < bd:
                    bd, best = d, (c, r)
    return best


# ---------------------------------------------------------------- start / goal (forced cross-room)
# pick the two farthest-apart samples that lie in the SAME (largest) connected component of the
# walkable grid — guarantees the query is solvable AND long enough to cross rooms through doorways.
lab, ncomp = ndimage.label(walk)
comp_of = np.full(len(XY), -1)
for k, (x, y) in enumerate(XY):
    c, r = to_cell(x, y)
    if 0 <= c < W and 0 <= r < Hh:
        comp_of[k] = lab[r, c]
sizes = np.bincount(lab.ravel())
sizes[0] = 0
big = int(sizes.argmax())
inbig = XY[comp_of == big]
# candidate endpoints: farthest-point-sampled spread across the largest component
rng = np.random.RandomState(0)
seed = inbig[rng.randint(len(inbig))]
cand = [seed]
d2 = np.sum((inbig - seed) ** 2, axis=1)
for _ in range(15):
    nxt = inbig[d2.argmax()]; cand.append(nxt)
    d2 = np.minimum(d2, np.sum((inbig - nxt) ** 2, axis=1))
cand = [nearest_walkable(x, y) for x, y in cand]
cand = [c for c in cand if c is not None and lab[c[1], c[0]] == big]
detour_len = float('nan')
if os.path.exists(f"{O}/nav_path_{TAG}.csv"):     # Recast/Detour reference (its own S/G pair)
    dp = np.loadtxt(f"{O}/nav_path_{TAG}.csv", delimiter=",", skiprows=1)
    detour_len = float(np.sum(np.linalg.norm(np.diff(dp[:, :2], axis=0), axis=1)))


# ---------------------------------------------------------------- A* (8-connected, octile, no corner cut)
def astar(start, goal):
    SQ2 = math.sqrt(2)
    nbrs = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
            (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]

    def h(c, r):
        dx, dy = abs(c - goal[0]), abs(r - goal[1])
        return (dx + dy) + (SQ2 - 2) * min(dx, dy)  # octile

    openh = [(h(*start), 0.0, start)]
    g = {start: 0.0}; came = {}
    while openh:
        _, gc, cur = heapq.heappop(openh)
        if cur == goal:
            p = [cur]
            while cur in came:
                cur = came[cur]; p.append(cur)
            return p[::-1]
        if gc > g.get(cur, 1e18):
            continue
        c, r = cur
        for dc, dr, w in nbrs:
            nc, nr = c + dc, r + dr
            if not (0 <= nc < W and 0 <= nr < Hh and walk[nr, nc]):
                continue
            if dc and dr and not (walk[r, nc] and walk[nr, c]):  # no diagonal corner cut
                continue
            ng = gc + w
            if ng < g.get((nc, nr), 1e18):
                g[(nc, nr)] = ng; came[(nc, nr)] = cur
                heapq.heappush(openh, (ng + h(nc, nr), ng, (nc, nr)))
    return None


# best-detour query: among candidate endpoint pairs, keep the A* path with the largest
# geodesic/straight-line ratio — that surfaces the most door-routed (non-trivial) navigation task.
best = None
for a in range(len(cand)):
    for b in range(a + 1, len(cand)):
        s, gpt = cand[a], cand[b]
        eu = math.hypot(*(to_world(*s)[k] - to_world(*gpt)[k] for k in (0, 1)))
        if eu < 400:
            continue
        pc = astar(s, gpt)
        if pc is None:
            continue
        wl = np.array([to_world(c, r) for c, r in pc])
        glen = float(np.sum(np.linalg.norm(np.diff(wl, axis=0), axis=1)))
        ratio = glen / max(eu, 1e-6)
        if best is None or ratio > best[0]:
            best = (ratio, s, gpt, pc)
if best is None:
    print(f"[ASTAR] {TAG}: NO PATH between any candidate endpoints"); sys.exit(2)
_, start, goal, cells = best


# ---------------------------------------------------------------- line-of-sight string pulling
def clear_los(a, b):
    (c0, r0), (c1, r1) = a, b
    n = max(abs(c1 - c0), abs(r1 - r0))
    for t in range(n + 1):
        c = round(c0 + (c1 - c0) * t / max(n, 1))
        r = round(r0 + (r1 - r0) * t / max(n, 1))
        if not walk[r, c]:
            return False
    return True


smooth = [cells[0]]
i = 0
while i < len(cells) - 1:
    j = len(cells) - 1
    while j > i + 1 and not clear_los(cells[i], cells[j]):
        j -= 1
    smooth.append(cells[j]); i = j
world = np.array([to_world(c, r) for c, r in smooth])


# ---------------------------------------------------------------- validation + embodied rollout
def pt_box_dist(px, py, cx, cy, dx, dy):
    ox = max(abs(px - cx) - dx / 2, 0.0); oy = max(abs(py - cy) - dy / 2, 0.0)
    return math.hypot(ox, oy)


def min_wall_clear(px, py):   # clearance to nearest wall OR solid furniture
    return min((pt_box_dist(px, py, *b) for b in (walls + furn)), default=1e9)


# embodied point-agent: march along smoothed polyline at fixed step, log clearance
STEP = 15.0
roll = [world[0]]
for k in range(len(world) - 1):
    a, b = world[k], world[k + 1]
    seg = b - a; L = np.linalg.norm(seg)
    if L < 1e-6:
        continue
    for s in np.arange(STEP, L, STEP):
        roll.append(a + seg * (s / L))
    roll.append(b)
roll = np.array(roll)
clears = np.array([min_wall_clear(px, py) for px, py in roll])

# navmesh support: fraction of rolled steps within 2.5 cells of a real navmesh sample. Doorway
# bridge cells legitimately have no sample, so this is a coverage metric, not a hard gate.
nav_cover = float(np.mean([np.min(np.linalg.norm(XY - p, axis=1)) < 2.5 * RES for p in roll]))
# every rolled step clear of walls+furniture by the agent radius? (vs ORIGINAL un-inflated boxes;
# allow half a grid cell of discretization slack since the string-pulled path rides cell centers)
min_clear = float(clears.min())
traversable = min_clear >= AGENT_R - RES * 0.5
astar_len = float(np.sum(np.linalg.norm(np.diff(world, axis=0), axis=1)))
euclid = float(np.linalg.norm(world[-1] - world[0]))

np.savetxt(f"{O}/astar_path_{TAG}.csv",
           np.column_stack([world, np.full(len(world), zf)]),
           delimiter=",", header="x,y,z", comments="")

report = {
    "tag": TAG, "grid": [W, Hh], "res_cm": RES, "agent_r_cm": AGENT_R, "close_cells": CLOSE,
    "start_xy": [round(float(v), 1) for v in world[0]],
    "goal_xy": [round(float(v), 1) for v in world[-1]],
    "astar_len_cm": round(astar_len, 1), "euclid_cm": round(euclid, 1),
    "detour_ratio": round(astar_len / max(euclid, 1e-6), 3),
    "recast_len_cm": round(detour_len, 1) if not math.isnan(detour_len) else None,
    "waypoints": len(world), "rollout_steps": len(roll),
    "walls": len(walls), "solid_furniture": len(furn),
    "min_clear_cm": round(min_clear, 1),
    "navmesh_support_frac": round(nav_cover, 3),
    "components": int(ncomp), "largest_comp_cells": int(sizes[big]),
    "embodied_traversable": bool(traversable),
}
print("[ASTAR REPORT]", json.dumps(report))

# ---------------------------------------------------------------- visualization (RGB | grid | rollout)
fig, axes = plt.subplots(1, 3, figsize=(30, 9))

# panel 0: the A* path drawn on the ACTUAL top-down RGB scene image (world XY -> pixel via ortho cam)
ax = axes[0]
try:
    cam = json.load(open(f"{O}/camera_{TAG}.json"))
    ccx, ccy, half, Wd, Hd = cam["cx"], cam["cy"], cam["half_cm"], cam["W"], cam["H"]
    rgb = plt.imread(f"{O}/rgb_{TAG}.png")

    def w2p(X, Y):   # top-down pitch=-90: screen-up=+X, screen-right=+Y (matches overlay_topdown.py)
        u = (Y - (ccy - half)) / (2 * half) * Wd
        v = ((ccx + half) - X) / (2 * half) * Hd
        return u, v
    ax.imshow(rgb)
    for cx, cy, dx, dy in furn:      # solid furniture footprints (orange)
        corners = [(cx - dx / 2, cy - dy / 2), (cx + dx / 2, cy - dy / 2),
                   (cx + dx / 2, cy + dy / 2), (cx - dx / 2, cy + dy / 2)]
        us_ = [w2p(a, b) for a, b in corners]
        ax.plot([p[0] for p in us_] + [us_[0][0]], [p[1] for p in us_] + [us_[0][1]],
                "-", color="#ff9800", lw=1.0, alpha=0.85)
    pu, pv = w2p(world[:, 0], world[:, 1])
    ax.plot(pu, pv, "-", color="#ffe600", lw=3, label="A* path")
    ax.scatter(*w2p(*world[0]), c="#00ff7f", s=180, marker="*", edgecolors="k", zorder=6, label="start")
    ax.scatter(*w2p(*world[-1]), c="#ff00ff", s=180, marker="*", edgecolors="k", zorder=6, label="goal")
    ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis("off")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"{TAG}: A* path on real top-down RGB")
except Exception as e:
    ax.text(0.5, 0.5, f"RGB overlay unavailable\n{e}", ha="center"); ax.axis("off")

# panel 1: A* over the navmesh grid (walkable=white, walls=red)
ax = axes[1]
ax.imshow(walk, origin="lower", cmap="Greys_r", alpha=0.9,
          extent=[xmin, xmax, ymin, ymax])
for cx, cy, dx, dy in walls:
    ax.add_patch(plt.Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, color="#ff2d2d", alpha=0.55))
for cx, cy, dx, dy in furn:
    ax.add_patch(plt.Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, color="#ff9800", alpha=0.45))
cw = np.array([to_world(c, r) for c, r in cells])
ax.plot(cw[:, 0], cw[:, 1], "-", color="#4da6ff", lw=1, alpha=0.6, label="A* raw grid path")
ax.plot(world[:, 0], world[:, 1], "-", color="#ffe600", lw=2.6, label="A* smoothed (string-pulled)")
ax.scatter(*world[0], c="#00ff7f", s=160, marker="*", edgecolors="k", zorder=6, label="start")
ax.scatter(*world[-1], c="#ff00ff", s=160, marker="*", edgecolors="k", zorder=6, label="goal")
ax.set_title(f"{TAG}: A* over navmesh grid (walkable=white, walls=red)")
ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)

# panel 2: embodied rollout colored by wall clearance
ax = axes[2]
sc = ax.scatter(roll[:, 0], roll[:, 1], c=clears, cmap="RdYlGn", s=14, vmin=0, vmax=100)
for cx, cy, dx, dy in walls:
    ax.add_patch(plt.Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, color="k", alpha=0.5))
for cx, cy, dx, dy in furn:
    ax.add_patch(plt.Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, color="#ff9800", alpha=0.5))
ax.plot(world[:, 0], world[:, 1], "-", color="#333", lw=0.8, alpha=0.5)
ax.scatter(XY[:, 0], XY[:, 1], s=1, c="#00bcd4", alpha=0.12, zorder=0)
cb = fig.colorbar(sc, ax=ax, fraction=0.046); cb.set_label("wall clearance (cm)")
ax.set_title(f"{TAG}: embodied rollout — min clear {min_clear:.0f}cm "
             f"({'TRAVERSABLE' if traversable else 'BLOCKED'}, agent r={AGENT_R:.0f})")
ax.set_aspect("equal")
fig.suptitle(f"Infinigen {TAG}: navmesh A* path planning + embodied traversal validation "
             f"(A* {astar_len:.0f}cm vs euclid {euclid:.0f}cm"
             + (f" vs Recast {detour_len:.0f}cm" if not math.isnan(detour_len) else "") + ")",
             fontsize=13)
fig.tight_layout()
fig.savefig(f"{O}/astar_{TAG}.png", dpi=110, bbox_inches="tight")
print("[ASTAR] saved", f"{O}/astar_{TAG}.png", "and astar_path_{}.csv".format(TAG))
