#
# Object-collision analysis (Step 4): the collision inventory Recast navigates against —
# walkable floor slabs (green), furniture convex-hull obstacles (red), wall separators (black) —
# plus a furniture-clipping/out-of-room check and nav-spill stats.
#
# usage: python collision_analysis.py <tag> "<title>"
#
import sys, os, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TAG = sys.argv[1]
TITLE = sys.argv[2] if len(sys.argv) > 2 else TAG
O = os.environ.get("NAVFORGE_OUT", "out")

rows = []
with open(f"{O}/geom_{TAG}.csv") as f:
    next(f)
    for l in f:
        p = l.strip().split(",")
        if len(p) < 8:
            continue
        rows.append((p[0], float(p[1]), -float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])))  # Y-flip
floors = [(r[1], r[2], r[4], r[5]) for r in rows if r[0] == "floor"]
furns = [(r[1], r[2], r[4], r[5]) for r in rows if r[0] == "furniture"]
walls = []
if os.path.exists(f"{O}/wall_boxes_{TAG}.csv"):
    with open(f"{O}/wall_boxes_{TAG}.csv") as f:
        next(f)
        for l in f:
            q = l.strip().split(",")
            if len(q) >= 4:
                walls.append(tuple(map(float, q[:4])))
nav = np.loadtxt(f"{O}/nav_points_{TAG}_walls.csv", delimiter=",", skiprows=1)
zf = np.median(nav[:, 2]); nav = nav[np.abs(nav[:, 2] - zf) < 80]

# furniture-clipping check: fraction of each furniture footprint inside a room floor
frects = [(cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2) for cx, cy, dx, dy in floors]
def frac_in(cx, cy, dx, dy):
    xs = np.linspace(cx - dx / 2, cx + dx / 2, 9); ys = np.linspace(cy - dy / 2, cy + dy / 2, 9)
    inside = tot = 0
    for x in xs:
        for y in ys:
            tot += 1
            if any(a <= x <= c and b <= y <= d for a, b, c, d in frects):
                inside += 1
    return inside / tot
clips = [(cx, cy, dx, dy, frac_in(cx, cy, dx, dy)) for cx, cy, dx, dy in furns]
out_of_room = [c for c in clips if c[4] < 0.5]

fig, ax = plt.subplots(figsize=(11, 11))
for cx, cy, dx, dy in floors:
    ax.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#d7ecd0", edgecolor="#4a7a3a",
                           lw=1, alpha=0.9, zorder=1, label=None))
for i, (cx, cy, dx, dy, fr) in enumerate(clips):
    col = "#d62728" if fr >= 0.5 else "#ff9800"  # orange = flagged out-of-room
    ax.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor=col, edgecolor="#7a0000",
                           lw=0.5, alpha=0.6, zorder=3,
                           label=("furniture obstacle (convex)" if i == 0 else None)))
for i, (cx, cy, dx, dy) in enumerate(walls):
    ax.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#111111", edgecolor="none",
                           zorder=4, label=("wall separator (box)" if i == 0 else None)))
ax.scatter(nav[:, 0], nav[:, 1], s=2, c="#1f6fe0", alpha=0.4, zorder=5, label=f"{len(nav)} navmesh pts")
# floor slab count = number of floor meshes
ax.plot([], [], "s", color="#d7ecd0", label=f"{len(floors)} floor slab(s) (walkable)")
ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)")
inv = (f"COLLISION INVENTORY\n"
       f"  floor slabs (walkable): {len(floors)}\n"
       f"  furniture convex obstacles: {len(furns)}\n"
       f"  wall separator boxes: {len(walls)}\n"
       f"  total blocking prims: {len(furns) + len(walls)}\n"
       f"QUALITY CHECK\n"
       f"  furniture out-of-room (<50% in floor): {len(out_of_room)}/{len(furns)}\n"
       f"  navmesh pts (floor level): {len(nav)}")
ax.text(0.01, 0.99, inv, transform=ax.transAxes, va="top", ha="left", fontsize=9,
        family="monospace", bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9), zorder=6)
ax.set_title(f"Object-collision analysis — {TITLE}")
ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
out = f"{O}/collision_{TAG}.png"
fig.savefig(out, dpi=115, bbox_inches="tight")
print(f"[COLLISION {TAG}] floors={len(floors)} furniture={len(furns)} walls={len(walls)} "
      f"out_of_room={len(out_of_room)} -> {out}")
