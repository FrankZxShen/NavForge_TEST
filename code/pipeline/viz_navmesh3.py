#
# Comprehensive navmesh visualization with WALL SEPARATORS + inter-room PATH (rooms-by-doors).
#   left : top-down floorplan (floor + furniture + real wall separators) with navmesh walkable region,
#          coverage %, and a sampled path that must route through doorways
#   right: side X-Z section
# Frames: geom CSV is raw-USD*100 (flip Y). nav points / wall boxes / path are already UE cm.
#
# usage: python viz_navmesh3.py <nav_csv> <geom_csv> <wall_csv> <path_csv> <out_dir> <prefix> "<title>" [cell]
#
import os, sys
import numpy as np

NAV, GEOM, WALLCSV, PATHCSV, OUT, PFX = sys.argv[1:7]
TITLE = sys.argv[7] if len(sys.argv) > 7 else PFX
CELL = float(sys.argv[8]) if len(sys.argv) > 8 else 50.0
os.makedirs(OUT, exist_ok=True)

pts = np.loadtxt(NAV, delimiter=",", skiprows=1)
if pts.ndim == 1:
    pts = pts.reshape(1, -1)

rows = []
with open(GEOM) as f:
    next(f)
    for line in f:
        p = line.rstrip("\n").split(",")
        if len(p) < 7:
            continue
        cls = p[0]; cx, cy, cz, dx, dy, dz = map(float, p[1:7])
        rows.append((cls, cx, -cy, cz, dx, dy, dz))  # USD->UE Y flip


def rects(cls):
    return [(cx, cy, dx, dy, cz, dz) for c, cx, cy, cz, dx, dy, dz in rows if c == cls]


floors = rects("floor"); furns = rects("furniture")

walls = []
if WALLCSV and os.path.exists(WALLCSV):
    with open(WALLCSV) as f:
        next(f)
        for line in f:
            p = line.strip().split(",")
            if len(p) < 4:
                continue
            wcx, wcy, wdx, wdy = map(float, p[:4])
            walls.append((wcx, wcy, wdx, wdy))

path = None
if PATHCSV and os.path.exists(PATHCSV):
    try:
        path = np.loadtxt(PATHCSV, delimiter=",", skiprows=1)
        if path.ndim == 1:
            path = path.reshape(1, -1)
    except Exception:
        path = None

# floor-level nav points (exclude any residual box-top islands) for the coverage metric + region
zf = np.median([cz - dz / 2 for cx, cy, dx, dy, cz, dz in floors]) if floors else pts[:, 2].min()
floor_pts = pts[np.abs(pts[:, 2] - zf) < 80.0]
n_top = len(pts) - len(floor_pts)

# ---- coverage over floor footprint (floor & !furniture), reached by floor-level nav points ----
if floors:
    fx0 = min(cx - dx / 2 for cx, cy, dx, dy, cz, dz in floors); fx1 = max(cx + dx / 2 for cx, cy, dx, dy, cz, dz in floors)
    fy0 = min(cy - dy / 2 for cx, cy, dx, dy, cz, dz in floors); fy1 = max(cy + dy / 2 for cx, cy, dx, dy, cz, dz in floors)
else:
    fx0, fx1, fy0, fy1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
nx = max(1, int((fx1 - fx0) / CELL)); ny = max(1, int((fy1 - fy0) / CELL))
gx = np.linspace(fx0, fx1, nx); gy = np.linspace(fy0, fy1, ny)


def cells_in(rlist):
    m = np.zeros((ny, nx), bool)
    for cx, cy, dx, dy, cz, dz in rlist:
        xi = (gx >= cx - dx / 2) & (gx <= cx + dx / 2); yj = (gy >= cy - dy / 2) & (gy <= cy + dy / 2)
        if xi.any() and yj.any():
            m[np.ix_(yj, xi)] = True
    return m


floor_mask = cells_in(floors) if floors else np.ones((ny, nx), bool)
free_mask = floor_mask & (~cells_in(furns))
occ = np.zeros((ny, nx), bool)
if len(floor_pts):
    ix = np.clip(((floor_pts[:, 0] - fx0) / (fx1 - fx0 + 1e-9) * (nx - 1)).astype(int), 0, nx - 1)
    iy = np.clip(((floor_pts[:, 1] - fy0) / (fy1 - fy0 + 1e-9) * (ny - 1)).astype(int), 0, ny - 1)
    occ[iy, ix] = True
occ_d = occ.copy()
occ_d[:-1, :] |= occ[1:, :]; occ_d[1:, :] |= occ[:-1, :]; occ_d[:, :-1] |= occ[:, 1:]; occ_d[:, 1:] |= occ[:, :-1]
free_n = int(free_mask.sum()); cov_n = int((free_mask & occ_d).sum())
coverage = 100.0 * cov_n / max(free_n, 1); cell_area = (CELL / 100.0) ** 2
detour = None
if path is not None and len(path) >= 2:
    g = float(np.sum(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)))
    e = float(np.linalg.norm(path[-1, :3] - path[0, :3]))
    detour = g / e if e > 1 else 1.0
print(f"[VIZ3 {PFX}] floor-level pts={len(floor_pts)}/{len(pts)} (box-top islands={n_top}); "
      f"coverage={coverage:.1f}% of {free_n*cell_area:.0f}m² free; walls={len(walls)} boxes; "
      f"path detour={'n/a' if detour is None else f'{detour:.2f}x'}")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, (axT, axS) = plt.subplots(1, 2, figsize=(18, 8.5), gridspec_kw={"width_ratios": [1.3, 1]})
for cx, cy, dx, dy, cz, dz in floors:
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#eef6e9", edgecolor="none", zorder=1))
reach = free_mask & occ_d
YY, XX = np.where(reach)
axT.scatter(gx[XX], gy[YY], s=CELL * 0.5, marker="s", c="#2ca6ff", alpha=0.28, edgecolors="none", zorder=2,
            label=f"navmesh walkable ({coverage:.0f}% of free floor)")
for i, (cx, cy, dx, dy, cz, dz) in enumerate(furns):
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#9a9a9a", edgecolor="#4d4d4d",
                            lw=0.5, alpha=0.8, zorder=3, label="furniture (obstacle)" if i == 0 else None))
# WALL SEPARATORS (real, thin, solid) — the rooms-by-doors barriers
for i, (cx, cy, dx, dy) in enumerate(walls):
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#1a1a1a", edgecolor="none",
                            zorder=5, label="wall separator" if i == 0 else None))
axT.scatter(floor_pts[:, 0], floor_pts[:, 1], s=2.5, c="#0b4f9c", alpha=0.45, zorder=4)
if path is not None and len(path) >= 2:
    axT.plot(path[:, 0], path[:, 1], "-", color="#e6194b", lw=2.4, zorder=6,
             label=f"inter-room path (detour {detour:.2f}x)")
    axT.scatter(path[[0, -1], 0], path[[0, -1], 1], c="#e6194b", s=60, marker="*", zorder=7, edgecolors="k")
axT.set_title(f"Top-down: floor + furniture + WALL SEPARATORS + navmesh — {TITLE}")
axT.set_xlabel("X (cm)"); axT.set_ylabel("Y (cm)"); axT.set_aspect("equal"); axT.grid(alpha=0.25)
axT.legend(loc="upper right", fontsize=8, framealpha=0.92)

zlo, zhi = zf - 50, zf + 320
for cls, col in (("furniture", "#8a8a8a"), ("floor", "#4a7a3a")):
    for cx, cy, dx, dy, cz, dz in rects(cls):
        if cz - dz / 2 > zhi + 400:
            continue
        axS.add_patch(Rectangle((cx - dx / 2, cz - dz / 2), dx, dz, facecolor="none", edgecolor=col, lw=0.7, alpha=0.6))
axS.scatter(floor_pts[:, 0], floor_pts[:, 2], s=5, c="#0b4f9c", alpha=0.5)
axS.set_ylim(zlo, zhi); axS.set_title("Side (X-Z): navmesh on floor (box tops excluded)")
axS.set_xlabel("X (cm)"); axS.set_ylabel("Z (cm)"); axS.grid(alpha=0.25)

fig.suptitle(f"Rooms-by-doors navmesh: {TITLE}  |  {len(floor_pts)} floor nav pts, {coverage:.0f}% covered, "
             f"{len(walls)} wall boxes" + ("" if detour is None else f", path detour {detour:.2f}x"),
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
png = os.path.join(OUT, f"navmesh_{PFX}_walls.png")
fig.savefig(png, dpi=120); print("[PNG]", png)
