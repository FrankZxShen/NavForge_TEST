#
# Scene-geometry + navmesh coverage visualization (the Step-4 deliverable).
#   left  : top-down floorplan (real Infinigen floor/wall/furniture from the USD) with the
#           navmesh walkable region (occupancy of navigable points) + a COVERAGE metric
#   right : side X-Z section (geometry z-clipped) with navigable-point heights
# Frames are reconciled: geom CSV is raw-USD*100; UE import flips Y, so we set geom_y := -geom_y
# to land in the SAME UE-world frame as the navmesh points.
#
# usage: python viz_navmesh2.py <nav_csv> <geom_csv> <out_dir> <prefix> "<title>"
#
import os
import sys
import numpy as np

NAV = sys.argv[1]
GEOM = sys.argv[2]
OUT = sys.argv[3]
PFX = sys.argv[4] if len(sys.argv) > 4 else "scene"
TITLE = sys.argv[5] if len(sys.argv) > 5 else PFX
os.makedirs(OUT, exist_ok=True)

pts = np.loadtxt(NAV, delimiter=",", skiprows=1)
if pts.ndim == 1:
    pts = pts.reshape(1, -1)

# geometry: class,cx,cy,cz,dx,dy,dz,name  (cx/cy/... in USD*100 cm; flip Y into UE frame)
rows = []
with open(GEOM) as f:
    next(f)
    for line in f:
        p = line.rstrip("\n").split(",")
        if len(p) < 7:
            continue
        cls = p[0]
        cx, cy, cz, dx, dy, dz = map(float, p[1:7])
        cy = -cy  # USD -> UE frame
        rows.append((cls, cx, cy, cz, dx, dy, dz))


def rects(cls):
    return [(cx, cy, dx, dy, cz, dz) for c, cx, cy, cz, dx, dy, dz in rows if c == cls]


floors = rects("floor")
walls = rects("wall")
furns = rects("furniture")
decor = rects("decor")

# ---------- coverage metric: grid the FLOOR footprint, mark free (floor & !furniture) cells,
#            then measure the fraction reached by the navmesh (a nav point within one cell). ----------
# cell size ~ mean nav-point spacing so occupancy reflects the navmesh REGION, not sample sparsity
CELL = float(sys.argv[6]) if len(sys.argv) > 6 else 50.0  # cm
if floors:
    fx0 = min(cx - dx / 2 for cx, cy, dx, dy, cz, dz in floors)
    fx1 = max(cx + dx / 2 for cx, cy, dx, dy, cz, dz in floors)
    fy0 = min(cy - dy / 2 for cx, cy, dx, dy, cz, dz in floors)
    fy1 = max(cy + dy / 2 for cx, cy, dx, dy, cz, dz in floors)
else:
    fx0, fx1 = pts[:, 0].min(), pts[:, 0].max()
    fy0, fy1 = pts[:, 1].min(), pts[:, 1].max()

nx = max(1, int((fx1 - fx0) / CELL))
ny = max(1, int((fy1 - fy0) / CELL))
gx = np.linspace(fx0, fx1, nx)
gy = np.linspace(fy0, fy1, ny)


def cells_in_rects(rlist, grid_x, grid_y):
    m = np.zeros((len(grid_y), len(grid_x)), dtype=bool)
    for cx, cy, dx, dy, cz, dz in rlist:
        xi = (grid_x >= cx - dx / 2) & (grid_x <= cx + dx / 2)
        yi = (grid_y >= cy - dy / 2) & (grid_y <= cy + dy / 2)
        if xi.any() and yi.any():
            m[np.ix_(yi, xi)] = True
    return m


floor_mask = cells_in_rects(floors, gx, gy) if floors else np.ones((ny, nx), bool)
furn_mask = cells_in_rects(furns, gx, gy)
free_mask = floor_mask & (~furn_mask)

# navmesh occupancy: cell hit if any nav point lands in it
occ = np.zeros((ny, nx), dtype=bool)
ix = np.clip(((pts[:, 0] - fx0) / (fx1 - fx0 + 1e-9) * (nx - 1)).astype(int), 0, nx - 1)
iy = np.clip(((pts[:, 1] - fy0) / (fy1 - fy0 + 1e-9) * (ny - 1)).astype(int), 0, ny - 1)
occ[iy, ix] = True
# dilate by 1 cell (a navmesh poly a bit larger than a point sample)
occ_d = occ.copy()
occ_d[:-1, :] |= occ[1:, :]; occ_d[1:, :] |= occ[:-1, :]
occ_d[:, :-1] |= occ[:, 1:]; occ_d[:, 1:] |= occ[:, :-1]

free_n = int(free_mask.sum())
covered_n = int((free_mask & occ_d).sum())
coverage = 100.0 * covered_n / max(free_n, 1)
cell_area = (CELL / 100.0) ** 2
print(f"[COVERAGE] {PFX}: free floor area={free_n*cell_area:.1f} m^2  reached={covered_n*cell_area:.1f} m^2  "
      f"coverage={coverage:.1f}%  (grid {nx}x{ny}@{CELL:.0f}cm, {pts.shape[0]} nav pts)")

# ---------- matplotlib ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, (axT, axS) = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1.25, 1]})

# --- top-down floorplan ---
# floor fill
for cx, cy, dx, dy, cz, dz in floors:
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#dff0d8",
                            edgecolor="#4a7a3a", lw=1.0, alpha=0.9, zorder=1))
# navmesh reachable region (green cells) as the walkable-area proof
reach_cells = free_mask & occ_d
YY, XX = np.where(reach_cells)
axT.scatter(gx[XX], gy[YY], s=(CELL * 0.55), marker="s", c="#2ca6ff", alpha=0.30,
            edgecolors="none", zorder=2, label=f"navmesh walkable ({coverage:.0f}% of free floor)")
# furniture obstacles
for i, (cx, cy, dx, dy, cz, dz) in enumerate(furns):
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="#8a8a8a",
                            edgecolor="#4d4d4d", lw=0.6, alpha=0.75, zorder=3,
                            label="furniture (obstacle)" if i == 0 else None))
# decor (thin, non-blocking) faint
for cx, cy, dx, dy, cz, dz in decor:
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="none",
                            edgecolor="#c9a0dc", lw=0.5, ls=":", alpha=0.6, zorder=3))
# walls: room-shell meshes have room-sized bboxes, so draw them as OUTLINES (room boundaries),
# never filled (a fill would hide the floor + in-room nav points).
for i, (cx, cy, dx, dy, cz, dz) in enumerate(walls):
    axT.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, facecolor="none",
                            edgecolor="#222222", lw=1.6, alpha=0.9, zorder=4,
                            label="room wall (boundary)" if i == 0 else None))
# nav points
axT.scatter(pts[:, 0], pts[:, 1], s=3, c="#0b4f9c", alpha=0.5, zorder=5, label=f"{pts.shape[0]} nav samples")
axT.set_title(f"Top-down floorplan + navmesh coverage — {TITLE}")
axT.set_xlabel("X (cm)"); axT.set_ylabel("Y (cm)"); axT.set_aspect("equal"); axT.grid(alpha=0.25)
axT.legend(loc="upper right", fontsize=8, framealpha=0.9)

# --- side X-Z (z-clip to a room's worth above floor) ---
zf = np.median([cz - dz / 2 for cx, cy, dx, dy, cz, dz in floors]) if floors else pts[:, 2].min()
zlo, zhi = zf - 50, zf + 450
for cls, col in (("furniture", "#8a8a8a"), ("wall", "#333333"), ("floor", "#4a7a3a")):
    for cx, cy, dx, dy, cz, dz in rects(cls):
        z0 = cz - dz / 2
        if z0 > zhi + 500:
            continue
        axS.add_patch(Rectangle((cx - dx / 2, z0), dx, dz, facecolor="none", edgecolor=col, lw=0.7, alpha=0.7))
axS.scatter(pts[:, 0], pts[:, 2], s=5, c="#0b4f9c", alpha=0.5)
axS.set_ylim(zlo, zhi)
axS.set_title("Side (X-Z) section — navmesh sits on the floor, under furniture")
axS.set_xlabel("X (cm)"); axS.set_ylabel("Z (cm)"); axS.grid(alpha=0.25)

fig.suptitle(f"Infinigen → UE navmesh: {TITLE}  |  {pts.shape[0]} navigable pts  |  "
             f"floor {free_n*cell_area:.0f} m² free, {coverage:.0f}% navmesh-covered",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
png = os.path.join(OUT, f"navmesh_{PFX}_scene.png")
fig.savefig(png, dpi=120)
print("[PNG]", png)

# ---------- plotly interactive ----------
try:
    import plotly.graph_objects as go

    def box_edges(cx, cy, cz, dx, dy, dz):
        ex, ey, ez = dx / 2, dy / 2, dz / 2
        c = [(cx + sx * ex, cy + sy * ey, cz + sz * ez) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        E = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        xs, ys, zs = [], [], []
        for a, b in E:
            xs += [c[a][0], c[b][0], None]; ys += [c[a][1], c[b][1], None]; zs += [c[a][2], c[b][2], None]
        return xs, ys, zs

    data = []
    for cls, col, nm in (("furniture", "gray", "furniture"), ("wall", "black", "wall"), ("floor", "green", "floor")):
        first = True
        for cx, cy, dx, dy, cz, dz in rects(cls):
            if cz - dz / 2 > zhi + 800:
                continue
            xs, ys, zs = box_edges(cx, cy, cz, dx, dy, dz)
            data.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                                     line=dict(color=col, width=2), name=nm, legendgroup=nm,
                                     showlegend=first)); first = False
    data.append(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                             marker=dict(size=2, color="#0b4f9c"), name="navmesh points"))
    fig2 = go.Figure(data=data)
    fig2.update_layout(title=f"Infinigen navmesh — {TITLE} ({pts.shape[0]} pts, {coverage:.0f}% floor coverage)",
                       scene=dict(aspectmode="data", xaxis_title="X cm", yaxis_title="Y cm", zaxis_title="Z cm"))
    html = os.path.join(OUT, f"navmesh_{PFX}_scene.html")
    fig2.write_html(html, include_plotlyjs="cdn")
    print("[HTML]", html)
except Exception as e:
    print("plotly failed (PNG still produced):", e)
