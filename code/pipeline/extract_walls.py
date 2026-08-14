#
# Wall-separation prep: rasterize the actual wall-mesh triangles into an XY occupancy grid, so door
# OPENINGS remain as gaps (a convex hull would fill them). Merge occupied cells into thin box colliders
# that build_level spawns as tall wall barriers. Output: wall_boxes_<tag>.csv (UE cm) + a mask PNG to
# eyeball that doors are preserved BEFORE any UE rebuild.
#
# usage: python extract_walls.py <usd> <tag> [cell_cm]
#
import os, sys
import numpy as np
from pxr import Usd, UsdGeom, Gf

USD = sys.argv[1]
TAG = sys.argv[2]
CELL = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0  # cm grid
OUT = os.environ.get("NAVFORGE_OUT", "out")

WALLISH = ("wall", "door", "staircase", "railing")  # vertical barriers; door frames included so jambs block
FLAT_DECOR = ("rug", "carpet", "wallart", "curtain", "blanket", "towel", "window", "painting", "mat", "cloth")


def is_wall(name):
    low = name.lower()
    if "factory" in low:
        return False
    return any(k in low for k in WALLISH)


stage = Usd.Stage.Open(USD)
cache = UsdGeom.XformCache(Usd.TimeCode.Default())

# gather wall triangles in UE cm frame (X, -Y)
tris = []  # each: (2x3) xy of triangle vertices
zmins, zmaxs = [], []
n_wall = 0
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    if not is_wall(prim.GetName()):
        continue
    n_wall += 1
    m = UsdGeom.Mesh(prim)
    pts = m.GetPointsAttr().Get()
    if not pts:
        continue
    x2w = cache.GetLocalToWorldTransform(prim)
    wp = np.array([[*x2w.Transform(Gf.Vec3d(p[0], p[1], p[2]))] for p in pts])  # meters, world
    # UE cm frame: x*100, -y*100, z*100
    wp_ue = np.column_stack([wp[:, 0] * 100.0, -wp[:, 1] * 100.0, wp[:, 2] * 100.0])
    counts = m.GetFaceVertexCountsAttr().Get()
    idx = m.GetFaceVertexIndicesAttr().Get()
    if not counts or not idx:
        continue
    idx = np.array(idx); k = 0
    for c in counts:
        face = idx[k:k + c]; k += c
        # fan-triangulate, keep only near-vertical faces (walls), skip floor/ceiling caps
        for t in range(1, c - 1):
            a, b, cc = face[0], face[t], face[t + 1]
            v0, v1, v2 = wp_ue[a], wp_ue[b], wp_ue[cc]
            # normal
            n = np.cross(v1 - v0, v2 - v0)
            nn = np.linalg.norm(n)
            if nn < 1e-6:
                continue
            nz = abs(n[2] / nn)
            if nz > 0.5:   # mostly horizontal (floor/ceiling of the shell) -> skip
                continue
            tris.append(np.array([v0[:2], v1[:2], v2[:2]]))
            zmins.append(min(v0[2], v1[2], v2[2])); zmaxs.append(max(v0[2], v1[2], v2[2]))

print(f"[{TAG}] wall meshes={n_wall}  vertical wall triangles={len(tris)}")
if not tris:
    print("no wall triangles; abort"); sys.exit(1)
allxy = np.vstack([t for t in tris])
x0, y0 = allxy[:, 0].min(), allxy[:, 1].min()
x1, y1 = allxy[:, 0].max(), allxy[:, 1].max()
nx = int(np.ceil((x1 - x0) / CELL)) + 1
ny = int(np.ceil((y1 - y0) / CELL)) + 1
mask = np.zeros((ny, nx), dtype=bool)


def draw_seg(p, q):
    # rasterize a 2D segment (wall footprint line) into the grid via supersampled walk
    L = np.hypot(q[0] - p[0], q[1] - p[1])
    steps = max(1, int(L / (CELL * 0.5)))
    for s in range(steps + 1):
        t = s / steps
        gx = p[0] + t * (q[0] - p[0]); gy = p[1] + t * (q[1] - p[1])
        ci = int((gx - x0) / CELL); cj = int((gy - y0) / CELL)
        if 0 <= ci < nx and 0 <= cj < ny:
            mask[cj, ci] = True


# a vertical wall projects to a LINE in XY: rasterize each triangle's edges as segments
for tri in tris:
    draw_seg(tri[0], tri[1]); draw_seg(tri[1], tri[2]); draw_seg(tri[2], tri[0])

# dilate to give walls ~1 cell of thickness on each side (closes hairline sampling gaps)
d = mask.copy()
d[:-1, :] |= mask[1:, :]; d[1:, :] |= mask[:-1, :]
d[:, :-1] |= mask[:, 1:]; d[:, 1:] |= mask[:, :-1]
mask = d
print(f"[{TAG}] grid {nx}x{ny}@{CELL:.0f}cm  occupied cells={mask.sum()} ({100*mask.sum()/mask.size:.1f}%)")

# merge occupied cells -> boxes: horizontal runs per row, then merge vertically adjacent equal-span runs
boxes = []  # (cx,cy,dx,dy) UE cm
runs_by_row = []
for j in range(ny):
    row = mask[j]; runs = []; i = 0
    while i < nx:
        if row[i]:
            s = i
            while i < nx and row[i]:
                i += 1
            runs.append((s, i - 1))
        else:
            i += 1
    runs_by_row.append(runs)
used = [dict() for _ in range(ny)]
for j in range(ny):
    for (s, e) in runs_by_row[j]:
        if used[j].get((s, e)):
            continue
        j2 = j
        while j2 + 1 < ny and (s, e) in runs_by_row[j2 + 1]:
            used[j2 + 1][(s, e)] = True
            j2 += 1
        cx = x0 + (s + (e - s + 1) / 2.0) * CELL
        cy = y0 + (j + (j2 - j + 1) / 2.0) * CELL
        dx = (e - s + 1) * CELL
        dy = (j2 - j + 1) * CELL
        boxes.append((cx, cy, dx, dy))
zmin = float(np.percentile(zmins, 2)); zmax = float(np.percentile(zmaxs, 98))
print(f"[{TAG}] merged into {len(boxes)} wall boxes; z=[{zmin:.0f},{zmax:.0f}]cm")

with open(f"{OUT}/wall_boxes_{TAG}.csv", "w") as f:
    f.write("cx,cy,dx,dy,zmin,zmax\n")
    for cx, cy, dx, dy in boxes:
        f.write(f"{cx:.1f},{cy:.1f},{dx:.1f},{dy:.1f},{zmin:.1f},{zmax:.1f}\n")
print(f"[{TAG}] wrote {OUT}/wall_boxes_{TAG}.csv")

# verification PNG: wall mask (doors should be visible GAPS)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(mask, origin="lower", extent=[x0, x1, y0, y1], cmap="Greys", aspect="equal")
    ax.set_title(f"{TAG}: wall occupancy (dark=wall, white gaps=doors/openings)  {len(boxes)} boxes")
    ax.set_xlabel("X cm"); ax.set_ylabel("Y cm")
    fig.savefig(f"{OUT}/wallmask_{TAG}.png", dpi=110, bbox_inches="tight")
    print(f"[{TAG}] wrote {OUT}/wallmask_{TAG}.png")
except Exception as e:
    print("mask png failed:", e)
