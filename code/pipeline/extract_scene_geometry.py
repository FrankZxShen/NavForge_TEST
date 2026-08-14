#
# Step 1 (integrity) + scene-geometry extraction for the navmesh overlay.
# Opens an Infinigen USD, verifies stage health, classifies every Mesh prim into
# floor / wall / furniture by name, computes its WORLD-space bbox, and writes 2D
# footprints (cm, UE frame = USD*100) so viz_navmesh can draw REAL scene geometry
# (not just furniture) under the navmesh points.
#
# usage: python extract_scene_geometry.py <usd> <out_geom_csv> [tag]
#
import os
import sys
from pxr import Usd, UsdGeom, Gf

USD = sys.argv[1]
OUT = sys.argv[2]
TAG = sys.argv[3] if len(sys.argv) > 3 else "scene"

# flat decor placed as Infinigen assets (Factory) that should NOT be drawn as solid obstacles
FLAT_DECOR = ("rug", "carpet", "wallart", "curtain", "blanket", "towel", "window", "painting", "mat", "cloth")
# vertical barriers only; ceiling/roof are horizontal room caps -> routed to "other" (not drawn)
WALLISH = ("wall", "door", "staircase", "beam", "pillar", "column", "railing")


def classify(name):
    low = name.lower()
    # An Infinigen *Factory* prim is a placed ASSET (furniture/lamp/etc); classify it as furniture
    # BEFORE the room-shell keywords, so e.g. "FloorLampFactory" is furniture, not floor.
    if "factory" in low:
        return "decor" if any(k in low for k in FLAT_DECOR) else "furniture"
    if "floor" in low:
        return "floor"
    if any(k in low for k in WALLISH):
        return "wall"
    return "other"


print(f"=== STEP 1: USD integrity — {USD} ===")
assert os.path.exists(USD), f"missing {USD}"
sz = os.path.getsize(USD) / 1e6
stage = Usd.Stage.Open(USD)
assert stage is not None, "stage failed to open"
mpu = UsdGeom.GetStageMetersPerUnit(stage)
up = UsdGeom.GetStageUpAxis(stage)
print(f"  opened OK | size={sz:.0f}MB | metersPerUnit={mpu} | upAxis={up}")

# world-bbox cache over default + render purposes
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                          [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

counts = {"floor": 0, "wall": 0, "furniture": 0, "decor": 0, "other": 0}
rows = []
gmin = [1e30, 1e30, 1e30]
gmax = [-1e30, -1e30, -1e30]
n_mesh = 0
n_bad = 0
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    n_mesh += 1
    name = prim.GetName()
    cls = classify(name)
    counts[cls] += 1
    try:
        bb = cache.ComputeWorldBound(prim)
        rng = bb.ComputeAlignedRange()
        mn = rng.GetMin()
        mx = rng.GetMax()
        if rng.IsEmpty():
            n_bad += 1
            continue
        # USD (m, Z-up) -> UE cm
        x0, y0, z0 = mn[0] * 100.0, mn[1] * 100.0, mn[2] * 100.0
        x1, y1, z1 = mx[0] * 100.0, mx[1] * 100.0, mx[2] * 100.0
    except Exception:
        n_bad += 1
        continue
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    dx, dy, dz = abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)
    rows.append((cls, cx, cy, cz, dx, dy, dz, name))
    # global extent: only from floor/wall/furniture (skip stray 'other' km-scale prims)
    if cls in ("floor", "wall", "furniture"):
        for i, (lo, hi) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            gmin[i] = min(gmin[i], lo)
            gmax[i] = max(gmax[i], hi)

print(f"  meshes={n_mesh} | floor={counts['floor']} wall={counts['wall']} "
      f"furniture={counts['furniture']} decor={counts['decor']} other={counts['other']} | bbox-fail={n_bad}")
print(f"  scene extent (cm): x[{gmin[0]:.0f},{gmax[0]:.0f}] y[{gmin[1]:.0f},{gmax[1]:.0f}] z[{gmin[2]:.0f},{gmax[2]:.0f}]")
print(f"  footprint: {(gmax[0]-gmin[0])/100:.1f} x {(gmax[1]-gmin[1])/100:.1f} m")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write("class,cx,cy,cz,dx,dy,dz,name\n")
    for r in rows:
        f.write("%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%s\n" % r)
print(f"[GEOM] wrote {len(rows)} prim footprints -> {OUT}")
print(f"[INTEGRITY] {TAG}: OK (mpu={mpu}, up={up}, meshes={n_mesh})")
