#
# Emit SOLID, floor-contacting furniture footprints as nav obstacles (Bug 1 fix input for build 4d).
# Reads geom_<tag>.csv (USD frame, cm) and writes furniture_obst_<tag>.csv in UE frame:
#   - Y is flipped (UE_Y = -USD_Y),
#   - only items whose box TOP > 20cm (solid, not a flat rug/mat) AND BOTTOM < 40cm (rests on the
#     floor, not a book on a shelf) are kept,
#   - rugs/mats/carpets/blankets/doors/curtains/windows are dropped by name (walkable / openings).
#
# usage: python extract_furniture.py <tag>
#
import sys, os

TAG = sys.argv[1] if len(sys.argv) > 1 else "M1"
O = os.environ.get("NAVFORGE_OUT", "out")
FLAT = ("rug", "mat", "carpet", "blanket", "comforter", "towel", "door",
        "curtain", "window", "quilt", "duvet", "sheet", "painting", "wallart")

rows = []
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
        top, bot = cz + dz / 2.0, cz - dz / 2.0
        if top < 20.0 or bot > 40.0:          # flat covering, or elevated decor -> not a floor obstacle
            continue
        if any(k in nm for k in FLAT):
            continue
        rows.append((cx, -cy, dx, dy, bot, top))   # Y-flip to UE frame

with open(f"{O}/furniture_obst_{TAG}.csv", "w") as f:
    f.write("cx,cy,dx,dy,zmin,zmax\n")
    for r in rows:
        f.write("%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n" % r)
print(f"[FURN] {TAG}: wrote {len(rows)} solid floor-furniture obstacle boxes -> furniture_obst_{TAG}.csv")
