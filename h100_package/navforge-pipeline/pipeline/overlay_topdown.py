#
# Overlay navmesh (walkable points + wall separators + inter-room path) onto the top-down RGB and DEPTH
# renders. Uses camera_<tag>.json (top-down, symmetric FOV, looking -Z) so world XY -> pixel is exact.
# Also emits a collision-analysis panel (what Recast sees: floor slabs green, furniture red, walls black).
#
# usage: python overlay_topdown.py <tag> [flip]   flip in {default,fx,fy,fxy,swap,...} for calibration
#
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TAG = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "default"
O = os.environ.get("NAVFORGE_OUT", "out")

cam = json.load(open(f"{O}/camera_{TAG}.json"))
cx, cy, half, Wd, Hd = cam["cx"], cam["cy"], cam["half_cm"], cam["W"], cam["H"]
rgb = plt.imread(f"{O}/rgb_{TAG}.png")
depth = np.load(f"{O}/depth_{TAG}.npy")


def w2p(X, Y):
    # camera pitch=-90, yaw=0, roll=0: screen-up=+X(world), screen-right=+Y(world)
    if MODE == "default":
        u = (Y - (cy - half)) / (2 * half) * Wd
        v = ((cx + half) - X) / (2 * half) * Hd
    elif MODE == "fx":
        u = ((cy + half) - Y) / (2 * half) * Wd
        v = ((cx + half) - X) / (2 * half) * Hd
    elif MODE == "fy":
        u = (Y - (cy - half)) / (2 * half) * Wd
        v = (X - (cx - half)) / (2 * half) * Hd
    elif MODE == "xy":  # u from X, v from Y
        u = (X - (cx - half)) / (2 * half) * Wd
        v = ((cy + half) - Y) / (2 * half) * Hd
    else:
        u = (Y - (cy - half)) / (2 * half) * Wd
        v = ((cx + half) - X) / (2 * half) * Hd
    return u, v


def load_nav():
    p = np.loadtxt(f"{O}/nav_points_{TAG}_walls.csv", delimiter=",", skiprows=1)
    zf = np.median(p[:, 2])
    return p[np.abs(p[:, 2] - zf) < 80.0]


nav = load_nav()
path = None
if os.path.exists(f"{O}/nav_path_{TAG}.csv"):
    try:
        path = np.loadtxt(f"{O}/nav_path_{TAG}.csv", delimiter=",", skiprows=1)
        if path.ndim == 1:
            path = path.reshape(1, -1)
    except Exception:
        path = None
walls = []
if os.path.exists(f"{O}/wall_boxes_{TAG}.csv"):
    with open(f"{O}/wall_boxes_{TAG}.csv") as f:
        next(f)
        for l in f:
            q = l.strip().split(",")
            if len(q) >= 4:
                walls.append(tuple(map(float, q[:4])))

un, vn = w2p(nav[:, 0], nav[:, 1])

fig, axes = plt.subplots(1, 2, figsize=(20, 10))
# depth colored — normalize over IN-HOUSE depths only (exclude the void beyond the house edges,
# which for an ortho top-down cam reads ~2600m and would flatten the floor/furniture contrast).
dfin = depth[np.isfinite(depth)]
inhouse = dfin[dfin < 1500.0] if dfin.size else dfin  # <15m keeps floor(~10m)+furniture, drops void
ref = inhouse if inhouse.size > 100 else dfin
lo, hi = (np.percentile(ref, 2), np.percentile(ref, 98)) if ref.size else (0, 1)
depth_disp = np.where(depth < 1500.0, depth, hi)  # paint void at far end
for ax, base, title in [(axes[0], rgb, f"RGB (top-down) + navmesh — {TAG}"),
                        (axes[1], None, f"Depth (top-down) + navmesh — {TAG}")]:
    if base is not None:
        ax.imshow(base)
    else:
        ax.imshow(np.clip((depth_disp - lo) / max(hi - lo, 1e-6), 0, 1), cmap="viridis")
    ax.scatter(un, vn, s=2, c="#00e5ff", alpha=0.35, edgecolors="none", label="navmesh points")
    for wc in walls:
        wcx, wcy, wdx, wdy = wc
        # wall box corners -> pixel
        corners = [(wcx - wdx / 2, wcy - wdy / 2), (wcx + wdx / 2, wcy - wdy / 2),
                   (wcx + wdx / 2, wcy + wdy / 2), (wcx - wdx / 2, wcy + wdy / 2)]
        us_ = [w2p(a, b) for a, b in corners]
        xs = [p[0] for p in us_] + [us_[0][0]]; ys = [p[1] for p in us_] + [us_[0][1]]
        ax.plot(xs, ys, "-", color="#ff2d2d", lw=0.7, alpha=0.8)
    if path is not None and len(path) >= 2:
        pu, pv = w2p(path[:, 0], path[:, 1])
        ax.plot(pu, pv, "-", color="#ffe600", lw=2.5, label="inter-room path")
        ax.scatter(pu[[0, -1]], pv[[0, -1]], c="#ffe600", s=70, marker="*", edgecolors="k", zorder=5)
    ax.set_title(title); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis("off")
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle(f"Infinigen {TAG}: top-down RGB + depth with navmesh + wall separators (mode={MODE})", fontsize=14)
fig.tight_layout()
out = f"{O}/overlay_{TAG}.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("[OVERLAY]", out, "| nav pts", len(nav), "| walls", len(walls), "| mode", MODE)
