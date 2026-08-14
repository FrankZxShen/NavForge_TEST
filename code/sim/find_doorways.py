#
# find_doorways.py — locate doorway gaps in the rooms-by-doors wall rasterization, so a chosen subset
# can be CLOSED (blocker boxes appended to a walls CSV copy -> rebuild level) to inject GENUINE
# structural failures (unreachable targets / dead-end pockets) for the Gate(ii) blindspot test.
#
# Doorways are gaps inside collinear runs of wall boxes: rasterize walls to a 2D grid, then for each
# empty cell test whether walls flank it along x (door in a y-running wall) or along y. Clusters of
# such cells with door-like width (55-140cm) are doorways.
#
# usage: python find_doorways.py --tag Multi [--nav nav_points_Multi_walls.csv]
#   -> out/doorways_<tag>.json + doorways_<tag>.png (overlay on nav points for eyeballing)
#
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
CELL = 8.0            # cm / grid cell
FLANK = 260.0         # cm, how far to look for flanking wall along the wall line
DOOR_MIN, DOOR_MAX = 55.0, 140.0


def main():
    W = np.loadtxt(os.path.join(O, f"wall_boxes_{TAG}.csv"), delimiter=",", skiprows=1)
    lo = np.array([np.min(W[:, 0] - W[:, 2] / 2), np.min(W[:, 1] - W[:, 3] / 2)]) - 50
    hi = np.array([np.max(W[:, 0] + W[:, 2] / 2), np.max(W[:, 1] + W[:, 3] / 2)]) + 50
    nx, ny = int((hi[0] - lo[0]) / CELL) + 1, int((hi[1] - lo[1]) / CELL) + 1
    occ = np.zeros((nx, ny), bool)
    for cx, cy, dx, dy, _, _ in W:
        x0 = max(int((cx - dx / 2 - lo[0]) / CELL), 0); x1 = min(int((cx + dx / 2 - lo[0]) / CELL) + 1, nx)
        y0 = max(int((cy - dy / 2 - lo[1]) / CELL), 0); y1 = min(int((cy + dy / 2 - lo[1]) / CELL) + 1, ny)
        occ[x0:x1, y0:y1] = True

    k = int(FLANK / CELL)
    gap = np.zeros_like(occ)
    for ix in range(nx):
        for iy in range(ny):
            if occ[ix, iy]:
                continue
            # flanked along x (y-running wall with a gap here)?
            fx = occ[max(ix - k, 0):ix, iy].any() and occ[ix + 1:ix + k, iy].any()
            fy = occ[ix, max(iy - k, 0):iy].any() and occ[ix, iy + 1:iy + k].any()
            gap[ix, iy] = fx or fy

    # cluster gap cells (4-connectivity flood fill)
    seen = np.zeros_like(gap); doors = []
    for ix in range(nx):
        for iy in range(ny):
            if not gap[ix, iy] or seen[ix, iy]:
                continue
            stack, cells = [(ix, iy)], []
            seen[ix, iy] = True
            while stack:
                a, b = stack.pop(); cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a2, b2 = a + da, b + db
                    if 0 <= a2 < nx and 0 <= b2 < ny and gap[a2, b2] and not seen[a2, b2]:
                        seen[a2, b2] = True; stack.append((a2, b2))
            c = np.array(cells, float)
            wx = (c[:, 0].max() - c[:, 0].min() + 1) * CELL
            wy = (c[:, 1].max() - c[:, 1].min() + 1) * CELL
            width = min(wx, wy) if max(wx, wy) < DOOR_MAX * 2.2 else max(wx, wy)
            span = max(wx, wy)
            if DOOR_MIN <= span <= DOOR_MAX and min(wx, wy) <= DOOR_MAX:
                cx = lo[0] + (c[:, 0].mean() + 0.5) * CELL
                cy = lo[1] + (c[:, 1].mean() + 0.5) * CELL
                doors.append({"cx": round(float(cx), 1), "cy": round(float(cy), 1),
                              "dx": round(float(max(wx, 30.0)), 1), "dy": round(float(max(wy, 30.0)), 1),
                              "n_cells": len(cells)})

    doors.sort(key=lambda d: -d["n_cells"])
    out_json = os.path.join(O, f"doorways_{TAG}.json")
    json.dump(doors, open(out_json, "w"), indent=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(occ.T, origin="lower", cmap="Greys",
              extent=[lo[0], lo[0] + nx * CELL, lo[1], lo[1] + ny * CELL], alpha=0.9)
    nav_csv = os.path.join(O, f"nav_points_{TAG}_walls.csv")
    if os.path.exists(nav_csv):
        NP_ = np.loadtxt(nav_csv, delimiter=",", skiprows=1)
        ax.scatter(NP_[:, 0], NP_[:, 1], s=1, c="#4C78A8", alpha=0.4, label="nav points")
    for i, d in enumerate(doors):
        ax.add_patch(plt.Rectangle((d["cx"] - d["dx"] / 2, d["cy"] - d["dy"] / 2), d["dx"], d["dy"],
                                   fill=False, edgecolor="#E45756", lw=2))
        ax.annotate(str(i), (d["cx"], d["cy"]), color="#E45756", fontsize=11, fontweight="bold")
    ax.set_title(f"{TAG}: detected doorways ({len(doors)})"); ax.set_aspect("equal")
    out_png = os.path.join(O, f"doorways_{TAG}.png")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    print(f"[DOORWAYS] {len(doors)} candidates -> {out_json}")
    for i, d in enumerate(doors):
        print(f"  door {i}: center=({d['cx']:.0f},{d['cy']:.0f}) size=({d['dx']:.0f}x{d['dy']:.0f})cm cells={d['n_cells']}")
    print(f"[VIZ] {out_png}")
    print("DOORWAYS DONE")


if __name__ == "__main__":
    main()
