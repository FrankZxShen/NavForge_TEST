#
# viz_branches.py — visualize the branch GROUNDED-TRUTH results (branches.parquet + probe_metadata +
# branches_raw) so we can read the signal before the next experiment.
#
# Three panels (form chosen by the data's job):
#   A spatial  — top-down RGB with each branch drawn dp->waypoint, colored by grounded utility U
#                (DIVERGING: progress>0 blue, recede<0 red, 0 gray) + target markers. "Where branches
#                go and how good the grounded outcome is."
#   B change   — geodesic-to-target per probe step, one line per branch, colored by branch_type
#                (CATEGORICAL). Descending = approaching the target; ascending = receding.
#   C identity — U by branch_type (strip + mean). Sanity: does grounded U rank branch quality?
#
# usage: python viz_branches.py --tag Multi
#
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import pandas as pd

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
B = os.path.join(O, "branches")

# fixed categorical order (colorblind-safe), diverging map for U
TYPE_ORDER = ["target_biased", "random_far", "frontier"]
TYPE_COL = {"target_biased": "#4C78A8", "random_far": "#F58518", "frontier": "#54A24B"}
INK, MUTED, GRID = "#22252a", "#6b7280", "#e5e7eb"
U_CMAP = plt.get_cmap("RdBu")            # negative->red, positive->blue

df = pd.read_csv(os.path.join(B, "branches.csv"))
meta = json.load(open(os.path.join(B, "probe_metadata.json")))
raw = json.load(open(os.path.join(B, "branches_raw.json")))[TAG]
raw_by_id = {b["branch_id"]: b for b in raw}
cam = json.load(open(os.path.join(O, f"camera_{TAG}.json")))
rgb = plt.imread(os.path.join(O, f"rgb_{TAG}.png"))
cx, cy, half, Wd, Hd = cam["cx"], cam["cy"], cam["half_cm"], cam["W"], cam["H"]

umax = float(np.nanmax(np.abs(df["U"]))) or 1.0
unorm = TwoSlopeNorm(vmin=-umax, vcenter=0.0, vmax=umax)


def ext_to_ue_cm(p):                      # ext[x,up,z] (m) -> UE (x_cm, y_cm)
    return p[0] * 100.0, p[2] * 100.0     # UE_x=ext0, UE_y=ext2


def w2p(X, Y):                            # UE cm -> top-down pixel (matches overlay_topdown default)
    u = (Y - (cy - half)) / (2 * half) * Wd
    v = ((cx + half) - X) / (2 * half) * Hd
    return u, v


fig = plt.figure(figsize=(17, 8.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1, 1],
                      hspace=0.32, wspace=0.18)

# ── A: spatial ───────────────────────────────────────────────────────────────
axA = fig.add_subplot(gs[:, 0])
axA.imshow(rgb)
# targets (unique)
seen_t = set()
for _, r in df.iterrows():
    b = raw_by_id[r["branch_id"]]
    tc = tuple(np.round(b["target"]["nav_point"], 2))
    if tc not in seen_t:
        seen_t.add(tc)
        tx, ty = ext_to_ue_cm(np.asarray(b["target"]["nav_point"]))
        pu, pv = w2p(tx, ty)
        axA.scatter(pu, pv, marker="X", s=150, c="#111", edgecolors="w", linewidths=1.4, zorder=6)
# branches dp->waypoint colored by U
for _, r in df.iterrows():
    b = raw_by_id[r["branch_id"]]
    dx, dy = ext_to_ue_cm(np.asarray(b["dp_pos"]))
    wx, wy = ext_to_ue_cm(np.asarray(b["waypoint"]))
    du, dv = w2p(dx, dy); wu, wv = w2p(wx, wy)
    col = U_CMAP(unorm(r["U"])) if np.isfinite(r["U"]) else "#999"
    axA.annotate("", xy=(wu, wv), xytext=(du, dv),
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, alpha=0.95, shrinkA=0, shrinkB=0), zorder=5)
# decision points
for did in sorted(set(b["dp_id"] for b in raw)):
    b = next(bb for bb in raw if bb["dp_id"] == did)
    dx, dy = ext_to_ue_cm(np.asarray(b["dp_pos"])); du, dv = w2p(dx, dy)
    axA.scatter(du, dv, marker="*", s=320, c="#ffd000", edgecolors="#111", linewidths=1.3, zorder=7)
    axA.text(du + 8, dv - 8, f"DP{did}", color="#111", fontsize=9, fontweight="bold", zorder=8)
axA.set_xlim(0, Wd); axA.set_ylim(Hd, 0); axA.axis("off")
axA.set_title(f"{TAG}: branches on the scene, colored by grounded utility U",
              fontsize=13, color=INK, pad=8)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=unorm, cmap=U_CMAP), ax=axA, fraction=0.04, pad=0.02)
cb.set_label("U  (recede  ◄  0  ►  progress)", color=INK)
axA.scatter([], [], marker="*", s=200, c="#ffd000", edgecolors="#111", label="decision point")
axA.scatter([], [], marker="X", s=120, c="#111", edgecolors="w", label="target object")
axA.legend(loc="lower right", fontsize=9, framealpha=0.9)

# ── B: geodesic-to-target per step (change over probe steps) ─────────────────
axB = fig.add_subplot(gs[0, 1])
for _, r in df.iterrows():
    m = meta.get(str(r["branch_id"]))
    if not m:
        continue
    ys = [m["geo_start"]] + list(m["geo_per_step"])
    xs = list(range(len(ys)))
    axB.plot(xs, ys, "-o", color=TYPE_COL[r["branch_type"]], ms=4, lw=1.8, alpha=0.85)
for t in TYPE_ORDER:
    axB.plot([], [], "-o", color=TYPE_COL[t], ms=5, label=t)
axB.set_xlabel("probe step", color=MUTED); axB.set_ylabel("geodesic to target (m)", color=MUTED)
axB.set_title("Grounded outcome: distance-to-target along each branch", fontsize=12, color=INK)
axB.axhline(0, color=GRID, lw=1)
axB.grid(True, color=GRID, lw=0.7, alpha=0.7); axB.set_axisbelow(True)
for s in axB.spines.values():
    s.set_color(GRID)
axB.tick_params(colors=MUTED)
axB.legend(fontsize=8, frameon=False, title="branch type", title_fontsize=8)

# ── C: U by branch_type (identity) ───────────────────────────────────────────
axC = fig.add_subplot(gs[1, 1])
rng = np.random.default_rng(0)
_ymax = float(df["U"].max()); _ymin = float(df["U"].min()); _rng = max(_ymax - _ymin, 1e-6)
axC.set_ylim(_ymin - 0.12 * _rng, _ymax + 0.22 * _rng)
for i, t in enumerate(TYPE_ORDER):
    vals = df.loc[df["branch_type"] == t, "U"].dropna().values
    xj = i + (rng.random(len(vals)) - 0.5) * 0.24
    axC.scatter(xj, vals, s=70, color=TYPE_COL[t], edgecolors="w", linewidths=1.0, alpha=0.95, zorder=3)
    if len(vals):
        axC.plot([i - 0.2, i + 0.2], [vals.mean()] * 2, color=INK, lw=2.4, zorder=4)
        axC.text(i, _ymax + 0.10 * _rng, f"μ={vals.mean():.2f}", ha="center", va="center",
                 color=INK, fontsize=9, fontweight="bold")
axC.axhline(0, color=MUTED, lw=1, ls="--", alpha=0.7)
axC.set_xticks(range(len(TYPE_ORDER))); axC.set_xticklabels(TYPE_ORDER, color=INK)
axC.set_ylabel("grounded utility U", color=MUTED)
axC.set_title("U by branch type  (bar = mean)", fontsize=12, color=INK, pad=10)
axC.grid(True, axis="y", color=GRID, lw=0.7, alpha=0.7); axC.set_axisbelow(True)
for s in axC.spines.values():
    s.set_color(GRID)
axC.tick_params(colors=MUTED)

fig.suptitle(f"NavForge branch grounded-truth — {TAG}  "
             f"({len(df)} branches, {df['dp_id'].nunique()} decision points, "
             f"U∈[{df['U'].min():.2f},{df['U'].max():.2f}])",
             fontsize=14, color=INK, y=0.99)
out = os.path.join(B, f"branches_viz_{TAG}.png")
fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
print("[VIZ]", out)
