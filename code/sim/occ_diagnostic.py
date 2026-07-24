#!/usr/bin/env python3
# occ_diagnostic.py — 排查 PI 指出的两个问题:
#   (1) 语义分割与 RGB 是否对齐(同相机应对齐;做边缘叠加目视);
#   (2) RGB 是否过曝(直方图/裁剪比例);
#   (3) 顺带核相机真实 FOV(投影用):对准一个已知 nav 目标,看投影点是否落在目标上。
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, HERE)
from ue_bridge import SimEnv
OUT = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
QC = f"{OUT}/phase1/qc"


def colorize(sem):
    rng = np.random.default_rng(0); out = np.zeros((*sem.shape, 3))
    for k in np.unique(sem):
        out[sem == k] = np.array([.12,.12,.12]) if k <= 0 else rng.random(3)
    return out


def edges(sem):
    e = np.zeros(sem.shape, bool)
    e[:-1, :] |= sem[:-1, :] != sem[1:, :]
    e[:, :-1] |= sem[:, :-1] != sem[:, 1:]
    return e


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cfg = dict(img_wh=512, hfov_deg=90.0, nav_pool=3000)
    with SimEnv("P1occ", cfg) as env:
        P = np.asarray([env._ext_m(p) for p in env._nav_pool])
        P = P[np.abs(P[:, 1] - env.floor_height) < 0.5]
        # 三个视角:走廊朝前、走廊朝侧墙、贴近某物
        corr = P[(P[:, 0] > 3.5) & (P[:, 0] < 6.5)]
        dp = corr[np.argmin(np.abs(corr[:, 0] - 5.0))]
        views = [("corridor_fwd", dp, 0.0), ("corridor_side", dp, math.pi/2)]

        fig, ax = plt.subplots(len(views), 3, figsize=(15, 5*len(views)))
        if len(views) == 1: ax = ax[None, :]
        for row, (name, pos, ang) in enumerate(views):
            obs = env.get_observation(pos, ang)
            rgb, dep, sem = obs["rgb"], obs["depth"], obs["semantic"]
            clip = float((rgb > 250).mean() * 100); mean = float(rgb.mean())
            print(f"[DIAG] {name}: rgb{rgb.shape} dtype={rgb.dtype} min={rgb.min()} max={rgb.max()} "
                  f"mean={mean:.0f} clipped>250={clip:.1f}%  sem{sem.shape} ids={np.unique(sem).size} "
                  f"depth[{np.nanmin(dep):.1f},{np.nanmax(dep):.1f}]m", flush=True)
            # RGB(原始)| 语义彩色 | 语义边缘叠加在 RGB 上(检查对齐)
            ax[row,0].imshow(rgb); ax[row,0].set_title(f"{name}: RGB raw (clip>250={clip:.0f}%, mean={mean:.0f})", fontsize=9)
            ax[row,1].imshow(colorize(sem)); ax[row,1].set_title(f"semantic seg ({np.unique(sem).size} ids)", fontsize=9)
            ov = rgb.astype(float)/255.0; ov[edges(sem)] = [1,0,0]
            ax[row,2].imshow(ov); ax[row,2].set_title("semantic EDGES (red) overlaid on RGB — aligned?", fontsize=9)
            for c in range(3): ax[row,c].axis("off")
        fig.suptitle("Diagnostic: do semantic-seg boundaries follow RGB object edges? is RGB overexposed?", fontsize=11)
        fig.tight_layout(); p = f"{QC}/occ_diagnostic.png"; fig.savefig(p, dpi=100, bbox_inches="tight"); plt.close(fig)
        print(f"[VIZ] {p}", flush=True)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
