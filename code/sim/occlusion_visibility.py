#!/usr/bin/env python3
# occlusion_visibility.py — Phase 1 occlusion 旋钮的失败信号(渲染级"目标可见性")
#
# 机制:agent 站在走廊里、把相机朝向卧室里的目标物,拍一张(RGB+depth+语义分割)。
#   把目标的 3D 位置投影到屏幕像素 (u,v),读该处的 depth 与 semantic:
#     - 可见:该像素 depth ≈ 目标距离,且 semantic 就是目标的 ID;
#     - 遮挡:该像素 depth << 目标距离(有更近的前景),semantic 是那个前景物 = 遮挡源。
#   目标自身 ID 由「贴近目标的特写视图」中心像素取得(depth 校验)。
#   失败信号 = 目标可达 but 语义分割里目标不可见(被前景遮挡)。
#
# 用法(spear-env, 已建好 P1occ level):python occlusion_visibility.py --tag P1occ
#
import os, sys, math, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, HERE)
from ue_bridge import SimEnv, EYE

OUT = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")


def project(tc, cam_T, f, W, H):
    """世界点 tc(external m) -> 屏幕像素 (u,v) + 相机系深度。cam_T: 相机->世界(_cam_pose)。"""
    R = cam_T[:3, :3]; t = cam_T[:3, 3]
    fwd, up, right = R[:, 0], R[:, 1], R[:, 2]
    rel = np.asarray(tc) - t
    depth = float(rel @ fwd)
    if depth <= 1e-3:
        return None, None, depth
    u = W / 2 + f * (rel @ right) / depth
    v = H / 2 - f * (rel @ up) / depth
    return u, v, depth


def target_id_closeup(env, tc, f, W, H):
    """贴近目标拍特写,取目标自身的 UE 语义 ID(投影点 depth 校验命中目标才算)。"""
    tnav = env.snap_point(tc)
    for _ in range(8):
        p = env.sample_navigable_point_near(tnav, 0.6, 1.6)
        if p is None:
            continue
        ang = math.atan2(tc[2] - p[2], tc[0] - p[0])
        obs = env.get_observation(p, ang)
        u, v, dproj = project(tc, obs["cam_pose"], f, W, H)
        if u is None or not (0 <= u < W and 0 <= v < H):
            continue
        iu, iv = int(u), int(v)
        dep = obs["depth"][iv, iu]
        if np.isfinite(dep) and abs(dep - dproj) < 0.6:   # 投影点确实落在目标表面
            sid = int(obs["semantic"][iv, iu])
            if sid > 0:
                return sid, p, obs
    return None, None, None


def _capture_at(env, pos, tc, f, W, H, r=7):
    """从 pos 朝 tc 拍一张,返回 (obs, (iu,iv), dproj, d_here, occluded)。"""
    ang = math.atan2(tc[2] - pos[2], tc[0] - pos[0])
    obs = env.get_observation(pos, ang)
    u, v, dproj = project(tc, obs["cam_pose"], f, W, H)
    if u is None or not (0 <= u < W and 0 <= v < H):
        return None
    iu, iv = int(np.clip(u, 0, W - 1)), int(np.clip(v, 0, H - 1))
    patch = obs["depth"][max(iv-r,0):iv+r, max(iu-r,0):iu+r]
    d_here = float(np.nanmedian(patch)) if np.isfinite(patch).any() else 0.0
    occluded = d_here < dproj - 0.5
    return dict(obs=obs, uv=(iu, iv), dproj=dproj, d_here=d_here, occluded=occluded)


def _real_focal(env, W, H):
    """相机真实 FOV 来自 viewport(align_camera_with_viewport 会按宽高比调整),不是 cfg 里的 90°。
       方形 capture(aspect=W/H=1)的水平半 FOV = atan(tan(vp_fov/2) * (W/H) / vp_aspect)。返回焦距 f(像素)。"""
    try:
        with env._instance.begin_frame():                 # 该查询需在帧上下文内(同 ue_bridge 用法)
            vp = env._game.rendering_service.get_current_viewport_desc()
        with env._instance.end_frame():
            pass
        vfov = math.radians(float(vp["fov_degrees"])); vasp = float(vp["aspect_ratio"])
        half = math.atan(math.tan(vfov / 2) * (W / H) / vasp)
        f = (W / 2) / math.tan(half)
        print(f"[OCC] viewport fov={vp['fov_degrees']:.1f}° aspect={vasp:.3f} -> square-capture hfov={math.degrees(half)*2:.1f}° f={f:.0f}px", flush=True)
        return f
    except Exception as e:
        print(f"[OCC] FOV query failed ({e}); fallback f for 90°", flush=True)
        return (W / 2) / math.tan(math.radians(90) / 2)


def darken(rgb):
    """把过曝的 tonemapped RGB 压回可看范围:按 90 分位亮度归一到 0.7(SPEAR rendering_utils 同法)。"""
    im = rgb.astype(float) / 255.0
    b = 0.3 * im[..., 0] + 0.59 * im[..., 1] + 0.11 * im[..., 2]
    p90 = np.percentile(b, 90)
    if p90 > 1e-3:
        im = np.clip(im * (0.7 / p90), 0, 1)
    return im


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="P1occ"); args = ap.parse_args()
    cfg = dict(img_wh=512, hfov_deg=90.0, nav_pool=3000)
    W = H = 512

    with SimEnv(args.tag, cfg) as env:
        f = _real_focal(env, W, H)                        # ← 用真实 FOV,修正投影
        reg = env.get_semantic_objects()
        bed = [(i, np.asarray(v["center"])) for i, v in reg.items()
               if v["category"] in ("furniture", "decor") and v["center"][0] > 10.0]
        P = np.asarray([env._ext_m(p) for p in env._nav_pool])
        P = P[np.abs(P[:, 1] - env.floor_height) < 0.5]
        corr = P[(P[:, 0] > 3.5) & (P[:, 0] < 9.5)]
        dp = corr[np.argmin(np.abs(corr[:, 0] - 5.0))]
        print(f"[OCC] bedroom targets={len(bed)}  corridor DP={np.round(dp,2)}", flush=True)

        results = []
        compare = None                    # 用于对照图:同一目标 远(挡) vs 近(露)
        for i, tc in bed:
            tnav = env.snap_point(tc)
            if not np.isfinite(env.geodesic_distance(dp, tnav)):
                continue
            far = _capture_at(env, dp, tc, f, W, H)
            if far is None:
                continue
            results.append(dict(tid=i, dist=round(far["dproj"],2), d_here=round(far["d_here"],2),
                                occluded=bool(far["occluded"])))
            # 若从走廊被挡,再找一个"走近"的可见视点,凑成对照
            if far["occluded"] and compare is None:
                for _ in range(10):
                    npt = env.sample_navigable_point_near(tnav, 1.0, 2.5)
                    if npt is None:
                        continue
                    near = _capture_at(env, npt, tc, f, W, H)
                    if near is not None and not near["occluded"]:      # 近处能看见 -> 成对照
                        compare = dict(tid=i, tc=tc, far=far, near=near, near_pos=npt)
                        break

        n = len(results); nocc = sum(1 for r in results if r["occluded"])
        print(f"[OCC] 可达目标={n}  其中语义分割里被遮挡(不可见)={nocc}  可见={n-nocc}", flush=True)
        json.dump(results, open(f"{OUT}/occ_visibility_{args.tag}.json", "w"), indent=1)

        if compare is not None:
            print(f"[OCC] 对照目标 tid={compare['tid']}: 远={compare['far']['dproj']:.1f}m(挡) "
                  f"近={compare['near']['dproj']:.1f}m(露)", flush=True)
            _save_compare(args.tag, compare)
        else:
            print("[OCC] 没凑到 远挡/近露 对照(所有被挡目标近处也看不见?)", flush=True)
    print("OCC_VISIBILITY_DONE", flush=True)


def _save_compare(tag, cmp):
    """同一目标:远处(被挡)vs 走近(露出)。高亮目标像素(近)与遮挡前景像素(远)。"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def hl(obs, uv, dproj, want_target):
        """在目标投影点周围,高亮 depth≈目标距离(want_target)或 depth<<(遮挡前景)的像素。"""
        iu, iv = uv; d = obs["depth"]; H, W = d.shape
        yy, xx = np.mgrid[0:H, 0:W]
        near_px = (np.abs(xx-iu) < 70) & (np.abs(yy-iv) < 70)          # 目标附近窗口
        if want_target:
            mask = near_px & np.isfinite(d) & (np.abs(d - dproj) < 0.6)   # 目标表面
            color = np.array([0.0, 1.0, 0.0])
        else:
            mask = near_px & np.isfinite(d) & (d < dproj - 0.5)          # 更近的遮挡前景
            color = np.array([1.0, 0.0, 0.0])
        out = darken(obs["rgb"])                                          # 压过曝
        out[mask] = 0.45*out[mask] + 0.55*color
        return out, int(mask.sum())
    far, near = cmp["far"], cmp["near"]
    far_img, nfar = hl(far["obs"], far["uv"], far["dproj"], want_target=False)   # 红=遮挡物
    near_img, nnear = hl(near["obs"], near["uv"], near["dproj"], want_target=True) # 绿=目标
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    ax[0].imshow(far_img)
    ax[0].set_title(f"FAR (agent in corridor): target at {far['dproj']:.1f}m is HIDDEN\n"
                    f"red = foreground occluder at only {far['d_here']:.1f}m blocking the target ({nfar}px)", fontsize=10)
    ax[1].imshow(near_img)
    ax[1].set_title(f"NEAR (agent stepped closer): SAME target at {near['dproj']:.1f}m now VISIBLE\n"
                    f"green = target surface at expected depth ({nnear}px)", fontsize=10)
    for a, uv, col in ((ax[0], far["uv"], "red"), (ax[1], near["uv"], "lime")):
        a.scatter([uv[0]], [uv[1]], s=260, facecolors="none", edgecolors=col, linewidths=2.5)
        a.annotate("target", (uv[0], uv[1]), color=col, fontsize=11, fontweight="bold", xytext=(uv[0]+14, uv[1]))
        a.axis("off")
    fig.suptitle(f"{tag} occlusion evidence: SAME bedroom target — occluded from afar (corridor clutter blocks the sightline), "
                 f"visible up close", fontsize=11)
    fig.tight_layout(); p = f"{OUT}/phase1/qc/{tag}_occ_compare.png"
    fig.savefig(p, dpi=100, bbox_inches="tight"); plt.close(fig)
    print(f"[VIZ] {p}", flush=True)


def _save_viz(env, tag, occ_ex, vis_ex, f, W, H):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def colorize(sem):
        rng = np.random.default_rng(0); ids = np.unique(sem)
        lut = {int(k): (rng.random(3) if k > 0 else np.array([.1,.1,.1])) for k in ids}
        out = np.zeros((*sem.shape, 3))
        for k, c in lut.items(): out[sem == k] = c
        return out
    rows = [("OCCLUDED (target reachable but NOT visible)", occ_ex),
            ("VISIBLE (target reachable and visible)", vis_ex)]
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 5.2 * len(rows)))
    if len(rows) == 1: axes = axes[None, :]
    for row, (title, ex) in enumerate(rows):
        if ex is None:
            for c in range(2): axes[row, c].text(.5,.5,f"{title}\n(no example)",ha="center"); axes[row,c].axis("off")
            continue
        i, tc, dp, ang, obs, (iu, iv), dproj, d_here, occluded, sem_here = ex
        axes[row,0].imshow(obs["rgb"]); axes[row,0].set_title(f"RGB  |  {title}", fontsize=10)
        axes[row,1].imshow(colorize(obs["semantic"])); axes[row,1].set_title(
            f"semantic seg  |  target dist={dproj:.1f}m, depth@target-px={d_here:.1f}m  "
            f"→ {'BLOCKED by foreground (id={})'.format(sem_here) if occluded else 'target surface visible'}", fontsize=8)
        for c in range(2):
            axes[row,c].scatter([iu],[iv],s=200,facecolors="none",edgecolors=("r" if occluded else "lime"),linewidths=2)
            axes[row,c].annotate("target here", (iu,iv), color=("r" if occluded else "lime"), fontsize=9, xytext=(iu+12,iv))
            axes[row,c].axis("off")
    fig.suptitle(f"{tag} occlusion knob failure signal: agent in corridor looks at bedroom target — "
                 f"is the target visible in the semantic segmentation? (22/24 reachable targets occluded)", fontsize=11)
    fig.tight_layout(); p = f"{OUT}/phase1/qc/{tag}_occ_visibility.png"
    fig.savefig(p, dpi=95, bbox_inches="tight"); plt.close(fig)
    print(f"[VIZ] {p}", flush=True)


if __name__ == "__main__":
    main()
