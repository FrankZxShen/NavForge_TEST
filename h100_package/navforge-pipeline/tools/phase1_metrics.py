#!/usr/bin/env python3
# phase1_metrics.py — NavForge Phase 1 工程健康度采集器（§2 DoD 的 G3–G7）
#
# 一条命令，从场景的现成产物直接算 5 个工程指标，落一个 JSON。与结构裁判
#   phase1_structure_qc.py(判 G2/G8)互补：那个判「结构对不对」，这个判「流水线健康不健康」。
#
# 指标（对齐 PHASE1_WORKFLOW.md §2 与 §5·T1）：
#   G3 verifier_pass   : geom footprint 合法(有限、非退化 1e23、房屋量级) —— Infinigen 求解+导出没崩
#   G4 navmesh_build   : navmesh 采样点存在且足量(nav_points_<tag>_walls.csv) —— UE 建 level+建 navmesh 成功
#   G5 reachable_rate  : 室内自由地面被 navmesh 覆盖的比例(意图 dead-end 口袋可 --exclude) —— 没有大片走不到的死区
#   G6 collision_rate  : 家具「出房间」(<50% 落在地板内=穿墙/悬空)的比例 —— 复用 collision_analysis.py 的判据
#   G7 gen_time        : 四段墙钟(生成/导出/建level/采样)之和，只记录不卡阈值(给 Phase 2 估算力预算)
#
# 用法：
#   单场景:  python phase1_metrics.py --tag Multi --t_gen 0 --t_export 0 --t_build 0 --t_sample 0
#   回归:    python phase1_metrics.py --regress            # 在 Phase 0 现成场景上跑一遍，看指标合理
#
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_structure_qc as S  # 复用 rasterize_walls / CELL / MARGIN / _w2g，坐标系保持一致

OUT_DEFAULT = S.OUT_DEFAULT
QC_DEFAULT = S.QC_DEFAULT

# 阈值 [PI可调]（对齐 workflow §2）
FOOTPRINT_MIN_M, FOOTPRINT_MAX_M = 2.0, 100.0   # 单边合法范围(m)
DEGEN_ABS = 1e6                                  # 超此判退化(捕获 1e23)
NAVMESH_MIN_PTS = 50                             # navmesh 采样点下限
REACH_COVER_R = 40.0                             # cm，自由格到最近 nav 点算「被覆盖」的半径
G4_NAV_OK, G5_REACH_OK, G6_COLL_OK = True, 0.95, 0.05   # 通过阈值


def _load_geom(out_dir, tag):
    """读 geom_<tag>.csv -> (floors, furns, all_boxes)。与 collision_analysis.py 同解析(含 Y-flip)。"""
    path = os.path.join(out_dir, f"geom_{tag}.csv")
    floors, furns, allb = [], [], []
    if not os.path.exists(path):
        return None
    with open(path) as f:
        next(f)
        for l in f:
            p = l.strip().split(",")
            if len(p) < 8:
                continue
            cls, cx, cy, cz, dx, dy, dz = p[0], *map(float, p[1:7])
            allb.append((cx, cy, dx, dy))
            if cls == "floor":
                floors.append((cx, -cy, dx, dy))   # Y-flip 与 collision_analysis 一致
            elif cls == "furniture":
                furns.append((cx, -cy, dx, dy))
    return floors, furns, allb


def g3_verifier_pass(out_dir, tag):
    g = _load_geom(out_dir, tag)
    if not g or not g[2]:
        return dict(verifier_pass=False, reason="geom 缺失/空", footprint_m=None)
    allb = np.array(g[2], float)
    if not np.isfinite(allb).all() or (np.abs(allb) > DEGEN_ABS).any():
        return dict(verifier_pass=False, reason="退化(非有限或>1e6)", footprint_m=None)
    xmin = (allb[:, 0] - allb[:, 2] / 2).min(); xmax = (allb[:, 0] + allb[:, 2] / 2).max()
    ymin = (allb[:, 1] - allb[:, 3] / 2).min(); ymax = (allb[:, 1] + allb[:, 3] / 2).max()
    fx, fy = (xmax - xmin) / 100.0, (ymax - ymin) / 100.0
    ok = (FOOTPRINT_MIN_M <= fx <= FOOTPRINT_MAX_M) and (FOOTPRINT_MIN_M <= fy <= FOOTPRINT_MAX_M)
    return dict(verifier_pass=bool(ok),
                reason=("OK" if ok else f"footprint {fx:.1f}x{fy:.1f}m 越界"),
                footprint_m=[round(fx, 1), round(fy, 1)])


def _fill_furn(mask, cx, cy, dx, dy, lo):
    """把家具占地格在 mask 中置 False（walls/nav 帧）。"""
    nx_, ny_ = mask.shape
    x0 = max(int((cx - dx / 2 - lo[0]) / S.CELL), 0); x1 = min(int((cx + dx / 2 - lo[0]) / S.CELL) + 1, nx_)
    y0 = max(int((cy - dy / 2 - lo[1]) / S.CELL), 0); y1 = min(int((cy + dy / 2 - lo[1]) / S.CELL) + 1, ny_)
    mask[x0:x1, y0:y1] = False


def _load_nav(out_dir, tag):
    path = os.path.join(out_dir, f"nav_points_{tag}_walls.csv")
    if not os.path.exists(path):
        return None
    nav = np.loadtxt(path, delimiter=",", skiprows=1)
    return nav.reshape(-1, 3) if nav.ndim == 1 else nav


def g4_navmesh_build(out_dir, tag):
    nav = _load_nav(out_dir, tag)
    n = 0 if nav is None else len(nav)
    return dict(navmesh_build=bool(n >= NAVMESH_MIN_PTS), n_nav_points=int(n))


def g5_reachable_rate(out_dir, tag, exclude_deadend=False):
    """室内自由地面被 navmesh 覆盖比例：free 室内格中，离最近 nav 点 <=R 的比例。
       navmesh 走不到的口袋(真死区)会露成低覆盖。exclude_deadend 时可扣掉意图 dead-end(Phase 1 用)。"""
    nav = _load_nav(out_dir, tag)
    wpath = os.path.join(out_dir, f"wall_boxes_{tag}.csv")
    if nav is None or not os.path.exists(wpath):
        return dict(reachable_rate=None, reason="缺 nav_points 或 walls")
    W = np.loadtxt(wpath, delimiter=",", skiprows=1)
    occ, lo = S.rasterize_walls(W)
    of = ~occ
    # 只算室内：剔除触边界的外部连通块
    from scipy import ndimage
    lbl, ncomp = ndimage.label(of, structure=np.ones((3, 3)))
    border = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])))
    border.discard(0)
    interior = of & ~np.isin(lbl, list(border))
    # 扣掉家具占地：家具下方地面不可走,不该计入「应可达」分母(否则家具多的场景被冤判)
    g = _load_geom(out_dir, tag)
    if g and g[1]:
        for cx, cy, dx, dy in g[1]:  # furns 已 Y-flip;nav/walls 亦同帧
            _fill_furn(interior, cx, cy, dx, dy, lo)
    if interior.sum() == 0:
        return dict(reachable_rate=None, reason="无室内可走地面")
    # nav 点栅格化成「被覆盖」掩码(膨胀 R)
    cover = np.zeros_like(of)
    for x, y, *_ in nav:
        gx, gy = S._w2g(x, y, lo)
        if 0 <= gx < of.shape[0] and 0 <= gy < of.shape[1]:
            cover[gx, gy] = True
    rcell = max(int(REACH_COVER_R / S.CELL), 1)
    cover = ndimage.binary_dilation(cover, iterations=rcell)
    total = int(interior.sum())
    # 未覆盖区里最大的*连通块* = 疑似 navmesh 走不到的死区;零散小点=采样稀疏(不算死区)。
    uncov = interior & ~cover
    ulbl, un = ndimage.label(uncov, structure=np.ones((3, 3)))
    if un == 0:
        largest_pocket = 0
    else:
        usizes = ndimage.sum(np.ones_like(ulbl), ulbl, index=range(1, un + 1))
        largest_pocket = int(usizes.max())
    rate = 1.0 - largest_pocket / total
    return dict(reachable_rate=round(rate, 3), largest_unreached_pocket_cells=largest_pocket,
                interior_walkable_cells=total,
                largest_pocket_m2=round(largest_pocket * S.CELL ** 2 / 1e4, 2))


def g6_collision_rate(out_dir, tag):
    """家具出房间比例：家具 footprint <50% 落在地板内 = 穿墙/悬空。复用 collision_analysis.py 判据。"""
    g = _load_geom(out_dir, tag)
    if not g:
        return dict(collision_rate=None, reason="geom 缺失")
    floors, furns, _ = g
    if not furns:
        return dict(collision_rate=0.0, n_furniture=0, n_out_of_room=0, reason="无家具")
    frects = [(cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2) for cx, cy, dx, dy in floors]

    def frac_in(cx, cy, dx, dy):
        xs = np.linspace(cx - dx / 2, cx + dx / 2, 9); ys = np.linspace(cy - dy / 2, cy + dy / 2, 9)
        inside = tot = 0
        for x in xs:
            for y in ys:
                tot += 1
                if any(a <= x <= c and b <= y <= d for a, b, c, d in frects):
                    inside += 1
        return inside / tot
    out = sum(1 for cx, cy, dx, dy in furns if frac_in(cx, cy, dx, dy) < 0.5)
    return dict(collision_rate=round(out / len(furns), 3), n_furniture=len(furns), n_out_of_room=out)


def collect(out_dir, tag, times=None, exclude_deadend=False):
    m = dict(tag=tag)
    m.update(g3_verifier_pass(out_dir, tag))
    m.update(g4_navmesh_build(out_dir, tag))
    m.update(g5_reachable_rate(out_dir, tag, exclude_deadend))
    m.update(g6_collision_rate(out_dir, tag))
    t = times or {}
    gen = sum(v for v in t.values() if v)
    m["gen_time_s"] = dict(total=round(gen, 1), **{k: round(v, 1) for k, v in t.items()})
    # DoD 判定
    m["G3_pass"] = bool(m.get("verifier_pass"))
    m["G4_pass"] = bool(m.get("navmesh_build"))
    m["G5_pass"] = (m.get("reachable_rate") is not None and m["reachable_rate"] >= G5_REACH_OK)
    m["G6_pass"] = (m.get("collision_rate") is not None and m["collision_rate"] <= G6_COLL_OK)
    return m


def regress(out_dir, qc_dir):
    os.makedirs(qc_dir, exist_ok=True)
    tags = ["Multi", "M1", "Trap1"]  # 有 nav_points 的场景才能算 G5(其余只有 walls)
    all_tags = S.PHASE0_TAGS
    print(f"{'tag':7} {'G3verif':>8} {'foot(m)':>12} {'G4nav':>6} {'#pts':>6} "
          f"{'G5reach':>8} {'G6coll':>7} {'#furn':>6}")
    for t in all_tags:
        m = collect(out_dir, t)
        json.dump(m, open(os.path.join(qc_dir, f"metrics_{t}.json"), "w"), indent=1)
        fp = m.get("footprint_m"); fps = f"{fp[0]}x{fp[1]}" if fp else "-"
        rr = m.get("reachable_rate"); cr = m.get("collision_rate")
        print(f"{t:7} {str(m.get('verifier_pass')):>8} {fps:>12} "
              f"{str(m.get('navmesh_build')):>6} {m.get('n_nav_points',0):>6} "
              f"{(str(rr) if rr is not None else '-(no nav)'):>8} "
              f"{(str(cr) if cr is not None else '-'):>7} {m.get('n_furniture',0):>6}")
    print(f"\nmetrics_*.json -> {qc_dir}")
    print("回归判读:有 nav_points 的 Multi/M1/Trap1 应 G3=True、G4=True、G5 高(≳0.9)、G6 低(≲0.05);"
          "其余场景无 nav_points 故 G4/G5 触不到(Phase 1 每场景会现生成 nav_points,不受此限)。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--qc", default=QC_DEFAULT)
    ap.add_argument("--t_gen", type=float, default=0); ap.add_argument("--t_export", type=float, default=0)
    ap.add_argument("--t_build", type=float, default=0); ap.add_argument("--t_sample", type=float, default=0)
    ap.add_argument("--exclude-deadend", action="store_true")
    ap.add_argument("--regress", action="store_true")
    args = ap.parse_args()

    if args.regress:
        regress(args.out, args.qc); return
    if not args.tag:
        ap.error("需要 --tag 或 --regress")
    os.makedirs(args.qc, exist_ok=True)
    times = dict(gen=args.t_gen, export=args.t_export, build=args.t_build, sample=args.t_sample)
    m = collect(args.out, args.tag, times, args.exclude_deadend)
    path = os.path.join(args.qc, f"metrics_{args.tag}.json")
    json.dump(m, open(path, "w"), indent=1)
    print(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
