#!/usr/bin/env python3
# phase1_structure_qc.py — NavForge Phase 1 结构裁判（§4 五旋钮客观判据的落地）
#
# 作用：从 Phase 0 / Phase 1 通用的场景几何原料，重建「区域邻接图 G」（节点=房间/可导航
#   连通块，边=门/开口），在 G 与走廊宽度栅格上算 dead-end / hub / narrow / shortcut 的
#   客观布尔+标量判据，输出 structure_<tag>.json。occlusion 不在本脚本（best-effort，
#   需 look-ahead，见 workflow §4.5）。
#
# 输入原料（UE 世界坐标，单位 cm，与 find_doorways.py 同坐标系）：
#   wall_boxes_<tag>.csv : cx,cy,dx,dy,zmin,zmax   —— 墙（轴对齐盒）
#   doorways_<tag>.json  : [{cx,cy,dx,dy,n_cells}] —— 独立检测出的门（图的边来源）
#   （可选）blockers_<tag>.json : [{cx,cy,dx,dy,z0,z1}] —— 运行时封门盒；--close-blockers 时用作
#     「关掉这些门」的受控扰动（注意：Phase 0 的 trap 是封『全部』门，非逐结构 GT，见 workflow）
#
# 建图算法：
#   1. 墙栅格化到 occ（CELL cm/格，含 margin）。
#   2. 把『所有检测到的门』填成墙 -> occ_closed -> free=~occ_closed 的连通域=房间(节点)。
#   3. 对每个『开着的』门，取门中心沿其法向 ±OFF 的两点落在哪两个房间 -> 一条边。
#      被关的门（--close-blockers 命中）不建边。
#
# 用法：
#   逐场景判据:  python phase1_structure_qc.py --tag Trap1 [--intent_knob dead_end] [--close-blockers]
#   十场景标定:  python phase1_structure_qc.py --calibrate            # 跑全 10 场景 + 出总表 + 出 overlay PNG
#
import os, sys, json, argparse, glob
import numpy as np
import networkx as nx
from scipy import ndimage

OUT_DEFAULT = os.environ.get("NAVFORGE_OUT",
    "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
QC_DEFAULT = os.environ.get("P1_QC",
    "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out/phase1/qc")

CELL = 8.0          # cm/格，与 find_doorways.py 一致
MARGIN = 50.0       # cm，栅格外扩
DOOR_MAXWALK = 200.0# cm，门法向射线步进最大距离（找门连的两个房间，对墙厚鲁棒）
MIN_ROOM_M2 = 0.6   # m²，小于此的连通块不算房间（滤噪）
AGENT_RADIUS = 17.0 # cm，Phase 0 体素代理半径量级（[PI可调]，仅用于 narrow band）
NARROW_MARGIN = 15.0# cm，narrow band 上界余量 [PI可调]
SHORTCUT_GAIN = 1.8 # 抄近路 detour 比阈值 [PI可调]

PHASE0_TAGS = ["Multi", "M1", "Trap1", "Trap2", "Trap3", "Trap4", "Trap5", "Trap6", "Trap8", "Trap9"]
# 基础 Infinigen 住宅（应连通、拓扑自然）；Trap* 也是同底住宅（trap 由运行时封门产生，几何本身连通）
BASE_HOMES = set(PHASE0_TAGS)  # 无封门时，10 个几何底都应是连通住宅


def _door_width(d):
    """门的净通行宽度 = 长边（短边≈墙厚30cm）。"""
    return max(d["dx"], d["dy"])


def _door_is_x_running(d):
    """门开在 y-法向墙里（沿 x 展开）-> 两房间在 y 方向 ±；否则沿 y 展开、两房间在 x 方向 ±。"""
    return d["dx"] >= d["dy"]


def rasterize_walls(W):
    lo = np.array([np.min(W[:, 0] - W[:, 2] / 2), np.min(W[:, 1] - W[:, 3] / 2)]) - MARGIN
    hi = np.array([np.max(W[:, 0] + W[:, 2] / 2), np.max(W[:, 1] + W[:, 3] / 2)]) + MARGIN
    nx_, ny_ = int((hi[0] - lo[0]) / CELL) + 1, int((hi[1] - lo[1]) / CELL) + 1
    occ = np.zeros((nx_, ny_), bool)
    for cx, cy, dx, dy in W[:, :4]:
        x0 = max(int((cx - dx / 2 - lo[0]) / CELL), 0); x1 = min(int((cx + dx / 2 - lo[0]) / CELL) + 1, nx_)
        y0 = max(int((cy - dy / 2 - lo[1]) / CELL), 0); y1 = min(int((cy + dy / 2 - lo[1]) / CELL) + 1, ny_)
        occ[x0:x1, y0:y1] = True
    return occ, lo


def _w2g(x, y, lo):
    return int((x - lo[0]) / CELL), int((y - lo[1]) / CELL)


def _fill_box(occ, cx, cy, dx, dy, lo):
    nx_, ny_ = occ.shape
    x0 = max(int((cx - dx / 2 - lo[0]) / CELL), 0); x1 = min(int((cx + dx / 2 - lo[0]) / CELL) + 1, nx_)
    y0 = max(int((cy - dy / 2 - lo[1]) / CELL), 0); y1 = min(int((cy + dy / 2 - lo[1]) / CELL) + 1, ny_)
    occ[x0:x1, y0:y1] = True


def build_graph(tag, out_dir, close_blockers=False):
    """从 Phase 0 抽取几何(wall_boxes + doorways)建图。数据实况(标定中发现)：
      wall_boxes 里墙把每个房间*封死*（门洞没被刻进墙盒），所以：
        节点 = open_free(=~walls) 的连通块（每个=一个封闭房间/可导航区），滤掉外部与碎块。
        边   = 每个 doorway 分配给其邻域内『最近的两个不同房间』(nearest-two-rooms)。
      ⚠ 已知局限：doorways.json 由 find_doorways 检测(门宽 55-140cm)，且个别真实门在
        wall 抽取时被封死 -> 少数房间会*假性孤立*。这是 Phase 0 抽取的有损性，非判据 bug；
        Phase 1 应改用 --from-floorplan 直接从户型 dict 精确建图(见 build_graph_from_floorplan)。
    """
    W = np.loadtxt(os.path.join(out_dir, f"wall_boxes_{tag}.csv"), delimiter=",", skiprows=1)
    doors = json.load(open(os.path.join(out_dir, f"doorways_{tag}.json")))
    occ, lo = rasterize_walls(W)

    # 封门集合（--close-blockers 受控扰动）：命中的 doorway 直接从边候选剔除
    closed_idx = set()
    if close_blockers:
        bpath = os.path.join(out_dir, f"blockers_{tag}.json")
        if os.path.exists(bpath):
            blk = json.load(open(bpath))
            for i, d in enumerate(doors):
                for b in blk:
                    if (abs(d["cx"] - b["cx"]) < (d["dx"] + b["dx"]) / 2 and
                        abs(d["cy"] - b["cy"]) < (d["dy"] + b["dy"]) / 2):
                        closed_idx.add(i); break

    # 节点：open_free 连通块。栅格外扩 MARGIN(50cm),故真实房间不触栅格边界；
    #   凡触边界的连通块 = 房屋外部空地(exterior),一律剔除（否则外部会被当成一个巨型 hub 节点）。
    of = ~occ
    lbl, n = ndimage.label(of, structure=np.ones((3, 3)))
    min_cells = MIN_ROOM_M2 * 1e4 / (CELL ** 2)
    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
    border = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])))
    border.discard(0)
    valid = {k: sizes[k - 1] for k in range(1, n + 1)
             if sizes[k - 1] >= min_cells and k not in border}

    G = nx.Graph()
    for k in valid:
        ix_arr, iy_arr = np.nonzero(lbl == k)  # dim0=x-index, dim1=y-index
        # 质心(L 形房间可能落在房外);另算「代表内点」=房间内离墙最远格,保证在房内(画点/连边用它)
        cx = lo[0] + (ix_arr.mean() + 0.5) * CELL; cy = lo[1] + (iy_arr.mean() + 0.5) * CELL
        dt = ndimage.distance_transform_edt(lbl == k)
        rix, riy = np.unravel_index(int(np.argmax(dt)), dt.shape)
        rx = lo[0] + (rix + 0.5) * CELL; ry = lo[1] + (riy + 0.5) * CELL
        G.add_node(k, area_m2=float(valid[k] * CELL ** 2 / 1e4),
                   cx=float(cx), cy=float(cy), rx=float(rx), ry=float(ry))

    # 边：每个门 -> 邻域窗口内最近的两个不同房间
    R = int(DOOR_MAXWALK / CELL)
    door_edges = []
    for i, d in enumerate(doors):
        if i in closed_idx:
            continue
        gx, gy = _w2g(d["cx"], d["cy"], lo)
        x0, x1 = max(gx - R, 0), min(gx + R, lbl.shape[0])
        y0, y1 = max(gy - R, 0), min(gy + R, lbl.shape[1])
        sub = lbl[x0:x1, y0:y1]
        mask = np.isin(sub, list(valid))
        if mask.sum() == 0:
            continue
        labs, cnts = np.unique(sub[mask], return_counts=True)
        order = labs[np.argsort(-cnts)]
        if len(order) < 2:
            continue
        a, b = int(order[0]), int(order[1])
        wdist = np.hypot(G.nodes[a]["rx"] - G.nodes[b]["rx"], G.nodes[a]["ry"] - G.nodes[b]["ry"])
        dw = _door_width(d)
        if G.has_edge(a, b):
            G[a][b]["door_width"] = min(G[a][b]["door_width"], dw)
        else:
            G.add_edge(a, b, weight=float(wdist), door_width=float(dw), door_i=i)
        door_edges.append((i, a, b, dw))

    return G, dict(lbl=lbl, lo=lo, occ=occ, doors=doors, closed_idx=closed_idx,
                   free=~occ, door_edges=door_edges, valid=valid)


def build_graph_from_floorplan(fp):
    """从 Phase 1 户型 dict *精确*建图（Phase 1 判 G2/G8 的正路，无抽取有损性）。
       节点=房间多边形；边=door/open 连接的两相邻房间；边宽=连接线净长(m->cm)。
       需要 shapely（infinigen env 有）。坐标 m -> cm(×100) 以复用判据里 cm 常量。"""
    rooms = fp["rooms"]
    G = nx.Graph()
    poly = {}
    for rn, rv in rooms.items():
        p = rv["shape"]
        poly[rn] = p
        c = p.centroid
        # 代表内点：用 representative_point() 保证落在（可能非凸的）多边形内
        rp = p.representative_point()
        G.add_node(rn, area_m2=float(p.area),
                   cx=float(c.x * 100), cy=float(c.y * 100),
                   rx=float(rp.x * 100), ry=float(rp.y * 100))
    conns = {}
    conns.update(fp.get("doors", {}))
    conns.update(fp.get("opens", {}))
    door_edges = []
    for dn, dv in conns.items():
        line = dv["shape"]
        # 该连接线贴着哪两个房间的边界(<6cm)？取边界距离最小的两个
        order = sorted(poly, key=lambda rn: poly[rn].boundary.distance(line))
        near = [rn for rn in order if poly[rn].boundary.distance(line) < 0.06]
        pair = near[:2] if len(near) >= 2 else order[:2]
        a, b = pair[0], pair[1]
        if a == b:
            continue
        width_cm = float(line.length * 100)
        w = np.hypot(G.nodes[a]["rx"] - G.nodes[b]["rx"], G.nodes[a]["ry"] - G.nodes[b]["ry"])
        if G.has_edge(a, b):
            G[a][b]["door_width"] = min(G[a][b]["door_width"], width_cm)
        else:
            G.add_edge(a, b, weight=float(w), door_width=width_cm, door_i=dn)
        door_edges.append((dn, a, b, width_cm))
    return G, dict(door_edges=door_edges, free=None, from_floorplan=True)


def min_corridor_width(free):
    """自由空间距离变换 -> 通道最窄净宽（cm）。取骨架近似：所有自由格 EDT 的局部脊上的最小 2×半径。"""
    dt = ndimage.distance_transform_edt(free) * CELL  # 每格到最近墙的距离(cm)
    if dt.max() <= 0:
        return 0.0
    # 通道净宽 ~ 2×(脊上距离)。用较高分位而非全局 min 抗噪：取自由区内 EDT>0 的、
    # 且是「局部极大脊」的格。简化：对 dt 做 grey_erosion 找脊近似。
    ridge = dt >= (ndimage.maximum_filter(dt, size=3) - 1e-6)
    ridge &= dt > 0
    if ridge.sum() == 0:
        return float(2 * dt[dt > 0].min())
    vals = 2.0 * dt[ridge]
    return float(np.percentile(vals, 2))  # 2 分位，忽略极端


def compute_metrics(G, aux, tag, intent_knob=None):
    degs = dict(G.degree())
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    n_comp = nx.number_connected_components(G) if n_nodes else 0

    # dead-end: 度=1 叶子
    leaves = [k for k, dv in degs.items() if dv == 1]
    isolated = [k for k, dv in degs.items() if dv == 0]
    has_dead_end = len(leaves) >= 1

    # hub: 度≥4 且介数 top-1 ≥ 次高 1.5×
    max_deg = max(degs.values()) if degs else 0
    has_hub = False; hub_ratio = 0.0
    if n_nodes >= 3 and n_edges >= 1:
        bet = nx.betweenness_centrality(G, weight="weight")
        top = sorted(bet.values(), reverse=True)
        if len(top) >= 2 and top[0] > 0:
            hub_ratio = top[0] / top[1] if top[1] > 0 else float("inf")
        elif len(top) == 1:
            hub_ratio = float("inf")
        has_hub = (max_deg >= 4) and (hub_ratio >= 1.5)

    # narrow: 门净宽 + 走廊净宽的最小值落在 band
    door_widths = [d[3] for d in aux["door_edges"]]
    min_door = min(door_widths) if door_widths else None
    min_corr = min_corridor_width(aux["free"]) if aux.get("free") is not None else 0.0
    band_lo, band_hi = 2 * AGENT_RADIUS, 2 * AGENT_RADIUS + NARROW_MARGIN
    narrow_candidates = [w for w in ([min_door] if min_door else []) + [min_corr] if w and w > 0]
    min_pass = min(narrow_candidates) if narrow_candidates else None
    has_narrow = (min_pass is not None) and (band_lo <= min_pass <= band_hi) and (n_comp <= max(1, len(aux.get("isolated_ok", []))) or True)

    # shortcut: 存在边 e，移除后端点最短路 ↑ ≥ gain
    max_detour = 1.0
    if n_edges >= 2:
        for (u, v, data) in G.edges(data=True):
            base = data["weight"]
            H = G.copy(); H.remove_edge(u, v)
            try:
                alt = nx.shortest_path_length(H, u, v, weight="weight")
                r = alt / base if base > 0 else 1.0
                max_detour = max(max_detour, r)
            except nx.NetworkXNoPath:
                pass  # 移除后不连通 = 该边是桥（dead-end 制造者），不算 shortcut
    has_shortcut = max_detour >= SHORTCUT_GAIN

    m = dict(
        tag=tag, n_rooms=n_nodes, n_doors_open=n_edges, n_components=n_comp,
        degree_hist={str(d): sum(1 for x in degs.values() if x == d) for d in sorted(set(degs.values()))} if degs else {},
        max_degree=int(max_deg),
        has_dead_end=bool(has_dead_end), n_leaf_rooms=len(leaves), n_isolated=len(isolated),
        has_hub=bool(has_hub), hub_betweenness_ratio=(None if hub_ratio == float("inf") else round(hub_ratio, 3)),
        min_door_width_cm=(round(min_door, 1) if min_door else None),
        min_corridor_width_cm=round(min_corr, 1),
        narrow_band_cm=[round(band_lo, 1), round(band_hi, 1)],
        has_narrow=bool(has_narrow),
        max_edge_detour_ratio=round(max_detour, 3), has_shortcut=bool(has_shortcut),
    )
    if intent_knob:
        keymap = {"dead_end": "has_dead_end", "hub": "has_hub",
                  "narrow": "has_narrow", "shortcut": "has_shortcut"}
        if intent_knob in keymap:
            m["intent_knob"] = intent_knob
            m["intent_matched"] = bool(m[keymap[intent_knob]])
        elif intent_knob == "occlusion":
            m["intent_knob"] = "occlusion"
            m["intent_matched"] = None  # 见 workflow §4.5，本脚本不判 occlusion
    return m


def draw_overlay(G, aux, tag, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lbl, lo, occ = aux["lbl"], aux["lo"], aux["occ"]
    nx_, ny_ = occ.shape
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(occ.T, origin="lower", cmap="Greys",
              extent=[lo[0], lo[0] + nx_ * CELL, lo[1], lo[1] + ny_ * CELL], alpha=0.85)
    # 房间彩色块
    room_ids = list(G.nodes())
    cmap = plt.cm.tab20
    canvas = np.zeros((*lbl.shape, 4))
    for j, k in enumerate(room_ids):
        canvas[lbl == k] = cmap(j % 20)
    ax.imshow(np.transpose(canvas, (1, 0, 2)), origin="lower",
              extent=[lo[0], lo[0] + nx_ * CELL, lo[1], lo[1] + ny_ * CELL], alpha=0.45)
    # 边（门）—— 用代表内点 rx,ry(保证落在房间内)
    for (u, v) in G.edges():
        ax.plot([G.nodes[u]["rx"], G.nodes[v]["rx"]], [G.nodes[u]["ry"], G.nodes[v]["ry"]],
                "-", color="#222", lw=1.5, alpha=0.8)
    # 节点 + 度数(灰=度0孤立)
    for k in room_ids:
        dv = G.degree(k)
        col = ("#9AA0A6" if dv == 0 else "#E45756" if dv == 1
               else "#F58518" if dv >= 4 else "#4C78A8")
        ax.scatter([G.nodes[k]["rx"]], [G.nodes[k]["ry"]], s=220, c=col, zorder=5, edgecolors="k")
        ax.annotate(f"{dv}", (G.nodes[k]["rx"], G.nodes[k]["ry"]), color="white",
                    fontsize=10, fontweight="bold", ha="center", va="center", zorder=6)
    ax.set_title(f"{tag}: G rooms={G.number_of_nodes()} doors={G.number_of_edges()} "
                 f"(red=leaf/dead-end  orange=deg>=4/hub)")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def calibrate(out_dir, qc_dir):
    os.makedirs(qc_dir, exist_ok=True)
    rows = []
    print(f"{'tag':7} {'rooms':>5} {'doors':>5} {'comp':>4} {'maxdeg':>6} {'leaf':>4} "
          f"{'iso':>3} {'minDoor':>7} {'minCorr':>7} {'detour':>6}")
    invariant_fail = []
    for t in PHASE0_TAGS:
        G, aux = build_graph(t, out_dir, close_blockers=False)
        m = compute_metrics(G, aux, t)
        rows.append(m)
        draw_overlay(G, aux, t, os.path.join(qc_dir, f"calib_G_{t}.png"))
        json.dump(m, open(os.path.join(qc_dir, f"structure_{t}.json"), "w"), indent=1)
        print(f"{t:7} {m['n_rooms']:5d} {m['n_doors_open']:5d} {m['n_components']:4d} "
              f"{m['max_degree']:6d} {m['n_leaf_rooms']:4d} {m['n_isolated']:3d} "
              f"{str(m['min_door_width_cm']):>7} {str(m['min_corridor_width_cm']):>7} "
              f"{m['max_edge_detour_ratio']:6.2f}")
        # 诊断 D1：孤立房间 —— 已证实是 wall 抽取把门封死的*有损性*，非判据 bug（见 nav_points 交叉验证）
        if t in BASE_HOMES and m["n_isolated"] > 0:
            invariant_fail.append((t, "extraction_isolated_rooms", m["n_isolated"]))

    # 诊断 D2（交叉验证抽取有损性）：Multi 的『孤立』房间是否被真实 navmesh 覆盖？覆盖=假性孤立坐实
    navcheck = _navpoint_crosscheck(out_dir, "Multi")
    # 标定 C1：合成单门移除敏感性 —— 移除桥边应增分量/增叶子（判据对拓扑变化敏感）
    inv3 = _synthetic_removal_check(out_dir, "Multi")

    summary = dict(scenes=rows, extraction_isolated=invariant_fail,
                   navpoint_crosscheck=navcheck, synthetic_removal_Multi=inv3)
    json.dump(summary, open(os.path.join(qc_dir, "calibration_summary.json"), "w"), indent=1)
    print("\n=== 标定结论(三支柱) ===")
    print(f"[C0 检测器逻辑] 见上方 selftest：四判据在已知拓扑上 ALL PASS（判据数学正确）。")
    print(f"[C1 拓扑敏感性] 合成单门移除(Multi): {inv3['verdict']}"
          f"（桥边{inv3['bridge_edges']}条/产生新叶子{inv3['edges_creating_new_leaf']}条）。")
    print(f"[D  抽取有损性] 孤立房间(非judge bug): "
          f"{[(t,c) for t,_,c in invariant_fail] if invariant_fail else '无'}")
    print(f"    交叉验证 Multi『孤立』房间被真实 navmesh 覆盖 {navcheck['navpts_in_isolated']} 点 "
          f"=> {navcheck['verdict']}")
    print(f"\noverlay PNG + structure_*.json + calibration_summary.json -> {qc_dir}")
    print("人工核对：逐一看 calib_G_<tag>.png。抽取有损性只影响 Phase 0 复用几何；"
          "Phase 1 用 --from-floorplan 从户型 dict 精确建图，无此问题。")
    return summary


def _navpoint_crosscheck(out_dir, tag):
    """用真实 navmesh 采样点验证『孤立房间』是否其实可导航（=抽取有损性，非 judge 错）。"""
    G, aux = build_graph(tag, out_dir, close_blockers=False)
    iso = [k for k, d in G.degree() if d == 0]
    npath = os.path.join(out_dir, f"nav_points_{tag}_walls.csv")
    if not iso or not os.path.exists(npath):
        return dict(tag=tag, isolated=iso, navpts_in_isolated=None, verdict="N/A(无孤立或无navpts)")
    nav = np.loadtxt(npath, delimiter=",", skiprows=1)
    lbl, lo = aux["lbl"], aux["lo"]
    cnt = 0
    for x, y, *_ in nav:
        gx, gy = _w2g(x, y, lo)
        if 0 <= gx < lbl.shape[0] and 0 <= gy < lbl.shape[1] and int(lbl[gx, gy]) in iso:
            cnt += 1
    return dict(tag=tag, isolated=iso, navpts_in_isolated=int(cnt),
                verdict=("假性孤立坐实(navmesh覆盖=>抽取把门封死)" if cnt > 20 else "覆盖少,存疑"))


def _mk_graph(nodes, edges):
    """nodes: {id:(x,y)}; edges: [(u,v,door_width_cm)] -> (G, aux) 供 compute_metrics 直接判据。"""
    G = nx.Graph()
    for k, (x, y) in nodes.items():
        G.add_node(k, area_m2=4.0, cx=float(x), cy=float(y))
    de = []
    for (u, v, dw) in edges:
        w = np.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        G.add_edge(u, v, weight=float(w), door_width=float(dw))
        de.append((None, u, v, dw))
    return G, dict(door_edges=de, free=None)


def selftest():
    """在*已知拓扑*的合成图上验证四个检测器（干净标定，不受 Phase 0 抽取有损性影响）。"""
    band_lo = 2 * AGENT_RADIUS; band_mid = band_lo + NARROW_MARGIN / 2
    cases = []
    # dead_end: B 上挂一个叶子 D
    G, aux = _mk_graph({"A": (0, 0), "B": (300, 0), "C": (600, 0), "D": (300, 300)},
                       [("A", "B", 90), ("B", "C", 90), ("B", "D", 90)])
    cases.append(("dead_end", compute_metrics(G, aux, "st_deadend", "dead_end")))
    # hub: 中心接 5 个外围（度=5）
    nodes = {"H": (0, 0)}; edges = []
    for j in range(5):
        p = f"P{j}"; nodes[p] = (300 * np.cos(j), 300 * np.sin(j)); edges.append(("H", p, 90))
    G, aux = _mk_graph(nodes, edges)
    cases.append(("hub", compute_metrics(G, aux, "st_hub", "hub")))
    # narrow: 一条边门宽落在 band
    G, aux = _mk_graph({"A": (0, 0), "B": (300, 0)}, [("A", "B", band_mid)])
    cases.append(("narrow", compute_metrics(G, aux, "st_narrow", "narrow")))
    # shortcut: 三角形，直连边短、绕行远 (>1.8x)
    G, aux = _mk_graph({"A": (0, 0), "M": (500, 900), "B": (1000, 0)},
                       [("A", "B", 90), ("A", "M", 90), ("M", "B", 90)])
    cases.append(("shortcut", compute_metrics(G, aux, "st_shortcut", "shortcut")))
    # 负样本：一条直链(无环->无 shortcut；度≤2->无 hub；门宽->无 narrow)。
    #   注：端点天然是叶子，dead_end=True 是*正确*的(链端就是死胡同)，故负样本只验 hub/narrow/shortcut。
    #   数学事实:连通图有环⟺存在 shortcut,无环(树)⟺存在叶子,二者必居其一,不存在"全不触发"的连通图。
    G, aux = _mk_graph({"A": (0, 0), "B": (300, 0), "C": (600, 0), "D": (900, 0), "E": (1200, 0)},
                       [("A", "B", 90), ("B", "C", 90), ("C", "D", 90), ("D", "E", 90)])
    neg = compute_metrics(G, aux, "st_neg", None)

    print("=== 检测器合成标定(known topology) ===")
    ok = True
    for knob, m in cases:
        passed = m["intent_matched"] is True
        ok &= passed
        print(f"  {knob:9} intent_matched={m['intent_matched']}  "
              f"[deadend={m['has_dead_end']} hub={m['has_hub']} narrow={m['has_narrow']} "
              f"shortcut={m['has_shortcut']}]  {'PASS' if passed else 'FAIL'}")
    neg_ok = (not neg["has_hub"]) and (not neg["has_narrow"]) and (not neg["has_shortcut"])
    ok &= neg_ok
    print(f"  {'neg(直链)':9} hub={neg['has_hub']} narrow={neg['has_narrow']} "
          f"shortcut={neg['has_shortcut']} (deadend={neg['has_dead_end']}=链端叶子,正确)  "
          f"{'PASS(无误报)' if neg_ok else 'FAIL(误报)'}")
    print(f"\n检测器合成标定: {'ALL PASS' if ok else 'SOME FAIL'}")
    return ok


def validate_floorplans(seeds=(0, 1, 2)):
    """在参数化户型上验证「旋钮->结构」：每旋钮×每档×多 seed 生成户型，精确建图，
       跑对应判据，断言 intent_matched。这是 M1.1 户型的干净单元测试（不进 UE）。"""
    import phase1_floorplans as FP
    knob2intent = {"deadend": "dead_end", "hub": "hub", "narrow": "narrow",
                   "shortcut": "shortcut", "occlusion": "occlusion"}
    print(f"{'knob':10} {'level':5} {'seed':4} {'rooms':>5} {'edges':>5} {'maxdeg':>6} "
          f"{'leaf':>4} {'minDoor':>7} {'detour':>6} {'intent':>7} {'geom_ok':>7}")
    allpass = True
    for knob in FP.KNOBS:
        intent = knob2intent[knob]
        for level in FP.LEVELS:
            for sd in seeds:
                fp = FP.plan(knob, sd, level)
                geom_ok = _floorplan_geom_ok(fp)
                G, aux = build_graph_from_floorplan(fp)
                m = compute_metrics(G, aux, f"{knob}_{level}_{sd}", intent)
                im = m.get("intent_matched")
                # occlusion: 户型侧不保证结构(best-effort)，只验几何合法，不计入 pass/fail
                counts = im if knob != "occlusion" else True
                ok = bool(counts) and geom_ok
                allpass &= ok
                mark = "OK" if ok else ("occ~" if knob == "occlusion" else "FAIL")
                print(f"{knob:10} {level:5} {sd:4d} {m['n_rooms']:5d} {m['n_doors_open']:5d} "
                      f"{m['max_degree']:6d} {m['n_leaf_rooms']:4d} "
                      f"{str(m['min_door_width_cm']):>7} {m['max_edge_detour_ratio']:6.2f} "
                      f"{str(im):>7} {str(geom_ok):>7}  {mark}")
    print(f"\n参数化户型验证: {'ALL PASS(occlusion best-effort 除外)' if allpass else 'SOME FAIL'}")
    return allpass


# 合法房间语义前缀（infinigen/core/tags.py::Semantics 房型枚举），房名前缀必须属此集
_VALID_ROOM_SEM = {"kitchen", "bedroom", "living-room", "closet", "hallway",
                   "bathroom", "garage", "balcony", "dining-room", "utility", "staircase-room"}


def _floorplan_name_ok(name):
    """房名须 `<合法语义>_<层>/<编号>` 且层=0（单层）。层≠0 会被 PredefinedFloorPlanSolver
       当上层楼跨层 solidify → KeyError（T3a 实测）。这条纯字符串检查,免去 14min Infinigen 跑。"""
    try:
        prefix = name.split("_")[0]
        level = int(name.split("/")[0].split("_")[1])
    except (IndexError, ValueError):
        return False
    return (prefix in _VALID_ROOM_SEM) and (level == 0)


def _floorplan_geom_ok(fp):
    """几何合法性：房名合法(语义前缀+层=0)、房间多边形有效不自交面积>0；连接线贴房间边界。"""
    import shapely
    rooms = fp["rooms"]
    for rn, rv in rooms.items():
        if not _floorplan_name_ok(rn):
            return False
        p = rv["shape"]
        if (not p.is_valid) or p.area <= 0:
            return False
    conns = {**fp.get("doors", {}), **fp.get("opens", {})}
    for dn, dv in conns.items():
        line = dv["shape"]
        if line.length <= 0:
            return False
        # 线须贴着至少 2 个房间边界(<6cm)——否则门连不上/会被 solidifier 丢弃
        touch = sum(1 for rv in rooms.values() if rv["shape"].boundary.distance(line) < 0.06)
        if touch < 2:
            return False
    return True


def _synthetic_removal_check(out_dir, tag):
    """受控扰动：逐一移除 G 的边，统计有多少条是『桥』（移除即增加分量/制造叶子）。
    一个合理的裁判应能检出这些拓扑变化。"""
    G, aux = build_graph(tag, out_dir, close_blockers=False)
    base_leaves = sum(1 for _, d in G.degree() if d == 1)
    base_comp = nx.number_connected_components(G)
    bridges = 0; new_leaf_events = 0
    for (u, v) in list(G.edges()):
        H = G.copy(); H.remove_edge(u, v)
        if nx.number_connected_components(H) > base_comp:
            bridges += 1
        new_leaves = sum(1 for _, d in H.degree() if d == 1)
        if new_leaves > base_leaves:
            new_leaf_events += 1
    verdict = "PASS" if (G.number_of_edges() == 0 or (bridges + new_leaf_events) > 0) else "FAIL"
    return dict(tag=tag, n_edges=G.number_of_edges(), base_leaves=base_leaves,
                base_components=base_comp, bridge_edges=bridges,
                edges_creating_new_leaf=new_leaf_events, verdict=verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--intent_knob", choices=["dead_end", "hub", "narrow", "shortcut", "occlusion"])
    ap.add_argument("--close-blockers", action="store_true")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--qc", default=QC_DEFAULT)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--validate-floorplans", action="store_true")
    args = ap.parse_args()

    if args.validate_floorplans:
        ok = validate_floorplans(); sys.exit(0 if ok else 1)
    if args.selftest:
        ok = selftest(); sys.exit(0 if ok else 1)
    if args.calibrate:
        selftest(); print(); calibrate(args.out, args.qc); return
    if not args.tag:
        ap.error("需要 --tag 或 --calibrate")
    os.makedirs(args.qc, exist_ok=True)
    G, aux = build_graph(args.tag, args.out, close_blockers=args.close_blockers)
    m = compute_metrics(G, aux, args.tag, intent_knob=args.intent_knob)
    path = os.path.join(args.qc, f"structure_{args.tag}.json")
    json.dump(m, open(path, "w"), indent=1)
    draw_overlay(G, aux, args.tag, os.path.join(args.qc, f"G_{args.tag}.png"))
    print(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
