#!/usr/bin/env python3
# stage_a/criteria.py — 判据注册表 + 特征提取 + 冻结机制
#
# idea.md §2·C1：判据由 LLM Agent 生成 → grounded 反标定 → **冻结成确定性代码**。
# 本文件是「冻结」的物理实现：
#   * 判据 = 纯函数 f(features) -> {fires, score}，**只吃几何特征，不吃 rollout 结果**
#     （吃了 rollout 就是用被解释项解释自己 = EXP-013 的同义反复）
#   * 冻结 = 把源码 + SHA256 + 标定报告一起落盘；此后运行期**零 agent 参与**
#
# 判据分两类来源：
#   frozen   —— 已通过 A+B 的既有判据（deadend_topo 是 Phase 1 已验证的拓扑判据的移植）
#   agent    —— Ubuntu 上 Claude Code 从真实失败证据里自生成的候选（写在 agent_criteria.py）

import hashlib
import inspect
import numpy as np

_REGISTRY = {}


def register(name, origin="agent", version=1, doc="", unit="region", primary_dv=None):
    """判据注册装饰器。

    origin ∈ {frozen, agent}
    unit   ∈ {"region", "pair"} —— 判据作用在**单个区域**还是**(起点区域, 目标区域)对**上。
             v7 的主力旋钮 decoy/shortcut 本质是**成对**的结构（"从这里去那里"很坑），
             不是单区域属性，故新增 pair 单元。
    primary_dv —— 该判据**预先声明**的主因变量（v7 连续失败信号之一）。
             预声明是为了防止事后挑一个最好看的 DV（p-hacking）。
    """
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError("criterion already registered: %s" % name)
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            src = ""
        _REGISTRY[name] = {
            "name": name,
            "origin": origin,
            "version": int(version),
            "unit": unit,
            "primary_dv": primary_dv,
            "doc": doc or (fn.__doc__ or "").strip(),
            "fn": fn,
            "source": src,
            "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest() if src else None,
        }
        fn._criterion_name = name
        return fn
    return deco


def unit_of(name):
    return get(name).get("unit", "region")


def primary_dv_of(name, default="path_ratio"):
    return get(name).get("primary_dv") or default


def get(name):
    if name not in _REGISTRY:
        raise KeyError("unknown criterion %r; registered: %s" % (name, sorted(_REGISTRY)))
    return _REGISTRY[name]


def available():
    return sorted(_REGISTRY)


def evaluate(name, feat):
    r = get(name)["fn"](feat)
    if not isinstance(r, dict) or "fires" not in r or "score" not in r:
        raise TypeError("criterion %s must return {'fires': bool, 'score': float}" % name)
    return {"fires": bool(r["fires"]), "score": float(r["score"])}


# ---------------------------------------------------------------------------
# 特征提取：**纯几何**，与任何执行结果无关
# ---------------------------------------------------------------------------
FEATURE_KEYS = [
    "degree", "area_m2", "area_frac_of_scene", "gate_width_min_m", "gate_width_max_m",
    "deep_to_gate_m", "deep_clearance_m", "elongation", "n_regions", "scene_area_m2",
]


def region_features(grid, G, rid):
    """区域 rid 的几何特征向量（判据的**唯一**合法输入）。"""
    node = G.nodes[rid]
    inc = list(G.edges(rid, data=True))
    gws = [d.get("gate_width_m", float("nan")) for _, _, d in inc]
    scene_area = float(sum(G.nodes[n]["area_m2"] for n in G.nodes))

    # 深点到最近门洞的欧氏距离（房间「有多深」）
    if inc:
        gxz = np.array([d["gate_xz"] for _, _, d in inc], dtype=float)
        deep = np.asarray(node["deep_xz"], dtype=float)
        deep_to_gate = float(np.min(np.linalg.norm(gxz - deep, axis=1)))
    else:
        deep_to_gate = float("nan")

    mask = grid.labels == rid
    xs, ys = np.nonzero(mask)
    if len(xs) > 1:
        ext_x = (xs.max() - xs.min() + 1) * grid.cell
        ext_y = (ys.max() - ys.min() + 1) * grid.cell
        elong = float(max(ext_x, ext_y) / max(min(ext_x, ext_y), 1e-6))
    else:
        elong = 1.0

    return {
        "region_id": int(rid),
        "degree": int(G.degree(rid)),
        "area_m2": float(node["area_m2"]),
        "area_frac_of_scene": float(node["area_m2"] / max(scene_area, 1e-6)),
        "gate_width_min_m": float(np.nanmin(gws)) if gws else float("nan"),
        "gate_width_max_m": float(np.nanmax(gws)) if gws else float("nan"),
        "deep_to_gate_m": deep_to_gate,
        "deep_clearance_m": float(node["deep_clearance_m"]),
        "elongation": elong,
        "n_regions": int(G.number_of_nodes()),
        "scene_area_m2": scene_area,
        # 下面两项仅供落盘定位，判据不得使用
        "_deep_xz": node["deep_xz"],
        "_deep_y": node["deep_y"],
    }


# ---------------------------------------------------------------------------
# 判据 1（frozen）：拓扑 dead-end —— Phase 1 已验证判据的 navmesh 移植
# ---------------------------------------------------------------------------
@register("deadend_topo", origin="frozen", version=1,
          doc="度=1 的叶区域 = dead-end 口袋。Phase 1(EXP-020) 在 Infinigen 上验过的拓扑判据，"
              "此处移植到 HM3D navmesh。sim-agnostic：只用连通性，不用渲染/家具。")
def deadend_topo(f):
    """dead-end = 邻接图上度为 1 的区域（口袋房），且面积不是噪声级。"""
    fires = (f["degree"] == 1) and (f["area_m2"] >= 1.0)
    # score 单调于「口袋程度」：度越低、越深，越像 dead-end
    depth = f["deep_to_gate_m"]
    depth = 0.0 if not np.isfinite(depth) else depth
    score = (1.0 / max(f["degree"], 1)) + 0.1 * depth
    return {"fires": bool(fires), "score": float(score)}


# ---------------------------------------------------------------------------
# 判据 2（示例基线，非 agent 产物）：用于给 A+B 做**阴性对照**
# ---------------------------------------------------------------------------
@register("random_control", origin="frozen", version=1, unit="region",
          doc="阴性对照：与几何无关的伪判据（按 region_id 奇偶）。A+B 若给它高 AUC，"
              "说明标定管线本身有偏，结论不可信。")
def random_control(f):
    """阴性对照判据——期望 AUC≈0.5。"""
    fires = (int(f["region_id"]) % 2 == 0)
    return {"fires": bool(fires), "score": float(int(f["region_id"]) % 2)}


# ===========================================================================
# pair 单元：(起点区域, 目标区域) 的几何特征
# ===========================================================================
PAIR_FEATURE_KEYS = [
    "pair_euclid_m", "pair_geodesic_m", "pair_geo_over_euclid", "pair_hop_distance",
    "start_degree", "goal_degree", "start_area_m2", "goal_area_m2",
    "goal_gate_width_min_m", "n_regions", "scene_area_m2",
]


def pair_features(grid, G, pf, rid_a, rid_b, hop=None):
    """(rid_a → rid_b) 的**纯几何**特征（判据的唯一合法输入）。

    `pair_geodesic_m` 来自 Recast pathfinder，是**世界的几何属性**（确定性、可复算），
    不是任何 rollout 的结果——判据吃它不构成同义反复。
    ⚠ 但注意：`path_ratio` 的分母也是它，所以拿 `path_ratio` 做 decoy 的因变量时
    存在分母耦合（EXP-024 已实测到），故 decoy 的 primary_dv = wasted_steps。
    """
    import networkx as nx

    na, nb = G.nodes[rid_a], G.nodes[rid_b]
    pa = np.asarray(na["deep_xz"], dtype=float)
    pb = np.asarray(nb["deep_xz"], dtype=float)
    eu = float(np.linalg.norm(pa - pb))

    a3 = pf.snap_point(grid.to3d(na["deep_xz"], na["deep_y"]))
    b3 = pf.snap_point(grid.to3d(nb["deep_xz"], nb["deep_y"]))
    geo, _ = pf.geodesic(a3, b3)

    if hop is None:
        try:
            hop = nx.shortest_path_length(G, rid_a, rid_b)
        except Exception:
            hop = -1

    gws = [d.get("gate_width_m", float("nan")) for _, _, d in G.edges(rid_b, data=True)]
    scene_area = float(sum(G.nodes[n]["area_m2"] for n in G.nodes))

    return {
        "start_region_id": int(rid_a),
        "goal_region_id": int(rid_b),
        "pair_euclid_m": eu,
        "pair_geodesic_m": float(geo),
        "pair_geo_over_euclid": float(geo / eu) if eu > 1e-6 else float("nan"),
        "pair_hop_distance": int(hop),
        "start_degree": int(G.degree(rid_a)),
        "goal_degree": int(G.degree(rid_b)),
        "start_area_m2": float(na["area_m2"]),
        "goal_area_m2": float(nb["area_m2"]),
        "goal_gate_width_min_m": float(np.nanmin(gws)) if gws else float("nan"),
        "n_regions": int(G.number_of_nodes()),
        "scene_area_m2": scene_area,
        # 下面只供落盘/取样定位与 A 段独立确认，**判据不得使用**
        "_start_xyz": [float(x) for x in a3],
        "_goal_xyz": [float(x) for x in b3],
        "_deep_xz": na["deep_xz"],
    }


# ---------------------------------------------------------------------------
# 判据 3（v7 首个旋钮）：decoy —— 欧氏近但测地远
# ---------------------------------------------------------------------------
DECOY_TAU = 2.0        # 测地/欧氏 比阈值（走 τ 鲁棒带扫描，见 calibrate.default_tau_band）
DECOY_EU_SCALE = 1.0   # "看起来很近"的上界 = DECOY_EU_SCALE × √(场景面积)
#
# ⚠ 阈值形式的一次修订（2026-07-28，**在碰 HM3D 之前**）：
#   初版写的是绝对上界 `eu <= 8.0 m`。它在 GT 已知的合成 decoy 世界上**漏报了
#   手工构造的那个正例**（R3→R4：ratio=4.21、euclid=8.4m、geodesic=35.3m）——
#   差 0.4m 卡在阈值上。绝对米数本来就没有理由：decoy 的尺度应当随户型大小缩放
#   （小公寓里 3m 算近，大宅里 12m 也算近）。故改为**尺度无关**的形式
#   `eu <= √(scene_area)`（合成 decoy: √168≈13.0m；HM3D 250m² 房子: ≈15.8m）。
#   这次修订的依据是**构造已知的合成正例**，不是 HM3D 的结果——修完才跑 HM3D。


@register("decoy_pair", origin="frozen", version=2, unit="pair",
          primary_dv="wasted_steps",
          doc="decoy：目标欧氏上近在咫尺、测地上要绕整圈（隔一堵没有门的墙）。"
              "打的是「选欧氏上最接近目标的 frontier」这条贪心规则。"
              "规划器解决不了它——A*/FMM 只在**已知**地图上最优，"
              "「墙那边看着近」是对未知区域的错误估计，属纯高层决策失败。")
def decoy_pair(f):
    """decoy = (测地/欧氏 ≥ τ) ∧ (欧氏 ≤ √场景面积)。"""
    eu = f["pair_euclid_m"]
    ratio = f["pair_geo_over_euclid"]
    if not (np.isfinite(eu) and np.isfinite(ratio)):
        return {"fires": False, "score": 0.0}
    eu_max = DECOY_EU_SCALE * float(np.sqrt(max(f.get("scene_area_m2", 0.0), 1.0)))
    near = eu <= eu_max
    fires = (ratio >= DECOY_TAU) and near
    # score 单调于「诱饵程度」：比值越大越像诱饵；不"近"则不是诱饵
    score = float(ratio) if near else 0.0
    return {"fires": bool(fires), "score": float(score)}


@register("random_control_pair", origin="frozen", version=1, unit="pair",
          primary_dv="wasted_steps",
          doc="pair 单元的阴性对照：与几何无关（按两端 region_id 之和奇偶）。")
def random_control_pair(f):
    """阴性对照——期望 AUC≈0.5。"""
    k = int(f["start_region_id"]) + int(f["goal_region_id"])
    return {"fires": bool(k % 2 == 0), "score": float(k % 2)}


# ---------------------------------------------------------------------------
# Agent 自生成判据挂载点
# ---------------------------------------------------------------------------
def load_agent_criteria():
    """导入 agent_criteria.py（Ubuntu 上 Claude Code 写入的候选判据）。"""
    try:
        from . import agent_criteria  # noqa: F401
        return True
    except ImportError:
        try:
            import agent_criteria  # noqa: F401
            return True
        except ImportError:
            return False


def freeze(name, calib_report, out_dir):
    """把通过 A+B 的判据冻结：源码 + SHA256 + 标定报告 → 不可变文件。"""
    import json, os
    rec = get(name)
    os.makedirs(out_dir, exist_ok=True)
    py_path = os.path.join(out_dir, "%s.frozen.py" % name)
    with open(py_path, "w") as fh:
        fh.write("# FROZEN CRITERION — 不可修改。任何改动必须走新名字 + 重新 A+B 标定。\n")
        fh.write("# name=%s version=%s origin=%s\n" % (rec["name"], rec["version"], rec["origin"]))
        fh.write("# sha256=%s\n\n" % rec["sha256"])
        fh.write(rec["source"])
    meta = {
        "name": rec["name"], "version": rec["version"], "origin": rec["origin"],
        "doc": rec["doc"], "sha256": rec["sha256"], "source_file": py_path,
        "calibration": calib_report,
        "frozen": True,
    }
    json_path = os.path.join(out_dir, "%s.frozen.json" % name)
    with open(json_path, "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    return json_path
