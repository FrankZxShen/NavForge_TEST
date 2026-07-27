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


def register(name, origin="agent", version=1, doc=""):
    """判据注册装饰器。origin ∈ {frozen, agent}。"""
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
            "doc": doc or (fn.__doc__ or "").strip(),
            "fn": fn,
            "source": src,
            "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest() if src else None,
        }
        fn._criterion_name = name
        return fn
    return deco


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
@register("random_control", origin="frozen", version=1,
          doc="阴性对照：与几何无关的伪判据（按 region_id 奇偶）。A+B 若给它高 AUC，"
              "说明标定管线本身有偏，结论不可信。")
def random_control(f):
    """阴性对照判据——期望 AUC≈0.5。"""
    fires = (int(f["region_id"]) % 2 == 0)
    return {"fires": bool(fires), "score": float(int(f["region_id"]) % 2)}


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
