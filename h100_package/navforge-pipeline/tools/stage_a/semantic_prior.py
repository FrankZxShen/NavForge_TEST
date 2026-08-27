#!/usr/bin/env python3
# stage_a/semantic_prior.py — 「无标注区域画像 → 目标在哪」的先验评估
#
# 要回答的决定性问题（EXP-030 之后唯一的瓶颈）：
#   FBE 已是几何天花板，剩余 regret 整个是"目标在哪个方向"。
#   那么——**只用零标注的几何画像，能不能预测某类目标在不在这个区域？**
#     能  → 语义信号可在无标注场景上获得，诊断可以点名语义机制；
#     不能 → 必须上 L2（渲染 + 开放词表检测），属 Stage B。
#
# 方法纪律：
#   * 特征**全部零标注**（navmesh 栅格 + 场景网格几何），与 `semantic.txt` 无关；
#   * 标签只来自有标注的场景，且**留一栋建筑**交叉验证（同栋不同层不是独立样本）；
#   * 报告 AUC 与**阴性对照**（打乱标签），落在 0.5 附近才算管线无偏。

from __future__ import print_function

import numpy as np

# ---------------------------------------------------------------------------
# 功能分组：73 类自由文本 → 少数几个"人会去找的东西"的功能类
# 分组是**语义先验的预测靶子**：与其预测 "exhibition window"，不如预测
# "这个区域有没有睡觉的地方 / 有没有卫浴 / 有没有厨房电器"。
# ---------------------------------------------------------------------------
FUNCTIONAL_GROUPS = {
    "sleeping":  {"bed", "nightstand", "bed stand", "wardrobe", "dresser", "closet"},
    "seating":   {"chair", "armchair", "sofa", "couch", "bench", "stool", "seat",
                  "rocking chair", "desk chair", "office chair", "sofa chair"},
    "worksurface": {"table", "desk", "coffee table", "dining table", "counter",
                    "island", "kitchen island", "dressing table", "bedroom table"},
    "storage":   {"cabinet", "shelf", "shelving", "bookshelf", "cupboard", "drawer",
                  "chest", "sideboard", "storage cabinet", "high shelf"},
    "bathroom":  {"toilet", "sink", "bathtub", "shower", "washbasin", "bath sink",
                  "shower cabin", "bathroom cabinet", "bath cabinet", "sink cabinet",
                  "bathroom shelf"},
    "kitchen":   {"refrigerator", "fridge", "oven", "stove", "microwave", "dishwasher",
                  "kitchen cabinet", "refrigerator cabinet", "oven and stove"},
    "appliance": {"washing machine", "dryer", "clothes dryer", "tv", "television",
                  "monitor", "heater", "radiator", "fireplace"},
}


def group_of(category):
    """类别名 → 功能组（可能属于多个组时取第一个匹配）。"""
    c = str(category).strip().lower()
    words = set(c.replace("/", " ").replace("-", " ").split())
    for g, keys in FUNCTIONAL_GROUPS.items():
        if c in keys or (words & keys):
            return g
    return None


# ---------------------------------------------------------------------------
# 特征（**零标注**）
# ---------------------------------------------------------------------------
FEATURES = [
    "area_m2", "elongation", "rect_fill", "degree",
    "gate_width_min_m", "gate_width_max_m",
    "clearance_mean_m", "clearance_max_m",
    "n_furniture", "furniture_area_m2", "furniture_area_frac",
    "furniture_density_per_m2", "furniture_diag_median_m",
    "area_frac_of_floor", "degree_frac_of_floor",
]


def floor_rows(scene, scene_dir, use_mesh=True, mesh_samples=150000):
    """一层 → 每个区域一行零标注特征。"""
    from . import scene_semantics as X
    grid, G = scene["grid"], scene["G"]
    if use_mesh:
        try:
            blobs = X.furniture_blobs_mesh(scene_dir, grid, scene["floor_height"],
                                           n_samples=mesh_samples)
        except Exception:
            blobs = X.obstacle_blobs(grid)
    else:
        blobs = X.obstacle_blobs(grid)
    by_r = X.assign_blobs_to_regions(grid, blobs)

    total_area = float(sum(G.nodes[n]["area_m2"] for n in G.nodes)) or 1.0
    total_deg = float(sum(G.degree(n) for n in G.nodes)) or 1.0
    rows = []
    for rid in G.nodes:
        p = X.region_profile(grid, G, rid, by_r)
        p["area_frac_of_floor"] = p["area_m2"] / total_area
        p["degree_frac_of_floor"] = p["degree"] / total_deg
        p["scene"] = scene["name"]
        p["building"] = scene.get("base_scene", scene["name"].split("#")[0])
        rows.append(p)
    return rows


def attach_labels(rows, scene, instances, floor_band=1.2):
    """给有标注的场景打上"该区域含哪些功能组"的标签。"""
    from . import scene_semantics as X
    from . import semantic_scene as S
    grid = scene["grid"]
    floor_y = scene.get("floor_height")
    per_region = {}
    for o in S.searchable_instances(instances):
        g = group_of(o["category"])
        if g is None:
            continue
        c = np.asarray(o["center"], dtype=float)
        if floor_y is not None and abs(c[1] - floor_y) > floor_band:
            continue
        rid = X.frontier_region(grid, (c[0], c[2]))
        if rid:
            per_region.setdefault(int(rid), set()).add(g)
    for r in rows:
        have = per_region.get(int(r["region_id"]), set())
        for g in FUNCTIONAL_GROUPS:
            r["has_" + g] = int(g in have)
        r["n_groups"] = len(have)
    return rows


# ---------------------------------------------------------------------------
# 评估：留一栋建筑交叉验证
# ---------------------------------------------------------------------------
def _auc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels).astype(int)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if len(np.unique(y)) < 2:
        return float("nan")
    o = np.argsort(s, kind="mergesort")
    rk = np.empty(len(s), float)
    rk[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    for k in np.nonzero(cnt > 1)[0]:
        mm = inv == k
        rk[mm] = rk[mm].mean()
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((rk[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate(rows, group, features=None, shuffle_control=False, seed=0):
    """留一栋建筑：用零标注特征预测"该区域含 group"。返回 OOF AUC。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = features or FEATURES
    X = np.array([[float(r.get(f, np.nan)) for f in feats] for r in rows])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([int(r.get("has_" + group, 0)) for r in rows])
    b = np.array([r["building"] for r in rows])
    if shuffle_control:
        y = np.random.RandomState(seed).permutation(y)
    if len(np.unique(y)) < 2:
        return {"group": group, "auc": float("nan"), "n_pos": int(y.sum()), "n": len(y)}

    oof = np.full(len(y), np.nan)
    for held in np.unique(b):
        tr, te = b != held, b == held
        if len(np.unique(y[tr])) < 2 or te.sum() == 0:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return {"group": group, "auc": _auc(oof, y), "n_pos": int(y.sum()), "n": len(y),
            "n_buildings": int(len(np.unique(b)))}


def feature_importance(rows, group, features=None):
    """全量拟合一次，看哪些零标注特征在起作用（仅供诊断解读，不作结论）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    feats = features or FEATURES
    X = np.array([[float(r.get(f, np.nan)) for f in feats] for r in rows])
    X = np.nan_to_num(X, nan=0.0)
    y = np.array([int(r.get("has_" + group, 0)) for r in rows])
    if len(np.unique(y)) < 2:
        return []
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X), y)
    w = clf.coef_[0]
    return sorted(zip(feats, w), key=lambda kv: -abs(kv[1]))
