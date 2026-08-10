#!/usr/bin/env python3
# stage_a/semantic_scene.py — HM3D 语义标注提取（不依赖 habitat 的 SSD 配置）
#
# 为什么自己解析（2026-07-28 实测）：
#   habitat-sim 0.2.5 加载 HM3D 语义要靠 scene_dataset_config 里的 SSD 声明，
#   而 0.2.5 的 StageAttributes 没有 `semantic_descriptor_filename` 字段，
#   它去找 `<stage>.basis.scn` / `info_semantic.json`（都不存在）→ semantic_scene 恒为空。
#   与其猜 JSON schema，不如直接解析 HM3D 自带的两个文件——它们本来就是全部信息：
#     `X.semantic.txt` : instance_id, HEX颜色, "类别名", region_id
#     `X.semantic.glb` : 纹理化语义网格，每个 instance 一种平色（颜色 = 上面的 HEX）
#   做法 = 把纹理色采样到顶点(trimesh `to_color()`) → 按 HEX 归并 → 每个 instance 的
#   顶点云 → 质心 / AABB。**纯几何、确定性、可复算**，与 habitat 版本解耦。
#
# 产物用途（v8 语义搜索任务）：
#   * 目标 = 某个类别的 object instance（位置由本模块给，机器人**不知道**）
#   * frontier / region 的语义标签 = 该区域内 instance 的类别分布（诊断用特征）

from __future__ import print_function

import os
import glob
import json

import numpy as np

# glTF/habitat 是 Y-up，trimesh 载入时转成自己的 Z-up 约定 → 必须转回来。
#   (x, y, z)_habitat = (x, z, -y)_trimesh
# 实测校验（00880）：不转只有 45% 的 instance 落在 navmesh 包围盒内，转完 **100%**。
TRIMESH_TO_HABITAT = np.array([[1, 0, 0],
                               [0, 0, 1],
                               [0, -1, 0]], dtype=float)

# HM3D 语义里的"结构件"——不能当搜索目标
STRUCTURAL = {
    "wall", "floor", "ceiling", "door", "door frame", "window", "window frame",
    "unknown", "objects", "misc", "beam", "column", "railing", "stairs",
    "handrail", "wall panel", "baseboard", "molding", "trim", "curtain rod",
}


def parse_semantic_txt(path):
    """`X.semantic.txt` → {hex_upper: {"id", "category", "region"}}。"""
    out = {}
    with open(path, "r") as fh:
        for ln, line in enumerate(fh):
            line = line.strip()
            if not line or ln == 0:          # 首行是 "HM3D Semantic Annotations"
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            iid, hexcol = parts[0].strip(), parts[1].strip().upper()
            cat = ",".join(parts[2:-1]).strip().strip('"')
            reg = parts[-1].strip()
            try:
                out[hexcol] = {"id": int(iid), "category": cat, "region": int(reg)}
            except ValueError:
                continue
    return out


def _vertex_colors(scene):
    """把 Scene 里每块几何的**纹理色采样到顶点**，并应用节点变换 → (V,3) 世界坐标 + (V,3) RGB。"""
    import trimesh
    xyz_all, rgb_all = [], []
    for name, geom in scene.geometry.items():
        if not hasattr(geom, "vertices") or len(geom.vertices) == 0:
            continue
        try:
            col = np.asarray(geom.visual.to_color().vertex_colors)[:, :3]
        except Exception:
            continue
        if len(col) != len(geom.vertices):
            continue
        v = np.asarray(geom.vertices, dtype=float)
        # 应用该几何在场景图里的变换（HM3D 的 glb 通常是单位阵，但不能假设）
        try:
            for node in scene.graph.nodes_geometry:
                if scene.graph[node][1] == name:
                    T = np.asarray(scene.graph[node][0], dtype=float)
                    v = trimesh.transform_points(v, T)
                    break
        except Exception:
            pass
        xyz_all.append(v)
        rgb_all.append(col.astype(np.uint8))
    if not xyz_all:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
    return np.vstack(xyz_all) @ TRIMESH_TO_HABITAT.T, np.vstack(rgb_all)




def extract_instances(scene_dir, min_vertices=40):
    """扫一个 HM3D 场景目录 → instance 列表。

    返回 [{"id","category","region","center":[x,y,z],"aabb_min","aabb_max","n_verts"}]
    """
    import trimesh
    sem_txt = glob.glob(os.path.join(scene_dir, "*.semantic.txt"))
    sem_glb = glob.glob(os.path.join(scene_dir, "*.semantic.glb"))
    if not sem_txt or not sem_glb:
        raise RuntimeError("no semantic.txt / semantic.glb in %s" % scene_dir)

    lut = parse_semantic_txt(sem_txt[0])
    scene = trimesh.load(sem_glb[0], process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)
    xyz, rgb = _vertex_colors(scene)
    if len(xyz) == 0:
        raise RuntimeError("no vertex colors recovered from %s" % sem_glb[0])

    keys = np.asarray(["%02X%02X%02X" % tuple(c) for c in rgb])
    out = []
    for hexcol in np.unique(keys):
        meta = lut.get(hexcol)
        if meta is None:
            continue
        m = keys == hexcol
        if int(m.sum()) < min_vertices:
            continue
        pts = xyz[m]
        out.append({
            "id": meta["id"], "category": meta["category"], "region": meta["region"],
            "hex": hexcol,
            "center": [float(x) for x in pts.mean(axis=0)],
            "aabb_min": [float(x) for x in pts.min(axis=0)],
            "aabb_max": [float(x) for x in pts.max(axis=0)],
            "n_verts": int(m.sum()),
        })
    out.sort(key=lambda o: o["id"])
    return out


# ---------------------------------------------------------------------------
# 受控目标类别表（PI 2026-07-28b 定调：按"可搜索家具"**放宽**，不限 ObjectNav 六类）
# ---------------------------------------------------------------------------
# 入选原则（三条同时满足）：
#   ① 是一件**离散的家具/电器**，人会用它来给机器人下指令（"去找那张桌子"）；
#   ② 不是结构件、不是吊顶/墙面附属、不是散落杂物（clutter/box/bag/clothes/pillow…）；
#   ③ HM3D 的类别是自由文本，故用**词级匹配 + 限定词黑名单**，避免
#      "cabinet door"(门) / "ceiling lamp"(吊灯) / "exhibition window frame" 这类误入。
# 冻结说明：本表一旦用于普查即视为冻结；扩充须记账并重跑，不得中途悄悄改。
SEARCHABLE_FURNITURE = {
    # 坐卧
    "chair", "armchair", "sofa", "couch", "bench", "stool", "seat", "bed", "sofa chair",
    # 台面
    "table", "desk", "coffee table", "dining table", "nightstand", "counter", "island",
    # 收纳
    "cabinet", "shelf", "shelving", "bookshelf", "wardrobe", "closet", "dresser",
    "drawer", "chest", "sideboard", "cupboard",
    # 电器 / 卫浴 / 厨房
    "refrigerator", "fridge", "oven", "stove", "microwave", "dishwasher",
    "washing machine", "dryer", "toilet", "sink", "bathtub", "shower", "washbasin",
    "tv", "television", "monitor", "screen", "piano", "fireplace", "heater", "radiator",
    # 其它大件
    "plant", "mirror", "rug", "carpet", "curtain", "wardrobe closet",
}

# 出现这些词就排除——它们把家具名变成了"家具的附件"或"顶/墙上的东西"
_QUALIFIER_BLACKLIST = ("frame", "door", "ceiling", "under", "handle",
                        "knob", "leg", "top of", "panel", "exhibition",
                        # 实测漏网的：词级匹配会把附件/灯具/杂物带进来
                        # （"toilet paper"←toilet, "table lamp"←table, "shower rod"←shower）
                        "lamp", "clutter", "paper", "rod", "hose", "curtain")
# 含这些**整词**的一律排除（结构件的部件，如 "shower wall" / "shower floor"）
_STRUCT_WORDS = {"wall", "floor", "ceiling", "window"}


def is_searchable(category):
    """类别名 → 是否可作搜索目标（词级匹配 + 限定词黑名单）。"""
    c = str(category).strip().lower()
    if not c or c in STRUCTURAL:
        return False
    if any(q in c for q in _QUALIFIER_BLACKLIST):
        return False
    words = set(c.replace("/", " ").replace("-", " ").split())
    if words & _STRUCT_WORDS:
        return False
    if c in SEARCHABLE_FURNITURE:
        return True
    return any(w in SEARCHABLE_FURNITURE for w in words)


def instance_diag(o):
    """AABB 对角线长度(m)——用来滤掉碎片实例。"""
    a = np.asarray(o["aabb_min"], dtype=float)
    b = np.asarray(o["aabb_max"], dtype=float)
    return float(np.linalg.norm(b - a))


def searchable_instances(instances, min_verts=200, min_diag_m=0.35):
    """可作搜索目标的实例：类别在受控表内 + 体量够大。"""
    return [o for o in instances
            if is_searchable(o["category"])
            and o["n_verts"] >= min_verts
            and instance_diag(o) >= min_diag_m]


def goal_candidates(instances, min_verts=200, exclude=None):
    """可作为**搜索目标**的 instance：排除结构件、排除过小的碎片。"""
    exc = STRUCTURAL if exclude is None else set(exclude)
    return [o for o in instances
            if o["category"].lower() not in exc and o["n_verts"] >= min_verts]


def category_counts(instances):
    c = {}
    for o in instances:
        c[o["category"]] = c.get(o["category"], 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def cache_path(scene_dir):
    return os.path.join(scene_dir, "stage_a_instances.json")


def load_or_extract(scene_dir, use_cache=True, **kw):
    """带磁盘缓存的提取（解析 semantic.glb 要几秒，缓存后秒回）。"""
    p = cache_path(scene_dir)
    if use_cache and os.path.isfile(p):
        with open(p, "r") as fh:
            return json.load(fh)
    inst = extract_instances(scene_dir, **kw)
    try:
        with open(p, "w") as fh:
            json.dump(inst, fh, ensure_ascii=False)
    except OSError:
        pass
    return inst


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HM3D_ROOT", ".")
    for d in sorted(os.listdir(root)):
        sd = os.path.join(root, d)
        if not os.path.isdir(sd):
            continue
        try:
            inst = load_or_extract(sd, use_cache=False)
        except Exception as e:
            print("%-24s FAILED %s" % (d, e))
            continue
        goals = goal_candidates(inst)
        cc = category_counts(goals)
        print("%-24s instances=%-4d goal_candidates=%-4d regions=%d"
              % (d, len(inst), len(goals), len(set(o["region"] for o in inst))))
        print("    top goal cats: %s" % list(cc.items())[:8])
