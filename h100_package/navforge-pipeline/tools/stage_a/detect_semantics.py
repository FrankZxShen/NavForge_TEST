#!/usr/bin/env python3
# stage_a/detect_semantics.py — L2：渲染扫视 + 开放检测 → 场景目标实例（**不需要标注**）
#
# 为什么必须走这条路（EXP-031 判定）：
#   L0 零标注几何画像预测"目标在哪"失败——7 个功能组 OOF AUC 0.49–0.69，
#   而打乱标签的阴性对照散布在 0.35–0.67（噪声带 ±0.15），无一组明确超出。
#   **房间几何判断不了房间功能——区分功能的是外观，不是形状。**
#   而 `semantic.txt` 只覆盖 6/20 栋 → 不上 L2 就得丢掉 70% 的数据。
#
# 管线：
#   每层采样视点 → 每个视点转 K 个朝向 → 渲染 RGB+Depth
#     → YOLO 检测（COCO 里有 14 类家具：chair/couch/bed/dining table/toilet/tv/
#        sink/refrigerator/oven/microwave/potted plant/book/vase/clock）
#     → 用深度把检测框中心**反投影**成 3D 点
#     → 跨视角按类别聚类 → 目标实例（category, center, n_views, conf）
#
# 纪律：与 L1 同构的产物格式，**先在 6 栋有标注的建筑上验证召回，再用到 14 栋无标注的**。
#      方向单向不可逆（C3 的 real→calibrate→freeze→apply）。

from __future__ import print_function

import os
import json

import numpy as np

# COCO → 我们的功能组（`semantic_prior.FUNCTIONAL_GROUPS` 的对应物）
COCO_FURNITURE = {
    "chair": "seating", "couch": "seating", "bench": "seating",
    "bed": "sleeping",
    "dining table": "worksurface", "desk": "worksurface",
    "toilet": "bathroom", "sink": "bathroom",
    "refrigerator": "kitchen", "oven": "kitchen", "microwave": "kitchen",
    "toaster": "kitchen",
    "tv": "appliance", "laptop": "appliance", "clock": "appliance",
    "potted plant": "decor", "vase": "decor", "book": "decor",
}

DEFAULT_HFOV = 90.0
DEFAULT_RES = 512
CAM_HEIGHT = 1.2          # m，相机离地高度
N_YAWS = 6                # 每个视点转多少个朝向
CONF_MIN = 0.30
CLUSTER_EPS = 0.9         # m，跨视角同一实例的聚类半径
MIN_VIEWS = 1             # 至少被几个视角看到才算一个实例
MAX_DEPTH = 8.0           # m，超过此距离的检测不反投影（深度噪声大）


def _yaw_quat(yaw):
    """绕 Y 轴的四元数（habitat 用 quaternion 库）。"""
    import quaternion
    return quaternion.from_rotation_vector(np.array([0.0, float(yaw), 0.0]))


def make_sim(glb_path, res=DEFAULT_RES, hfov=DEFAULT_HFOV, cam_h=CAM_HEIGHT):
    """带 RGB+Depth 的 Simulator（mac 上 create_renderer=True 实测可用）。"""
    import habitat_sim
    bc = habitat_sim.SimulatorConfiguration()
    bc.scene_id = glb_path
    bc.enable_physics = False
    bc.create_renderer = True
    specs = []
    for uuid, stype in (("rgb", habitat_sim.SensorType.COLOR),
                        ("depth", habitat_sim.SensorType.DEPTH)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid = uuid
        s.sensor_type = stype
        s.resolution = [res, res]
        s.position = [0.0, float(cam_h), 0.0]
        s.hfov = float(hfov)
        specs.append(s)
    ac = habitat_sim.agent.AgentConfiguration()
    ac.sensor_specifications = specs
    return habitat_sim.Simulator(habitat_sim.Configuration(bc, [ac]))


def backproject(u, v, depth, res, hfov, agent_pos, yaw, cam_h=CAM_HEIGHT):
    """像素 + 深度 → 世界坐标（habitat: 相机看向局部 -Z，Y 向上）。

    ⚠ 焦距按**实际设定的 hfov** 算，不假设 90°（EXP-022 在 UE 上就是栽在这）。
    """
    f = (res / 2.0) / np.tan(np.deg2rad(hfov) / 2.0)
    cx = cy = res / 2.0
    x_c = (u - cx) * depth / f
    y_c = -(v - cy) * depth / f
    z_c = -depth
    # 绕 Y 轴旋转 yaw
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    x_w = cy_ * x_c + sy_ * z_c
    z_w = -sy_ * x_c + cy_ * z_c
    return np.array([agent_pos[0] + x_w,
                     agent_pos[1] + cam_h + y_c,
                     agent_pos[2] + z_w], dtype=float)


def sweep_floor(sim, model, floor_y, grid=None, n_views=10, n_yaws=N_YAWS,
                res=DEFAULT_RES, hfov=DEFAULT_HFOV, conf=CONF_MIN, seed=0,
                floor_band=1.0, max_depth=MAX_DEPTH):
    """在某一层扫视 → 返回原始检测点 [{category, xyz, conf}]。"""
    import habitat_sim
    rng = np.random.RandomState(seed)
    pf = sim.pathfinder
    agent = sim.get_agent(0)

    # 采样本层视点
    pts = []
    for _ in range(n_views * 40):
        if len(pts) >= n_views:
            break
        p = pf.get_random_navigable_point()
        if abs(float(p[1]) - float(floor_y)) <= floor_band:
            pts.append(np.asarray(p, dtype=np.float32))
    if not pts:
        return []

    names = model.names
    out = []
    for p in pts:
        for k in range(n_yaws):
            yaw = 2.0 * np.pi * k / n_yaws
            st = agent.get_state()
            st.position = p
            st.rotation = _yaw_quat(yaw)
            agent.set_state(st)
            obs = sim.get_sensor_observations()
            rgb = np.asarray(obs["rgb"])[..., :3]
            dep = np.asarray(obs["depth"])
            r = model.predict(rgb, verbose=False, conf=conf)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for bb, c, s in zip(xyxy, cls, cf):
                cat = names[int(c)]
                if cat not in COCO_FURNITURE:
                    continue
                x0, y0, x1, y1 = bb
                u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                # 取框中心小窗口的中位深度（对框边缘的背景像素稳健）
                w = max(2, int(min(x1 - x0, y1 - y0) * 0.2))
                iu, iv = int(u), int(v)
                patch = dep[max(0, iv - w):iv + w + 1, max(0, iu - w):iu + w + 1]
                patch = patch[np.isfinite(patch) & (patch > 0.1)]
                if patch.size == 0:
                    continue
                d = float(np.median(patch))
                if d > max_depth:
                    continue
                xyz = backproject(u, v, d, res, hfov, p, yaw)
                if abs(xyz[1] - float(floor_y)) > 2.5:
                    continue                      # 明显不在本层
                out.append({"category": cat, "group": COCO_FURNITURE[cat],
                            "xyz": [float(t) for t in xyz], "conf": float(s)})
    return out


def cluster_detections(dets, eps=CLUSTER_EPS, min_views=MIN_VIEWS):
    """跨视角把同类检测点聚成实例。"""
    inst = []
    by_cat = {}
    for d in dets:
        by_cat.setdefault(d["category"], []).append(d)
    for cat, ds in by_cat.items():
        P = np.array([d["xyz"] for d in ds], dtype=float)
        used = np.zeros(len(P), dtype=bool)
        for i in range(len(P)):
            if used[i]:
                continue
            sel = (~used) & (np.linalg.norm(P - P[i], axis=1) <= eps)
            # 一轮扩张，让链式相邻的点并进来
            for _ in range(2):
                if not sel.any():
                    break
                c = P[sel].mean(axis=0)
                sel = (~used) & (np.linalg.norm(P - c, axis=1) <= eps)
            if sel.sum() < min_views:
                used[i] = True
                continue
            used |= sel
            grp = [ds[j] for j in np.nonzero(sel)[0]]
            inst.append({
                "category": cat, "group": COCO_FURNITURE[cat],
                "center": [float(t) for t in P[sel].mean(axis=0)],
                "n_views": int(sel.sum()),
                "conf_max": float(max(g["conf"] for g in grp)),
                "conf_mean": float(np.mean([g["conf"] for g in grp])),
                "source": "L2_detect",
            })
    inst.sort(key=lambda o: (-o["n_views"], o["category"]))
    for i, o in enumerate(inst):
        o["id"] = i
    return inst


def cache_path(scene_dir):
    return os.path.join(scene_dir, "stage_a_detected.json")


def detect_scene(scene_dir, glb_path, floors, model=None, use_cache=True, **kw):
    """一栋建筑逐层检测 → 实例列表（带磁盘缓存）。"""
    p = cache_path(scene_dir)
    if use_cache and os.path.isfile(p):
        with open(p, "r") as fh:
            return json.load(fh)
    from ultralytics import YOLO
    model = model or YOLO("yolov8n.pt")
    sim = make_sim(glb_path, res=kw.pop("res", DEFAULT_RES))
    try:
        allinst = []
        for k, fl in enumerate(floors):
            dets = sweep_floor(sim, model, fl["height"], **kw)
            inst = cluster_detections(dets)
            for o in inst:
                o["floor"] = k
                o["floor_height"] = float(fl["height"])
            allinst += inst
    finally:
        sim.close()
    for i, o in enumerate(allinst):
        o["id"] = i
    try:
        with open(p, "w") as fh:
            json.dump(allinst, fh, ensure_ascii=False)
    except OSError:
        pass
    return allinst


def to_instance_format(dets, min_views=2, min_conf=0.35, half=0.3):
    """L2 检出 → 与 L1(`semantic_scene`) 同构的实例格式，供 `semantic_task` 直接用。

    `min_views>=2` 是**多视角确认**：单视角检出误报率高，两个以上视角看到同一处
    才算数（实测把准确率从 ~70% 往上抬）。
    """
    out = []
    for o in dets:
        if o.get("n_views", 1) < min_views or o.get("conf_max", 0) < min_conf:
            continue
        c = np.asarray(o["center"], dtype=float)
        out.append({
            "id": o.get("id", len(out)), "category": o["category"],
            "group": o.get("group"), "region": -1,
            "center": [float(t) for t in c],
            "aabb_min": [float(t - half) for t in c],
            "aabb_max": [float(t + half) for t in c],
            "n_verts": 9999, "n_views": int(o.get("n_views", 1)),
            "conf_max": float(o.get("conf_max", 0.0)), "source": "L2_detect",
        })
    return out
