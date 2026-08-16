#!/usr/bin/env python3
"""按**轨迹**渲图，并直接落成 SAGE `NavDataset` 能读的目录。

# 卡 23 的修正

## 修 1 · `objectgoal` 不能是 "Undefined"

卡 22 实测：训练问题变成了 `Where can I find Undefined?`，语义目标整个废掉。
根因 —— Holodeck 的物体是**运行时编译的 Objaverse 资产**，不在 THOR 的 objectType
枚举里，一律标 `Undefined`；**真名在 `objectId` 里**（卡 22 自己的 `all_2d_labels`
就是证据：`microwave oven-0` / `soft lumbar pillow-0`）。

我在卡 22 版里用了两套约定：`scene_graph_text` 读 `objectId`（对），
`pick_goal_object` 读 `objectType`（错）。本版统一到 `display_name()`：
**house JSON 的语义描述 > objectId 前缀 > objectType**，并把结构件黑名单改成
大小写不敏感 + 前缀匹配（原来挡不住 `wall` / `door` / `Ceiling_hallway`）。
也不再依赖 `pickupable` / `receptacle` —— 运行时资产上这两个标志不可靠。

## 修 2 · 渲染慢的真因：`xvfb-run` 是软件渲染

卡 22 把矛头指向实例分割（5286 → 1071 ms/帧）。那确实是 5×，但**关掉之后
1071 ms/帧仍然离谱** —— AI2-THOR 常规 10–33 ms/帧，差 30–100 倍，分割解释不了。
`xvfb-run` 起的是虚拟 X server，走 llvmpipe **软件 GL**，机器上 4×A100 一张没用。
⇒ 本版加 `--platform cloudrendering`（ai2thor 自带的 headless GPU 后端，不要 X）。

## 修 3 · 标注不必在"慢 5×"和"没标签"之间二选一

`--label-mode project`：把物体 3D 位置**自己投影**到相机平面算 (cx, cy)，
零渲染开销。代价是没有遮挡判断 ⇒ 必须用 `--compare-labels` 在一个场景上
开 seg=True 拿 `instance_detections2D` 当真值核对一致率，**不达标就退回 seg**。

## 修 4 · 房子健康闸门

卡 22 的 `scene_3` 只有 1 个可达点，渲到一半才炸（1/6 报废率）。
`--health-only` 在渲图前先查可达点数 + 主连通块占比。

# 契约来源（源码，不是猜的）

`SAGE/Evolution/verl/trainer/data_loader.py:64`

    if "CG-DATA" in data_path:
        return NavDataset(...)      # ← 专用读取器，prompt_key/image_key 那套用不上

`SAGE/Evolution/verl/utils/nav_dataset.py:41,70,75,178-192` 要的目录树：

    <CG-DATA-*>/eps_<scene>/seed_<n>/seed_<n>.json
                                    /point_<i>/point_<i>.png        ← 正前（正确答案）
                                    /point_<i>/point_<i>_120.png
                                    /point_<i>/point_<i>_-120.png

⚠ 命名逐字对齐 `SAGE/process_HM3D_data.py:729-731`（反直觉，但必须照抄）：

    rotations = [(0, ""), (-120, "_120"), (120, "_-120")]
                          └ 转 −120° 存成 "_120"，转 +120° 存成 "_-120"

⚠ 朝向逐字对齐 `process_HM3D_data.py:705-707`：相机正前 = 最短路上的下一步。
   **这就是监督信号本身** —— `NavDataset` 的正确答案恒是 `point_Y.png`。

# reward 侧已证实（卡 23，mac 本地实跑 `examples/reward_function/nav_v1.py`）

`answer=""` **不挡 scorer**：`format_reward` 只作用于模型输出，从不作用于 GT。
    响应 `Frontier Image 2\\nReason: ...` × GT `Frontier Image 2\\nReason: ` ⇒ overall +1.0
代价仅 Memory 样本拿不到那个 ≤ +1.0 的相似度加成，**对 frontier 选择零影响**。
⚠ 但格式不合是 **−10.0** ⇒ 冒烟头号指标是 `format` 分通过率，不是 loss。

# 用法

    python -m tools.stage_a.thor_render_poses --selftest
    xvfb-run -a python -m tools.stage_a.thor_render_poses --probe --house <house.json>
    python -m tools.stage_a.thor_render_poses --render --platform cloudrendering \\
      --house <house.json> --scene-id holo_1 --seed 0 \\
      --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --step-m 1.0

退出码 0 = 成功；2 = 失败（**把输出原样回传，别自己改 SAGE / Holodeck**）。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import time

# 与 SAGE 逐字对齐：转角 → 文件名后缀
ROTATIONS = [(0, ""), (-120, "_120"), (120, "_-120")]

# 不能当导航目标、也不进 scene_graph 的结构件。
# ⚠ 卡 22 教训：Holodeck 的名字是小写自由文本（`wall` / `door` / `Ceiling_hallway`），
#   原来那套首字母大写的 THOR 枚举名一个都挡不住 ⇒ 改成小写子串匹配。
STRUCTURAL_PAT = ("wall", "floor", "ceiling", "window", "door", "doorway",
                  "doorframe", "roomstructure", "light", "structure")

# objectId 尾部的实例编号：`microwave oven-0` → `microwave oven`
_INST_SUFFIX = re.compile(r"[-_]\d+$")

# ★ 卡 24 修 A：Objaverse 的 `assetId` 是 32 位 hex，非空但**不是人话**。
#   卡 23 首渲的目标名变成 `20de33c317ce49a687b9fe8075d60e8a` 就是它命中的
#   —— 我的优先级把 assetId 排在 id 前面。Ubuntu 发现并修好，这里采纳。
_ASSET_HASH = re.compile(r"^[0-9a-f]{32}$")

# ★ 卡 24 修 B：房间占位节点。卡 23 实测「只在投影里」的不是墙后物体，
#   是 `bathroom` / `kitchen` / `hallway` 这些房间节点 —— 结构件黑名单挡不住，
#   因为它们不含 wall/floor 之类的词。房间**不是错的导航目标**（RoomNav 合法），
#   但它和 ObjectNav 是两种任务，**必须标出来，不能静默混在一起**。
ROOM_WORDS = ("bedroom", "bathroom", "kitchen", "living room", "livingroom",
              "hallway", "corridor", "dining room", "diningroom", "office",
              "closet", "garage", "balcony", "laundry", "pantry", "basement",
              "attic", "study", "utility room", "storage room", "entryway", "foyer")

# 房间名可能带序号：`bedroom 1` / `bedroom-2`
_ROOM_NUM = re.compile(r"[\s\-_]*\d+$")


def is_structural(name):
    """是不是结构件。

    ⚠ 卡 27 修：原来是**子串**匹配，把 `wall shelf` / `floor lamp` 这类**家具**
    也当结构件滤掉了。改成词级：整名相等、以结构词结尾、或 `Ceiling_hallway`
    这种 `词_` 开头。
    """
    n = str(name).lower().strip()
    for w in STRUCTURAL_PAT:
        if n == w or n.endswith(" " + w) or n.startswith(w + "_") or n.startswith(w + "|"):
            return True
    return False


def is_room(name):
    """是不是房间占位节点（`bedroom 1` / `bathroom` / `living room`）。"""
    # ⚠ 只认「整名相等」和「以房间词结尾」。**不能**认前缀 ——
    #   `office chair` / `living room lamp` 是家具不是房间（自测里钉了）。
    n = _ROOM_NUM.sub("", str(name).lower().strip())
    return any(n == w or n.endswith(" " + w) for w in ROOM_WORDS)


def goal_kind(name):
    """`room` / `object` —— 写进 seed JSON，指标必须分开报。"""
    return "room" if is_room(name) else "object"


def display_name(obj, house_index=None):
    """物体的**人类可读名**。优先级：house JSON 语义名 > objectId 前缀 > objectType。

    Holodeck 的运行时资产在 THOR 里 objectType 恒为 `Undefined`（卡 22 实测），
    所以 objectType 只能当最后兜底；32 位 hex 一律不算人话（卡 23）。
    """
    oid = str(obj.get("objectId", ""))
    if house_index:
        got = house_index.get(oid) or house_index.get(oid.split("|")[0])
        if got and not _ASSET_HASH.match(got):
            return got
    head = _INST_SUFFIX.sub("", oid.split("|")[0]).strip()
    if head and not _ASSET_HASH.match(head):
        return head
    t = str(obj.get("objectType", "")).strip()
    return t if t and t.lower() != "undefined" else ""


def build_house_index(house):
    """从 Holodeck 的 house JSON 里抽 {object id -> 语义名}。

    ★ 顺序要紧：语义字段（`object_name` / `description` / `id`）**优先于 `assetId`**，
    且 32 位 hex 一律跳过 —— 卡 23 的目标名变成哈希就是栽在这两点上。
    """
    idx = {}
    for o in (house or {}).get("objects", []) or []:
        oid = str(o.get("id", "") or o.get("objectId", ""))
        if not oid:
            continue
        for key in ("object_name", "description", "id", "assetId"):
            v = o.get(key)
            if not isinstance(v, str) or not v.strip():
                continue
            cand = _INST_SUFFIX.sub("", v.split("|")[0]).strip()
            if cand and not _ASSET_HASH.match(cand):
                idx[oid] = cand
                break
    return idx


# ---------------------------------------------------------------------------
# 起法探测：卡 21 已定案，起法 = Holodeck-native。这里保留全部候选以便换机复现。
# ---------------------------------------------------------------------------
def strategies(house, commit_id, local_build, objaverse_dir,
               platform="", gpu_device=None, seg=True, width=512, height=512,
               fov=120.0):
    """按"最可能成功"排序。每项 = (名字, 造 Controller 的函数, 是否还要 CreateHouse)。

    ★ 卡 21 实测：只有带 `ProceduralAssetHookRunner` 的那条能成 —— Holodeck 的房子
    引用 Objaverse 资产 ID，标准 Controller 不认识，得靠 hook runner 运行时编译成
    Unity 资产（日志里那一串 `CreateRuntimeAsset`）。抄自
    `ai2holodeck/generation/utils.py` 的 `get_top_down_frame()`。
    """
    from ai2thor.controller import Controller
    # ★★ 卡 31：显式对齐 SAGE 的相机设定（`process_HM3D_data.py:1101-1105`）。
    #   SAGE: width/height=1280, **hfov=120**, sensor_height=1.5
    #   我们卡 21–30: 256×256、**FOV 用 THOR 默认 90**、高度从没设过。
    #
    #   FOV 这条是设计配套的：SAGE 取 ±120° 三视角，正因为 hfov=120 时
    #   三张图**刚好无缝拼成 360°，零死角**。我们抄了角度没抄 FOV ⇒
    #   3 × 90° = 270°，**每个决策点有 1/4 的方向从来没被拍到**。
    #   这解释了卡 28 的"只有 27–75% 物体可见"和卡 26 holo_1 的 0%。
    base = dict(width=width, height=height, renderDepthImage=False,
                renderInstanceSegmentation=bool(seg), gridSize=0.25,
                fieldOfView=float(fov))
    if platform.lower() in ("cloudrendering", "cloud"):
        # ★ 修 2：headless GPU 后端，不需要 X ⇒ 不用 xvfb-run，绕开 llvmpipe 软件渲染
        from ai2thor.platform import CloudRendering
        base["platform"] = CloudRendering
        if gpu_device is not None:
            base["gpu_device"] = int(gpu_device)
    out = []
    # ★ 卡 37 cont2: RoboTHOR native scenes - no CreateHouse, no format conversion
    if isinstance(house, str) and house.startswith("FloorPlan_"):
        native = dict(base)
        if commit_id:
            native["commit_id"] = commit_id
        out.append(("RoboTHOR native (scene=%s)" % house,
                    lambda: Controller(scene=house, **native), False))
    if commit_id and objaverse_dir:
        from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner
        hook = ProceduralAssetHookRunner(asset_directory=objaverse_dir,
                                         asset_symlink=True, verbose=True)
        out.append(("Holodeck-native (scene dict + ProceduralAssetHookRunner + commit_id)",
                    lambda: Controller(commit_id=commit_id, scene=house,
                                       action_hook_runner=hook, **base), False))
    if commit_id:
        out.append(("procedural+CreateHouse (commit_id)",
                    lambda: Controller(commit_id=commit_id, scene="Procedural", **base), True))
    if local_build:
        out.append(("procedural+CreateHouse (local_executable_path)",
                    lambda: Controller(local_executable_path=local_build,
                                       scene="Procedural", **base), True))
    out.append(("procedural+CreateHouse (ai2thor 默认版本)",
                lambda: Controller(scene="Procedural", **base), True))
    return out


def coverage_deg(fov, n_views=3):
    """三视角的角度覆盖。`fov=120` ⇒ 360°（无死角）；`fov=90` ⇒ 270°（1/4 盲区）。"""
    return min(360.0, float(fov) * n_views)


def _ensure_thor_compat(house):
    """Convert ProcTHOR-10k format to THOR-compatible format in-place."""
    try:
        md = house.get("metadata", {})
        if isinstance(md, dict) and str(md.get("schema", "")) == "0.0.1":
            md["schema"] = "1.0.0"
    except Exception:
        return
    # Fix proceduralParameters
    pp = house.get("proceduralParameters", {})
    if isinstance(pp, dict):
        for key in list(pp.keys()):
            if key == "skyboxId":
                continue
            val = pp[key]
            if isinstance(val, str) and "material" in key.lower():
                pp[key] = {"name": val}
        for ck in ["ceilingColor", "wallColor", "floorColor"]:
            if ck not in pp:
                pp[ck] = {"r": 0.5, "g": 0.5, "b": 0.5}
    # Fix rooms
    for room in house.get("rooms", []):
        for key in list(room.keys()):
            if "material" in key.lower() and isinstance(room[key], str):
                room[key] = {"name": room[key]}
        if "floorMaterial" in room and "wallMaterial" not in room:
            room["wallMaterial"] = {"name": "Drywall", "color": {"r": 0.9, "g": 0.9, "b": 0.9}}
    # Fix doors/windows holePolygon
    for items in [house.get("doors", []), house.get("windows", [])]:
        for item in items:
            if not isinstance(item, dict):
                continue
            hp = item.get("holePolygon")
            if not isinstance(hp, list) or len(hp) < 2:
                bb = item.get("boundingBox", {})
                bbmin = bb.get("min", {"x": 0, "y": 0, "z": 0})
                bbmax = bb.get("max", {"x": 0, "y": 0, "z": 0})
                item["holePolygon"] = [
                    {"x": float(bbmin.get("x", 0)), "y": float(bbmin.get("y", 0)), "z": float(bbmin.get("z", 0))},
                    {"x": float(bbmax.get("x", 0)), "y": float(bbmax.get("y", 0)), "z": float(bbmax.get("z", 0))}
                ]
    # Fix wall/object materials
    for items in [house.get("walls", []), house.get("objects", [])]:
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in list(item.keys()):
                if "material" in key.lower() and isinstance(item[key], str):
                    item[key] = {"name": item[key]}


# ★ SAGE 口径：sensor_height = 1.5 m（`process_HM3D_data.py:1105`，
#   `cfg/eval_goatbench.yaml:26` 同值）。而 THOR 默认 agent 站立时相机在
#   **1.576 m**，高 7.6 cm。`cameraY` 参数在 commit 8524eadd 上被忽略，
#   `standing=False` 会掉到 0.901，`agentMode=stretch` 是 1.4457 —— 都不对。
#   可行解：Teleport 时把 agent 压低这个差值，实测相机正好落在 1.5000，
#   `lastActionSuccess=True`，`instance_detections2D` 正常。
THOR_DEFAULT_CAMERA_Y = 1.576
SAGE_SENSOR_HEIGHT = 1.5
AGENT_Y_OFFSET = SAGE_SENSOR_HEIGHT - THOR_DEFAULT_CAMERA_Y      # −0.076


def _at_sage_height(position):
    """把可达点的 y 压低，使相机落在 SAGE 的 1.5 m。"""
    p = dict(position)
    p["y"] = float(p.get("y", 0.0)) + AGENT_Y_OFFSET
    return p


def probe(house, commit_id, local_build, objaverse_dir, **kw):
    from ai2thor.controller import Controller          # noqa: F401  (提前暴露 import 错误)
    # ★ 卡 36：ProcTHOR-10k 格式转换（schema 0.0.1→1.0.0, material strings→objects）
    _ensure_thor_compat(house)
    for name, make, need_create in strategies(house, commit_id, local_build,
                                              objaverse_dir, **kw):
        print("-" * 72)
        print("尝试起法：%s" % name)
        t0 = time.time()
        c = None
        try:
            c = make()
            if need_create:
                ev = c.step(action="CreateHouse", house=house)
                if not ev.metadata.get("lastActionSuccess", False):
                    raise RuntimeError("CreateHouse 失败：%s"
                                       % ev.metadata.get("errorMessage"))
            ev = c.step(action="GetReachablePositions")
            pts = ev.metadata.get("actionReturn") or []
            if not pts:
                raise RuntimeError("GetReachablePositions 返回空")
            dt = time.time() - t0
            print("  ✅ 成功 ｜ 可达点 %d 个 ｜ 起动耗时 %.1f s" % (len(pts), dt))
            print("  ⇒ **把这一行记进回执**：起法 = %s" % name)
            return {"strategy": name, "n_reachable": len(pts), "startup_s": round(dt, 1)}, c
        except Exception as exc:                        # noqa: BLE001
            print("  ❌ %s: %s" % (type(exc).__name__, str(exc)[:400]))
            try:
                if c is not None:
                    c.stop()
            except Exception:                           # noqa: BLE001
                pass
    return None, None


# ---------------------------------------------------------------------------
# 轨迹：在可达点上建图 → BFS 最短路 → 按步长抽稀
# ---------------------------------------------------------------------------
def _key(p, q=3):
    return (round(p["x"], q), round(p["z"], q))


def build_graph(reachable, grid_size):
    """把 `GetReachablePositions` 的点集连成 8 邻接图。

    THOR 的可达点本身就在 `gridSize` 的规则栅格上，所以"欧氏距离 ≤ grid*1.5"
    正好收进 4 邻接 + 4 对角，且不会跨过不可达格（不可达格根本不在点集里）。
    """
    nodes = {_key(p): p for p in reachable}
    keys = list(nodes)
    r = grid_size * 1.5 + 1e-6
    cell = {}
    for k in keys:
        cell.setdefault((int(k[0] // grid_size), int(k[1] // grid_size)), []).append(k)
    adj = {k: [] for k in keys}
    for k in keys:
        cx, cz = int(k[0] // grid_size), int(k[1] // grid_size)
        for dx in (-2, -1, 0, 1, 2):
            for dz in (-2, -1, 0, 1, 2):
                for k2 in cell.get((cx + dx, cz + dz), ()):
                    if k2 != k and math.hypot(k2[0] - k[0], k2[1] - k[1]) <= r:
                        adj[k].append(k2)
    return nodes, adj


def bfs_dists(adj, src):
    """从 src 出发的跳数（BFS）。栅格上跳数与测地距离单调一致。"""
    dist = {src: 0}
    dq = collections.deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist


def shortest_path(adj, src, dst):
    """BFS 最短路，返回 key 列表；不可达返回 []。相邻元素必然是图上的邻居。"""
    if src == dst:
        return [src]
    prev = {src: None}
    dq = collections.deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v in prev:
                continue
            prev[v] = u
            if v == dst:
                path = [v]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            dq.append(v)
    return []


def house_health(reachable, grid_size=0.25, min_reachable=60, min_main_frac=0.80):
    """★ 修 4：渲图前的房子健康闸门。卡 22 的 `scene_3` 只有 1 个可达点。"""
    n = len(reachable)
    if n == 0:
        return {"ok": False, "n_reachable": 0, "main_frac": 0.0,
                "why": "GetReachablePositions 返回空"}
    _nodes, adj = build_graph(reachable, grid_size)
    seen, best = set(), 0
    for k in adj:
        if k in seen:
            continue
        comp = bfs_dists(adj, k)
        seen |= set(comp)
        best = max(best, len(comp))
    frac = best / float(n)
    why = []
    if n < min_reachable:
        why.append("可达点 %d < %d" % (n, min_reachable))
    if frac < min_main_frac:
        why.append("主连通块 %.1f%% < %.0f%%" % (100 * frac, 100 * min_main_frac))
    return {"ok": not why, "n_reachable": n, "main_frac": round(frac, 4),
            "why": "；".join(why) or "健康"}


def _thin(path_keys, step_m):
    """按弧长抽稀：保留起点、每累计 step_m 取一个、**永远保留终点**。"""
    if len(path_keys) <= 2:
        return list(path_keys)
    out, acc = [path_keys[0]], 0.0
    for a, b in zip(path_keys, path_keys[1:]):
        acc += math.hypot(b[0] - a[0], b[1] - a[1])
        if acc >= step_m - 1e-9 and b != path_keys[-1]:
            out.append(b)
            acc = 0.0
    out.append(path_keys[-1])
    return out


def plan_trajectory(reachable, goal_xz, grid_size=0.25, seed=0, step_m=1.0,
                    goal_radius_m=1.5, start=None, min_points=4, terminal=None,
                    terminal_must_be_closest=False):
    """起点 → 目标物体的最短路，抽稀成渲图点列。

    终点 = 离目标最近的可达点，**超出 `goal_radius_m` 直接抛异常**（不静默凑合）；
    起点在"离目标最远的那 25%"里按 seed 取（轨迹够长才有 Z<Y 的干扰项可选）。
    """
    if len(reachable) < 2:
        raise RuntimeError("可达点太少：%d" % len(reachable))
    nodes, adj = build_graph(reachable, grid_size)
    keys = list(nodes)

    if terminal is not None:
        # ★ 卡 27：终点由"确实看得见目标"的位姿给定，**不再用欧氏最近点**
        dst = min(keys, key=lambda k: math.hypot(k[0] - terminal[0], k[1] - terminal[1]))
        d_goal = math.hypot(dst[0] - goal_xz[0], dst[1] - goal_xz[1])
    else:
        dst = min(keys, key=lambda k: math.hypot(k[0] - goal_xz[0], k[1] - goal_xz[1]))
        d_goal = math.hypot(dst[0] - goal_xz[0], dst[1] - goal_xz[1])
        if d_goal > goal_radius_m:
            raise RuntimeError("目标物体周围 %.2f m 内没有可达点（最近 %.2f m）"
                               "——换一个目标" % (goal_radius_m, d_goal))

    if terminal is not None and terminal_must_be_closest:
        # A visible terminal can sit slightly farther from the object than an
        # occluded point which the unconstrained shortest path crosses first.
        # Such a path approaches the answer and then retreats, making target_idx
        # scientifically false.  Remove strictly closer nodes before planning;
        # the final visible pose is then the closest point on the trajectory.
        allowed = {k for k in keys
                   if math.hypot(k[0] - goal_xz[0], k[1] - goal_xz[1])
                   >= d_goal - 1e-6}
        allowed.add(dst)
        adj = {k: [v for v in vs if v in allowed]
               for k, vs in adj.items() if k in allowed}
        keys = [k for k in keys if k in allowed]

    if start is not None:
        src = min(keys, key=lambda k: math.hypot(k[0] - start[0], k[1] - start[1]))
    else:
        dist = bfs_dists(adj, dst)
        far = sorted((k for k in keys if k in dist), key=lambda k: (-dist[k], k))
        far = far[:max(1, len(far) // 4)]            # 最远的 25%
        src = far[seed % len(far)]

    path = shortest_path(adj, src, dst)
    if not path:
        raise RuntimeError("起点到目标不连通（主连通块之外）")
    thin = _thin(path, step_m)
    if len(thin) < min_points:
        raise RuntimeError("轨迹太短：抽稀后 %d 点 < %d（房子太小或 --step-m 太大）"
                           % (len(thin), min_points))
    arc = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
    return [nodes[k] for k in thin], {
        "n_reachable": len(keys), "n_path_nodes": len(path), "n_points": len(thin),
        "path_len_m": round(arc, 2),
        "euclid_m": round(math.hypot(dst[0] - src[0], dst[1] - src[1]), 2),
        "goal_dist_m": round(d_goal, 2)}


def sample_points_SCANGRID_DEPRECATED(reachable, n):
    """⚠ 卡 21 的错误做法：按 (x,z) 排序等间隔取点。**只给自测做回归对照，别用。**"""
    if not reachable:
        return []
    pts = sorted(reachable, key=lambda p: (round(p["x"], 3), round(p["z"], 3)))
    if len(pts) <= n:
        return pts
    step = len(pts) / float(n)
    return [pts[int(i * step)] for i in range(n)]


def yaw_towards(a, b):
    """从 a 看向 b 的偏航角（度，AI2-THOR 的 y 轴旋转）。"""
    return math.degrees(math.atan2(b["x"] - a["x"], b["z"] - a["z"])) % 360.0


# ---------------------------------------------------------------------------
# 标注
# ---------------------------------------------------------------------------
def goal_candidates(objects, house_index=None, kind="object"):
    """所有能当导航目标的物体，**确定性排序**（按 objectId）。"""
    cand = []
    for o in objects:
        if not o.get("position"):
            continue
        name = display_name(o, house_index)
        if not name or is_structural(name) or name.lower() == "undefined":
            continue
        k = goal_kind(name)
        if kind != "any" and k != kind:
            continue
        cand.append({"objectId": o["objectId"], "objectType": o.get("objectType", ""),
                     "name": name, "goal_kind": k, "position": o["position"]})
    cand.sort(key=lambda g: g["objectId"])
    return cand


def corpus_house_id(corpus_root, house, house_path=""):
    """Resolve the exact content hash recorded in ``corpus/manifest.jsonl``.

    RoboTHOR scenes are represented by JSON stubs whose ``scene`` field names the
    built-in scene.  File-backed houses are resolved by their content hash.  There
    is deliberately no empty-string/path-hash fallback: a missing corpus record is
    a hard data-lineage error.
    """
    if not corpus_root:
        raise RuntimeError("render requires --corpus; house_id must come from manifest.jsonl")
    manifest = os.path.join(corpus_root, "manifest.jsonl")
    if not os.path.isfile(manifest):
        raise RuntimeError("corpus manifest not found: %s" % manifest)
    with open(manifest, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]

    if isinstance(house, str) and house.startswith("FloorPlan_"):
        matches = []
        for rec in records:
            path = os.path.join(corpus_root, "houses", str(rec.get("file", "")))
            if not os.path.isfile(path) or not path.endswith(".json"):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    payload = json.load(fh)
            except (OSError, ValueError):
                continue
            if payload.get("scene") == house:
                matches.append(str(rec.get("hash", "")))
    else:
        if not house_path or not os.path.isfile(house_path):
            raise RuntimeError("file-backed house is missing: %s" % house_path)
        h = hashlib.sha256()
        with open(house_path, "rb") as fh:
            for block in iter(lambda: fh.read(65536), b""):
                h.update(block)
        digest = h.hexdigest()[:12]
        matches = [str(rec.get("hash", "")) for rec in records
                   if str(rec.get("hash", "")) == digest]

    matches = sorted(set(value for value in matches if value))
    if len(matches) != 1:
        raise RuntimeError("expected exactly one corpus hash for %s, got %s"
                           % (house if isinstance(house, str) else house_path, matches))
    return matches[0]


def goal_visible_at(c, point, goal, house_index=None):
    """把相机放到 point、朝向 goal，**问模拟器看不看得见**。返回 (bool, yaw, 依据)。

    ★ 卡 27 的核心：判据不再是"离得近"，而是"**真的拍到了**"。
    优先用 seg 标签 —— 那正是我们落盘进 `all_2d_labels` 的东西，
    **判据必须和产物是同一个量**（卡 15 的老教训）。
    """
    # ★ Ubuntu 2026-08-13 实测：GetReachablePositions 回填的坐标带浮点噪声
    # （如 3.4998257... 而非 3.5），严格网格校验下 Teleport 100% lastActionSuccess=False，
    # 帧停在上一个位姿——不加 forceAction 整个 scan/render 都在读同一张错的帧。
    yaw = yaw_towards(point, {"x": goal["position"]["x"], "z": goal["position"]["z"]})
    e = c.step(action="Teleport", position=_at_sage_height(point),
               rotation=dict(x=0, y=yaw % 360.0, z=0), horizon=0, forceAction=True)
    # ★ BUG（卡 27 自查）：Teleport 失败时 metadata/帧还停在**上一个位姿**，
    #   直接读就会把别处看到的东西算到这个点头上 ⇒ 必须先确认动作成功。
    if not (e.metadata or {}).get("lastActionSuccess", True):
        return False, yaw, "teleport-failed"
    dets = getattr(e, "instance_detections2D", None)
    # ⚠ 必须用 `is not None`：**空 dict 是"seg 开着但这一帧啥也没检测到"**
    #   （对着白墙就是这样），不是"seg 拿不到"。写成 `if dets:` 会让空帧掉到
    #   metadata 兜底 —— 那正是同一个假阳性的另一半，自测里钉住了。
    if dets is not None:
        # ★★ BUG（Ubuntu 卡 27 A0 发现，实测证据 holo_2 seed_1）：
        #   原来 seg 未命中时会**继续往下**掉到 `metadata.visible` 兜底，
        #   而它在 1.5 m 内恒为真 ⇒ 0.7 m 处的挂画被判"看得见"，
        #   渲完 30 张图一次没拍到。**seg 开着时它就是真值，没命中就是没命中。**
        # Bind visibility to the exact instance.  Matching only the display name
        # lets a different Apple/Mug instance make the requested goal look visible.
        if str(goal["objectId"]) in {str(oid) for oid in dets}:
            return True, yaw, "seg"
        return False, yaw, "seg-no-hit"
    # ⚠ 只有 seg 整个拿不到时才用这条兜底：THOR 的 `visible` 只在
    #   `visibilityDistance`（默认 1.5 m）内为真，5 m 外满屏的电视也报 False。
    for o in (e.metadata or {}).get("objects", []):
        if o.get("objectId") == goal["objectId"]:
            return bool(o.get("visible")), yaw, "metadata.visible(≤1.5m 量程)"
    return False, yaw, "none"


def find_view_pose(c, goal, reachable, house_index=None,
                   max_view_dist_m=8.0, max_poses=16):
    """在可达点里找一个**真的看得见目标**的位姿。

    ★ 卡 26 的病根：原来终点 = **欧氏最近的可达点**，而"欧氏近、测地远"
    正是本项目研究的 **decoy 结构**（`idea.md §9.3`）—— 隔着一堵墙的 1.5 m
    什么也看不见。卡 26 实测 16 个 seed 里 14 个的目标一次都没被拍到，
    标签并集只有 4–7 个且**全是厨房/卧室/卫生间的小件**，客厅一次没进。
    """
    gx, gz = goal["position"]["x"], goal["position"]["z"]
    cand = [p for p in reachable
            if math.hypot(p["x"] - gx, p["z"] - gz) <= max_view_dist_m]
    cand.sort(key=lambda p: math.hypot(p["x"] - gx, p["z"] - gz))
    for p in cand[:max_poses]:
        ok, yaw, how = goal_visible_at(c, p, goal, house_index)
        if ok:
            return {"point": p, "yaw": yaw, "how": how,
                    "dist_m": round(math.hypot(p["x"] - gx, p["z"] - gz), 2),
                    "n_tried": cand.index(p) + 1}
    return None


def render_goal_image(c, goal, reachable, out_path, exclude_view=None,
                      house_index=None, min_bearing_sep_deg=60.0,
                      max_view_dist_m=4.0, max_poses=24):
    """渲 image-goal 那张图。

    ★ **不能直接复用终点正前那张。** 评测端的目标图来自 GOAT 自带的
    `view_points`，与智能体的接近路线无关（`logger_goatbench.py:526-533`）；
    若我们拿终点图当目标图，题目就退化成"找一张和给定图一模一样的图"，
    模型不用理解物体也能做对，训出来的东西在评测里用不上。

    做法：在目标 `max_view_dist_m` 内的可达点里，挑一个**相对目标的方位角与终点
    位姿差 ≥ min_bearing_sep_deg** 的点，正对目标渲一张。找不到就退回任意
    可见位姿（并在返回里标 `bearing_sep_deg`，让退化情况可被统计，而不是静默）。

    返回 dict 或 None（一个可见位姿都没有）。
    """
    from PIL import Image
    gx, gz = goal["position"]["x"], goal["position"]["z"]

    def bearing(p):
        return math.degrees(math.atan2(p["x"] - gx, p["z"] - gz)) % 360.0

    base = bearing(exclude_view["point"]) if exclude_view else None

    def sep(p):
        if base is None:
            return 180.0
        d = abs(bearing(p) - base) % 360.0
        return min(d, 360.0 - d)

    cand = [p for p in reachable
            if math.hypot(p["x"] - gx, p["z"] - gz) <= max_view_dist_m]
    # 先按"方位角够开"分组，组内按距离近的优先
    far = sorted([p for p in cand if sep(p) >= min_bearing_sep_deg],
                 key=lambda p: math.hypot(p["x"] - gx, p["z"] - gz))
    near = sorted([p for p in cand if sep(p) < min_bearing_sep_deg],
                  key=lambda p: -sep(p))
    for p in (far + near)[:max_poses]:
        ok, yaw, how = goal_visible_at(c, p, goal, house_index)
        if not ok:
            continue
        e = c.step(action="Teleport", position=_at_sage_height(p),
                   rotation=dict(x=0, y=yaw, z=0), horizon=0, forceAction=True)
        if not (e.metadata or {}).get("lastActionSuccess", True) or e.frame is None:
            continue
        Image.fromarray(e.frame).save(out_path)
        boxes = seg_boxes(getattr(e, "instance_detections2D", None), house_index)
        return {"point": p, "yaw": round(yaw, 2), "how": how,
                "dist_m": round(math.hypot(p["x"] - gx, p["z"] - gz), 2),
                "bearing_sep_deg": round(sep(p), 1),
                "distinct_from_terminal": bool(sep(p) >= min_bearing_sep_deg),
                "goal_in_frame": goal["name"] in boxes}
    return None


def scan_visible_objects(c, reachable, house_index=None, n_scan=40,
                         yaws=(0.0, 120.0, 240.0)):
    """**把搜索反过来**：先扫一遍房子，看看到底哪些物体是看得见的。

    ★ 卡 28 改法。卡 27 是"挑一个目标 → 找能看见它的位姿"，代价 O(候选 × 位姿)，
    而且候选上限 12 太小 —— holo_1 12 个全不可见就直接抛异常了。
    反过来做只要 O(扫描点)：站 `n_scan` 个可达点、各转 3 个朝向、记下 seg 报了什么。

    好处有三：
      1. **不会失败** —— 只要房子里有任何东西看得见，就一定能挑出目标；
      2. 顺带白拿一个房子级的事实：**多少物体是从任何地方都看不见的**；
      3. 与 SAGE 在 HM3D 上的做法同构（`process_HM3D_data.py` 的 `best_object`
         也是"先走路、再看终点拍到了什么"）。

    返回 ({name: [{"point","yaw"}]}, 扫了几个点)。
    """
    pts = sample_scan_points(reachable, n_scan)
    vis = {}
    for p in pts:
        for y in yaws:
            e = c.step(action="Teleport", position=_at_sage_height(p),
                       rotation=dict(x=0, y=y % 360.0, z=0), horizon=0, forceAction=True)
            if not (e.metadata or {}).get("lastActionSuccess", True):
                continue
            dets = getattr(e, "instance_detections2D", None)
            for oid in (dets or {}):
                name = display_name({"objectId": oid}, house_index)
                if not name or is_structural(name) or is_room(name):
                    continue
                vis.setdefault(name, []).append(
                    {"point": p, "yaw": y, "object_id": str(oid)})
    return vis, len(pts)


def sample_scan_points(reachable, n):
    """在可达点里等间隔取 n 个（确定性）。只用于**扫描**，不是轨迹。"""
    if not reachable:
        return []
    pts = sorted(reachable, key=lambda p: (round(p["x"], 3), round(p["z"], 3)))
    if len(pts) <= n:
        return pts
    step = len(pts) / float(n)
    return [pts[int(i * step)] for i in range(n)]


def choose_goal_and_view(c, objects, reachable, house_index=None, seed=0,
                         kind="object", max_candidates=12, max_view_dist_m=8.0,
                         max_poses=16, vis_map=None, n_scan=40,
                         requested_category="", category_priority=(),
                         allowed_names=None):
    """挑一个**确实看得见**的目标，并给出终点位姿。

    先扫描（或复用 `vis_map`）→ 与候选物体求交 → 按 seed 轮换挑一个 →
    在它被看见过的位姿里挑离它最近的、并**朝向它复核一次**（终点正前那张
    是 Memory 题的答案，必须正对着目标）。

    一个都挑不出 ⇒ 抛异常，**绝不静默退回看不见的目标**
    （卡 24–26 那批数据就是这么来的）。
    """
    cand = goal_candidates(objects, house_index, kind)
    if not cand:
        raise RuntimeError("场景里没有 kind=%s 的可用目标" % kind)
    if vis_map is None:
        vis_map, _n = scan_visible_objects(c, reachable, house_index, n_scan)

    usable = [g for g in cand
              if any(str(p.get("object_id", "")) == str(g["objectId"])
                     for p in vis_map.get(g["name"], []))]
    stat = {"n_candidates": len(cand), "n_visible_candidates": len(usable),
            "frac_visible": round(len(usable) / max(len(cand), 1), 4),
            "n_names_seen": len(vis_map)}
    if not usable:
        raise RuntimeError(
            "扫描后**没有一个候选目标是看得见的**（候选 %d，扫到的名字 %d 个：%s）"
            " —— 把这行回传，这是关于这栋房子的事实，不是代码问题"
            % (len(cand), len(vis_map), sorted(vis_map)[:12]))

    # ★ description 目标只能取"在 Holodeck 规格里有唯一描述"的那些物体
    #   （goal_specs.usable_description_goals）。挡不住就会出现"说找那个米色沙发
    #   而房里有两个"的病态题目。
    if allowed_names is not None:
        allow = {str(n).casefold() for n in allowed_names}
        before = len(usable)
        usable = [g for g in usable if g["name"].casefold() in allow]
        stat["n_allowed_visible"] = len(usable)
        if not usable:
            raise RuntimeError(
                "没有一个「可见目标」同时具备唯一描述（可见 %d 个：%s；"
                "有唯一描述的 %d 个：%s）"
                % (before, sorted({g["name"] for g in cand if g["name"] in vis_map})[:10],
                   len(allow), sorted(allow)[:10]))

    requested = str(requested_category or "").strip().casefold()
    if requested:
        usable = [g for g in usable if g["name"].casefold() == requested]
        if not usable:
            available = sorted({g["name"] for g in cand if g["name"] in vis_map})
            raise RuntimeError("requested objectgoal %r is not visibly reachable; available=%s"
                               % (requested_category, available))
    elif category_priority:
        rank = {str(name).casefold(): i for i, name in enumerate(category_priority)}
        usable.sort(key=lambda g: (rank.get(g["name"].casefold(), len(rank)),
                                   g["name"].casefold(), g["objectId"]))
        best_rank = rank.get(usable[0]["name"].casefold(), len(rank))
        chosen_name = usable[0]["name"].casefold()
        usable = [g for g in usable
                  if rank.get(g["name"].casefold(), len(rank)) == best_rank
                  and g["name"].casefold() == chosen_name]

    usable.sort(key=lambda g: g["objectId"])
    tried = []
    for i in range(len(usable)):
        g = usable[(seed + i) % len(usable)]
        gx, gz = g["position"]["x"], g["position"]["z"]
        view = find_view_pose(c, g, reachable, house_index,
                              max_view_dist_m=max_view_dist_m,
                              max_poses=max_poses)
        if view is not None:
            tried.append({"name": g["name"], "ok": True,
                          "dist_m": view["dist_m"]})
            return g, view, dict(stat, tried=tried)
        # 扫描时斜着能看到、正对着反而被挡（近距离常见）⇒ 换下一个
        tried.append({"name": g["name"], "ok": False, "why": "正对时被挡"})
    raise RuntimeError("有 %d 个候选在扫描里可见，但**正对着都拍不到** —— "
                       "回传 tried：%s" % (len(usable), tried[:8]))


def pick_goal_object(objects, seed=0, house_index=None, kind="object"):
    """从 THOR 的 `metadata["objects"]` 里挑一个导航目标。

    按 `display_name()` 挑、按名字排结构件，**不看 objectType，也不依赖
    pickupable / receptacle**（运行时资产上这两个标志不可靠）。

    `kind`：`object`（只挑实物，默认）/ `room`（只挑房间）/ `any`（都要）。
    ★ 卡 24：房间目标不是错的，但 `Where can I find bathroom?` 与 ObjectNav
    **是两种任务**，静默混在一起会让 SR/SPL 没法解释 ⇒ 显式选择 + 落盘标记。
    确定性：按 objectId 排序后按 seed 取模。
    """
    cand = []
    for o in objects:
        if not o.get("position"):
            continue
        name = display_name(o, house_index)
        if not name or is_structural(name) or name.lower() == "undefined":
            continue
        k = goal_kind(name)
        if kind != "any" and k != kind:
            continue
        cand.append((o, name, k))
    if not cand:
        raise RuntimeError("场景里没有 kind=%s 的可用目标（结构件/Undefined 已排除）" % kind)
    cand.sort(key=lambda t: str(t[0].get("objectId", "")))
    o, name, k = cand[seed % len(cand)]
    return {"objectId": o["objectId"], "objectType": o.get("objectType", ""),
            "name": name, "goal_kind": k, "position": o["position"]}


def project_labels(objects, cam_xyz, yaw_deg, fov_deg, width, height,
                   max_dist_m=8.0, house_index=None):
    """★ 修 3：把物体 3D 位置投影到相机平面，得到 {name: (cx, cy)}（归一化）。

    零渲染开销 —— 代价是**没有遮挡判断**（墙后的物体也会算进来）。
    所以必须用 `--compare-labels` 与 `instance_detections2D` 真值核对一致率。

    THOR 约定：y 轴向上；yaw=0 朝 +z，顺时针增大（yaw=90 朝 +x）。
    """
    ry = math.radians(yaw_deg)
    fwd = (math.sin(ry), math.cos(ry))          # yaw=0 → (0,1)=+z ✓
    rgt = (math.cos(ry), -math.sin(ry))         # yaw=0 → (1,0)=+x ✓
    th = math.tan(math.radians(fov_deg) / 2.0)  # THOR 的 fieldOfView 是**垂直** FOV
    aspect = float(width) / float(height)
    out = {}
    for o in objects:
        p = o.get("position")
        if not p:
            continue
        name = display_name(o, house_index)
        if not name or is_structural(name) or is_room(name):
            continue                     # ★ 卡 24：房间占位节点不是视觉检测
        dx, dy, dz = p["x"] - cam_xyz[0], p["y"] - cam_xyz[1], p["z"] - cam_xyz[2]
        f = dx * fwd[0] + dz * fwd[1]
        if f <= 1e-3 or math.hypot(dx, dz) > max_dist_m:
            continue                             # 在身后或太远
        r = dx * rgt[0] + dz * rgt[1]
        cx = 0.5 + (r / f) / (2.0 * th * aspect)
        cy = 0.5 - (dy / f) / (2.0 * th)
        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
            out[name] = (cx, cy)                 # 同名取最后一个，够用
    return out


def seg_boxes(dets, house_index=None):
    """{name: (x1, y1, x2, y2)} —— 与 `seg_labels` 同源，但保留框而不是只留中心。

    `Object 0` 裁图要用框。名字口径与 `seg_labels` 完全一致（同一套过滤），
    否则会出现"标签里有、裁图裁不到"的错位。
    """
    out = {}
    for oid, box in sorted((dets or {}).items()):
        name = display_name({"objectId": oid}, house_index)
        if not name or is_structural(name) or is_room(name):
            continue
        out[name] = tuple(float(v) for v in box)
    return out


def pick_crop_object(boxes, goal_name):
    """这张图里 `Object 0` 该裁谁。

    ★ 目标可见就必须裁目标 —— 终点正前那张是 Memory 题的答案，`Object 0` 就是
    导航目标本身，答错物体在评测里等于走错地方（补丁 0005 按 −0.5 计）。
    目标不在画面里，就取面积最大的那个，当干扰项。
    """
    if goal_name and goal_name in boxes:
        return goal_name, boxes[goal_name]
    if not boxes:
        return None, None
    name = max(sorted(boxes), key=lambda n: ((boxes[n][2] - boxes[n][0])
                                             * (boxes[n][3] - boxes[n][1])))
    return name, boxes[name]


def save_object_crop(frame, box, path, pad_px=8, min_px=16):
    """按框裁图存盘。框太小就外扩到 `min_px`，避免裁出 1×1 的糊块。"""
    from PIL import Image
    h, w = frame.shape[0], frame.shape[1]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w = max((x2 - x1) / 2.0 + pad_px, min_px / 2.0)
    half_h = max((y2 - y1) / 2.0 + pad_px, min_px / 2.0)
    x1 = int(max(0, round(cx - half_w)))
    y1 = int(max(0, round(cy - half_h)))
    x2 = int(min(w, round(cx + half_w)))
    y2 = int(min(h, round(cy + half_h)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    Image.fromarray(frame[y1:y2, x1:x2]).save(path)
    return True


def seg_labels(dets, width, height, house_index=None):
    """从 THOR 的 `instance_detections2D` 取 {name: (cx, cy)}（归一化）。"""
    out = {}
    for oid, box in sorted((dets or {}).items()):
        name = display_name({"objectId": oid}, house_index)
        if not name or is_structural(name) or is_room(name):
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        out[name] = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
    return out


def scene_graph_text(centers, eps=0.05):
    """照抄 SAGE 的 2D 方位图（`process_HM3D_data.py:541-596`），**逐字同义**。

    入参改成 {name: (cx, cy)}（归一化），来源可以是 seg 也可以是投影。
    注意 SAGE 那里图像 y 轴向下，dy>0 = "down" 却描述成 "above"（它把主客体调了个个）。
    """
    infos = sorted(centers.items())
    graph = {}
    for i, (li, (xi, yi)) in enumerate(infos):
        graph.setdefault(li, {})
        for j, (lj, (xj, yj)) in enumerate(infos):
            if i == j:
                continue
            dx, dy = xj - xi, yj - yi
            if max(abs(dx), abs(dy)) <= eps:
                d = "same"
            elif abs(dx) >= abs(dy):
                d = "right" if dx > 0 else "left"
            else:
                d = "down" if dy > 0 else "up"
            graph[li][lj] = d

    word = {"right": "to the left of", "left": "to the right of",
            "down": "above", "up": "below", "same": "at the same position as"}
    desc = ['"%s" is %s the "%s"' % (s, word[r], o)
            for s, rel in graph.items() for o, r in rel.items() if r in word]
    if not desc:
        return ""
    sents = [desc[0] + "."] + [d[0].upper() + d[1:] + "." for d in desc[1:]]
    return "The spatial relationship where " + " ".join(sents)


def label_agreement(proj, seg):
    """投影法 vs seg 真值的一致率（IoU / 召回 / 精确）。`--compare-labels` 用。"""
    a, b = set(proj), set(seg)
    inter = a & b
    return {"n_proj": len(a), "n_seg": len(b), "n_both": len(inter),
            "iou": round(len(inter) / max(len(a | b), 1), 4),
            "recall": round(len(inter) / max(len(b), 1), 4),
            "precision": round(len(inter) / max(len(a), 1), 4),
            "only_proj": sorted(a - b)[:8], "only_seg": sorted(b - a)[:8]}


# ---------------------------------------------------------------------------
def render_to_sage(c, out_root, scene_id, seed, house=None, house_path=None, step_m=1.0,
                   goal_radius_m=1.5, grid_size=0.25, objectgoal="",
                   label_mode="project", compare_labels=False,
                   min_reachable=60, min_main_frac=0.80, kind="object",
                   face_goal_at_end=True, max_view_dist_m=8.0, max_poses=16,
                   vis_map=None, n_scan=40, house_id="", category_priority=(),
                   expected_width=512, expected_height=512, expected_fov=120.0,
                   goal_format="objectgoal", assets_root=""):
    """渲图并落成 NavDataset 要的目录树。返回 (seed_dict, 统计)。"""
    from PIL import Image
    from . import goal_specs
    if goal_format not in goal_specs.FORMATS:
        raise RuntimeError("未知 goal_format %r（可选 %s）"
                           % (goal_format, list(goal_specs.FORMATS)))
    if not house_id:
        raise RuntimeError("house_id is required and must be a corpus manifest hash")
    hidx = build_house_index(house) if (house and not isinstance(house, str)) else {}

    # description 目标必须先过唯一性闸门；把合格的名字交给选目标那一步。
    # 描述来自 objathor 的 annotations.json.gz（按 assetId），不是 Holodeck 的
    # object_selection_plan —— 后者只覆盖 floor/wall，而 seg 只报小物件，交集为 0。
    desc_by_name, allowed_names = {}, None
    if goal_format == "description":
        if isinstance(house, str) or not house:
            raise RuntimeError("description 目标需要 house JSON（要按 assetId 取标注）")
        if not assets_root:
            raise RuntimeError("description 目标需要 --objaverse-dir（annotations.json.gz 在那）")
        desc_by_name, _rej = goal_specs.describe_by_asset(house, assets_root)
        allowed_names = set(desc_by_name)
        if not allowed_names:
            raise RuntimeError("这栋房子没有任何具备唯一描述的物体 —— 出不了 description 题")
    ev = c.step(action="GetReachablePositions")
    reachable = ev.metadata.get("actionReturn") or []

    health = house_health(reachable, grid_size, min_reachable, min_main_frac)
    if not health["ok"]:
        raise RuntimeError("房子没过健康闸门：%s" % health["why"])

    objs = ev.metadata.get("objects", [])
    # ★ 卡 27：目标 + 终点位姿一起选 —— 判据是"模拟器确认看得见"，不是"欧氏近"
    goal, view, gdiag = choose_goal_and_view(
        c, objs, reachable, house_index=hidx, seed=seed, kind=kind,
        max_view_dist_m=max_view_dist_m, max_poses=max_poses,
        vis_map=vis_map, n_scan=n_scan, requested_category=objectgoal,
        category_priority=category_priority, allowed_names=allowed_names)
    pts, tinfo = plan_trajectory(reachable, (goal["position"]["x"], goal["position"]["z"]),
                                 grid_size=grid_size, seed=seed, step_m=step_m,
                                 goal_radius_m=goal_radius_m,
                                 terminal=(view["point"]["x"], view["point"]["z"]),
                                 terminal_must_be_closest=True)
    tinfo["terminal_must_be_closest"] = True
    tinfo["view_dist_m"] = view["dist_m"]
    tinfo["view_how"] = view["how"]
    tinfo["goal_candidates_tried"] = gdiag["tried"]
    # ★ 卡 28：房子级事实 —— 有多少候选物体是"从任何地方都看不见"的
    tinfo["n_candidates"] = gdiag["n_candidates"]
    tinfo["n_visible_candidates"] = gdiag["n_visible_candidates"]
    tinfo["frac_visible_candidates"] = gdiag["frac_visible"]

    seed_dir = os.path.join(out_root, "eps_%s" % scene_id, "seed_%d" % seed)
    os.makedirs(seed_dir, exist_ok=True)

    # ★ image-goal 那张图先渲：它要挑一个**与终点方位角差 ≥60°** 的视角，
    #   不能是终点正前那张（否则题目退化成"找一模一样的图"）。
    goal_image = None
    if goal_format == "imagegoal":
        goal_image = render_goal_image(
            c, goal, reachable, os.path.join(seed_dir, "image_goal.png"),
            exclude_view=view, house_index=hidx)
        if goal_image is None:
            raise RuntimeError("渲不出 image goal —— 目标在近处所有可达点上都不可见")

    points, n_img, agree, goal_seen, t0 = [], 0, [], [], time.time()
    observed_fovs, camera_ys = [], []
    n_crop, n_crop_is_goal = 0, 0
    for ix, p in enumerate(pts):
        # ★ 朝向 = 最短路上的下一步（照抄 process_HM3D_data.py:705-707）。
        if ix < len(pts) - 1:
            base_yaw = yaw_towards(p, pts[ix + 1])
        elif face_goal_at_end:
            # ★★ 卡 26 修：**终点朝向目标物体**，不是沿用行进方向。
            #   卡 25 实测：16 个 seed 里 14 个的目标在全部 24–30 张图里一次都没出现，
            #   而终点按构造就在目标 1.5 m 内 —— 因为镜头正朝着"走过来的方向"，
            #   目标在身后。而终点那张正前图**正是 Memory 题的答案**
            #   （`nav_dataset.py:360-372`），且这类样本占全部样本的一半
            #   （target 被上采样 `len−3` 份）。⇒ 一半的训练数据在问
            #   "哪张图里有电视"，而没有一张图里有电视。
            base_yaw = yaw_towards(p, {"x": goal["position"]["x"],
                                       "z": goal["position"]["z"]})
        else:
            base_yaw = yaw_towards(pts[ix - 1], p) if len(pts) > 1 else 0.0
        point_dir = os.path.join(seed_dir, "point_%d" % ix)
        os.makedirs(point_dir, exist_ok=True)
        views = []
        for deg, suffix in ROTATIONS:
            yaw = (base_yaw + deg) % 360.0
            e = c.step(action="Teleport", position=_at_sage_height(p),
                       rotation=dict(x=0, y=yaw, z=0), horizon=0, forceAction=True)
            if not (e.metadata or {}).get("lastActionSuccess", True):
                raise RuntimeError("Teleport 失败 (point %d, deg %d)：%s"
                                   % (ix, deg, (e.metadata or {}).get("errorMessage")))
            # ★ 相机必须在【智能体所站表面】上方 SAGE 的 1.5 m —— 渲第一帧核一次。
            #   ⚠ 不能按**绝对 y** 断言：不少 Holodeck 房子的可行走面不在 y=0
            #   （实测有整片可达点落在 y=1.532，而 floorPolygon 写的是 0）。
            #   正确不变量是 camera.y − 原始可达点.y == 0.675 − 0.076 = 0.599。
            if ix == 0 and deg == ROTATIONS[0][0]:
                cam_y = ((e.metadata or {}).get("cameraPosition") or {}).get("y")
                want = THOR_DEFAULT_CAMERA_Y - 0.901 + AGENT_Y_OFFSET   # 0.599
                got = None if cam_y is None else cam_y - float(p.get("y", 0.0))
                if got is None or abs(got - want) > 0.01:
                    raise RuntimeError(
                        "相机相对可达点高 %.4f ≠ 期望 %.4f（绝对 camera.y=%s，可达点 y=%s）"
                        " —— THOR 默认值可能变了，重新标定 THOR_DEFAULT_CAMERA_Y"
                        % (got if got is not None else -1, want, cam_y, p.get("y")))
            if e.frame is None:
                raise RuntimeError("Teleport 后没有 frame（point %d, deg %d）" % (ix, deg))
            fname = "point_%d%s.png" % (ix, suffix)
            Image.fromarray(e.frame).save(os.path.join(point_dir, fname))
            h, w = e.frame.shape[0], e.frame.shape[1]
            if (w, h) != (int(expected_width), int(expected_height)):
                raise RuntimeError("render size %dx%d != expected %dx%d"
                                   % (w, h, expected_width, expected_height))

            cam = e.metadata.get("cameraPosition") or {}
            cam_xyz = (cam.get("x", p["x"]), cam.get("y", p["y"] + 0.675),
                       cam.get("z", p["z"]))
            fov = float(e.metadata.get("fov", 90.0) or 90.0)
            if abs(fov - float(expected_fov)) > 1e-3:
                raise RuntimeError("render FOV %.3f != expected %.3f"
                                   % (fov, expected_fov))
            observed_fovs.append(fov)
            if "y" in cam:
                camera_ys.append(float(cam["y"]))
            proj = project_labels(e.metadata.get("objects", objs), cam_xyz, yaw,
                                  fov, w, h, house_index=hidx)
            segc = seg_labels(getattr(e, "instance_detections2D", None), w, h, hidx) \
                if (label_mode == "seg" or compare_labels) else {}
            if compare_labels:
                agree.append(label_agreement(proj, segc))
            centers = segc if label_mode == "seg" else proj

            # ★ 每张图都配一个 Object 0 裁图 —— 评测端每张 Memory 图都带
            #   `Object j: <class>` + 裁图，训练不带就凑不出可解析的答案格式
            #   （补丁 0004/0005）。目标可见就裁目标，否则裁最大的那个当干扰。
            vdict = {"filename": fname, "rotation_deg": deg, "yaw": round(yaw, 2),
                     "all_2d_labels": sorted(centers),
                     "scene_graph_text": scene_graph_text(centers)}
            boxes = seg_boxes(getattr(e, "instance_detections2D", None), hidx)
            cname, cbox = pick_crop_object(boxes, goal["name"])
            if cname:
                cfile = fname[:-4] + "_obj0.png"
                if save_object_crop(e.frame, cbox, os.path.join(point_dir, cfile)):
                    vdict["object_crop"] = cfile
                    vdict["object_name"] = cname
                    n_crop += 1
                    n_crop_is_goal += int(cname == goal["name"])
            views.append(vdict)
            if goal["name"] in centers:
                goal_seen.append((ix, deg))
            n_img += 1
        points.append({"point_idx": ix,
                       "point_coord": [p["x"], p["y"], p["z"]],
                       "views": views,
                       # NavDataset:236-241 用它；填 "None" 走 no-experience 分支
                       "objectgoal_experience": "None", "eqa_experience": "None"})

    # ★ 题面逐字复刻评测端（goal_specs 是唯一允许拼题面的地方）。
    #   写进 `generated_question` 后 NavDataset 会优先读它（nav_dataset.py:86），
    #   从而绕开它自己那句和评测不一致的 `Where can I find {objectgoal}?`。
    goal_room = None
    if house and not isinstance(house, str):
        for o in house.get("objects") or []:
            if goal_specs.base_name(o.get("object_name") or o.get("id")) == goal["name"]:
                goal_room = o.get("roomId")
                break
    goal_desc = (desc_by_name.get(goal["name"]) or {}).get("description")
    question = goal_specs.question_for(goal_format, goal_name=goal["name"],
                                       description=goal_desc)

    seed_dict = {"path_seed": seed, "scene_id": scene_id,
                 "task_format": goal_format,
                 "house_id": house_id,
                 # ★ 只有 objectgoal 轮次才填 objectgoal —— 否则 NavDataset 会把
                 #   "Where can I find X?" 也当成一个目标，凭空混进 object 类样本。
                 "objectgoal": goal["name"] if goal_format == "objectgoal" else "",
                 "goal_name": goal["name"],
                 "generated_question": question,
                 "goal_description": goal_desc,
                 "goal_room": goal_room,
                 "image_goal": "image_goal.png" if goal_image else None,
                 "image_goal_info": goal_image,
                 "n_object_crops": n_crop,
                 "n_object_crops_are_goal": n_crop_is_goal,
                 "requested_objectgoal": objectgoal or None,
                 "render_settings": {
                     "width": int(expected_width), "height": int(expected_height),
                     "fov_requested": float(expected_fov),
                     "fov_observed": sorted(set(observed_fovs)),
                     "camera_y_min": round(min(camera_ys), 4) if camera_ys else None,
                     "camera_y_max": round(max(camera_ys), 4) if camera_ys else None,
                     "view_rotations": ROTATIONS,
                 },
                 # ★ 卡 24：room / object 必须落盘，指标分开报，不许静默混合
                 "goal_kind": goal["goal_kind"],
                 "goal_object": goal, "trajectory": tinfo, "health": health,
                 "label_mode": label_mode,
                 # ★ 卡 26：目标到底被拍到没有 —— 终点正前那张是 Memory 题的答案图
                 "goal_seen_at": goal_seen,
                 "goal_visible_in_last_front": any(
                     i == len(pts) - 1 and d == 0 for i, d in goal_seen),
                 # ★ 卡 28（Ubuntu A0 线索③）：起点就拍到目标 ⇒ 无需探索，
                 #   这条 episode 的 frontier 任务退化了 —— 标出来，别静默混入
                 "goal_visible_at_start": any(i == 0 for i, _d in goal_seen),
                 "face_goal_at_end": bool(face_goal_at_end),
                 # Memory 题的答案句。第 1 轮这里是空串 ⇒ GT 成了 "Answer: "，
                 # 而 nav_v1 对 Memory 会再算一次答案文本相似度（最多 +1.0）。
                 "points": points, "eqa": "",
                 "answer": goal_specs.answer_for(goal["name"], goal_room)}
    with open(os.path.join(seed_dir, "seed_%d.json" % seed), "w", encoding="utf-8") as fh:
        json.dump(seed_dict, fh, ensure_ascii=False, indent=2)

    dt = time.time() - t0
    stat = dict(tinfo)
    stat.update({"n_images": n_img, "seconds": round(dt, 1),
                 "ms_per_frame": round(1000.0 * dt / max(n_img, 1), 1),
                 "seed_dir": seed_dir, "objectgoal": seed_dict["objectgoal"],
                 "goal_kind": seed_dict["goal_kind"], "health": health,
                 "n_goal_seen": len(goal_seen),
                 "goal_format": goal_format,
                 "generated_question": question,
                 "n_object_crops": n_crop,
                 "n_object_crops_are_goal": n_crop_is_goal,
                 "image_goal": bool(goal_image),
                 "image_goal_distinct": bool((goal_image or {}).get(
                     "distinct_from_terminal")),
                 "goal_visible_in_last_front":
                     seed_dict["goal_visible_in_last_front"],
                 "goal_visible_at_start": seed_dict["goal_visible_at_start"],
                 "frac_visible_candidates": gdiag["frac_visible"],
                 "n_candidates": gdiag["n_candidates"]})
    if agree:
        stat["label_agreement"] = {
            k: round(sum(a[k] for a in agree) / len(agree), 4)
            for k in ("iou", "recall", "precision")}
        stat["label_agreement"]["n_views"] = len(agree)
        stat["label_agreement"]["only_proj_examples"] = agree[0]["only_proj"]
        stat["label_agreement"]["only_seg_examples"] = agree[0]["only_seg"]
    return seed_dict, stat


# ---------------------------------------------------------------------------
def _u_map(step=1.0, arm=10):
    """U 形走廊：左臂 x=0、底边 z=arm、右臂 x=arm。

    选它是因为**按 x 排序会把左右两臂排到两头** —— 正好暴露扫描网格的毛病：
    起点 (0,0) 与终点 (arm,0) 欧氏只有 arm，测地要走 3×arm。
    """
    pts, n = [], int(arm / step)
    for i in range(n + 1):
        pts.append({"x": 0.0, "y": 0.9, "z": i * step})
        pts.append({"x": arm, "y": 0.9, "z": i * step})
    for i in range(1, n):
        pts.append({"x": i * step, "y": 0.9, "z": arm})
    seen, out = set(), []
    for p in pts:
        k = _key(p)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


class _FakeCtl:
    """假 Controller：只有 `visible_from` 里的点能看见目标。用来测选择逻辑。

    `also_metadata_visible`：模拟 THOR 那个 1.5 m 量程的 `visible` 标志 ——
    专门用来复现 Ubuntu 在卡 27 A0 里找到的假阳性。
    """

    def __init__(self, visible_from, also_metadata_visible=False, seg=True):
        self.visible_from = visible_from
        self.mv = also_metadata_visible
        self.seg = seg

    def step(self, **kw):
        p = kw.get("position") or {}
        seen = (round(p.get("x", 0.0), 3), round(p.get("z", 0.0), 3)) in self.visible_from
        dets = ({"microwave oven-0": [0, 0, 10, 10]} if seen else {}) if self.seg else None
        objs = [{"objectId": "microwave oven-0", "visible": bool(self.mv)}]
        return type("E", (), {"metadata": {"objects": objs, "lastActionSuccess": True},
                              "instance_detections2D": dets})()


def _raises(fn):
    try:
        fn()
    except Exception:                                   # noqa: BLE001
        return True
    return False


def selftest():
    """只测不依赖 ai2thor / PIL 的部分。"""
    import shutil
    import tempfile
    ok = True
    step, arm = 1.0, 10.0
    reach = _u_map(step, int(arm))
    pts, info = plan_trajectory(reach, (arm, 0.0), grid_size=step, seed=0,
                                step_m=step, goal_radius_m=1.5, start=(0.0, 0.0))
    gaps = [math.hypot(b["x"] - a["x"], b["z"] - a["z"]) for a, b in zip(pts, pts[1:])]
    reach_keys = {_key(p) for p in reach}
    old = sample_points_SCANGRID_DEPRECATED(reach, len(pts))
    old_gaps = [math.hypot(b["x"] - a["x"], b["z"] - a["z"]) for a, b in zip(old, old[1:])]

    a0, b0 = {"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 0.0, "y": 0.0, "z": 1.0}
    names = ["point_7%s.png" % s for _, s in ROTATIONS]

    # ★ 修 1 的回归：Holodeck 式物体（objectType 恒为 Undefined，真名在 objectId）
    holo = [
        {"objectId": "wall|3|4", "objectType": "Undefined", "position": {"x": 0, "y": 1, "z": 1}},
        {"objectId": "Ceiling_hallway", "objectType": "Undefined",
         "position": {"x": 0, "y": 2, "z": 1}},
        {"objectId": "microwave oven-0", "objectType": "Undefined",
         "position": {"x": 0.0, "y": 1.0, "z": 3.0}},
        {"objectId": "soft lumbar pillow-0", "objectType": "Undefined",
         "position": {"x": 3.0, "y": 1.0, "z": 3.0}},
        # ★ 卡 24：房间占位节点 —— 卡 23 实测它们混进了目标和投影标签
        {"objectId": "bedroom 1", "objectType": "Undefined",
         "position": {"x": 1.0, "y": 1.0, "z": 4.0}},
    ]
    # ★ 卡 24 修 A 的回归：assetId 是 32 位 hex，绝不能当名字（卡 23 首渲栽在这）
    hash_house = {"objects": [{"id": "microwave oven-0",
                               "assetId": "20de33c317ce49a687b9fe8075d60e8a"}]}
    hidx = build_house_index(hash_house)
    goal = pick_goal_object(holo, 0)

    # ★ 卡 27：用假 Controller 测"看得见才选"的逻辑（不需要 ai2thor）
    _reach = [{"x": 1.0, "y": 0.9, "z": 3.0},     # 离微波炉最近，但隔墙看不见
              {"x": 5.0, "y": 0.9, "z": 3.0}]     # 远一些，但看得见
    _vis = find_view_pose(_FakeCtl({(5.0, 3.0)}), goal_candidates(holo)[0], _reach)
    # ★ Ubuntu 在卡 27 A0 找到的假阳性：seg 开着且未命中，却掉到 1.5 m 量程的
    #   metadata.visible 上被放行（实测证据 holo_2 seed_1）
    _fp = goal_visible_at(_FakeCtl(set(), also_metadata_visible=True),
                          _reach[0], goal_candidates(holo)[0])
    # 反过来：整个 seg 拿不到时，兜底仍然允许
    _fb = goal_visible_at(_FakeCtl(set(), also_metadata_visible=True, seg=False),
                          _reach[0], goal_candidates(holo)[0])
    _smap, _sn = scan_visible_objects(_FakeCtl({(5.0, 3.0)}), _reach, n_scan=10)
    _g2, _v2, _d2 = choose_goal_and_view(_FakeCtl({(5.0, 3.0)}), holo, _reach, n_scan=10)
    _g3, _v3, _d3 = choose_goal_and_view(
        _FakeCtl({(5.0, 3.0)}), holo, _reach, n_scan=10,
        requested_category="microwave oven")

    # ★ 卡 39：RoboTHOR house_id 必须来自 corpus manifest 的存根哈希。
    _ctmp = tempfile.mkdtemp(prefix="thor_corpus_")
    try:
        _chouses = os.path.join(_ctmp, "houses")
        os.makedirs(_chouses)
        _stub = json.dumps({"scene": "FloorPlan_Train1_1"}, sort_keys=True).encode()
        _hid = hashlib.sha256(_stub).hexdigest()[:12]
        with open(os.path.join(_chouses, _hid + ".json"), "wb") as _fh:
            _fh.write(_stub)
        with open(os.path.join(_ctmp, "manifest.jsonl"), "w", encoding="utf-8") as _fh:
            _fh.write(json.dumps({"hash": _hid, "file": _hid + ".json"}) + "\n")
        _resolved_hid = corpus_house_id(_ctmp, "FloorPlan_Train1_1")
    finally:
        shutil.rmtree(_ctmp, ignore_errors=True)
    # 投影：相机在原点朝 +z，fov=90，正方形图
    cam, yaw, fov = (0.0, 1.0, 0.0), 0.0, 90.0
    proj = project_labels(holo, cam, yaw, fov, 256, 256)
    behind = project_labels([{"objectId": "mug-0", "objectType": "Undefined",
                              "position": {"x": 0.0, "y": 1.0, "z": -3.0}}],
                            cam, yaw, fov, 256, 256)
    sg = scene_graph_text(proj)
    seg = seg_labels({"microwave oven-0": [0, 0, 20, 20], "wall|1": [0, 0, 9, 9]},
                     100, 100)
    ag = label_agreement({"a": (0, 0), "b": (0, 0)}, {"b": (0, 0), "c": (0, 0)})

    checks = [
        ("★ 文件名与 SAGE 逐字对齐",
         names == ["point_7.png", "point_7_120.png", "point_7_-120.png"], names),
        ("转角映射照抄 process_HM3D_data.py:729-731",
         ROTATIONS == [(0, ""), (-120, "_120"), (120, "_-120")], ROTATIONS),
        ("正北朝向 = 0°", abs(yaw_towards(a0, b0)) < 1e-6, yaw_towards(a0, b0)),
        ("正东朝向 = 90°", abs(yaw_towards(a0, {"x": 1.0, "y": 0, "z": 0}) - 90.0) < 1e-6,
         yaw_towards(a0, {"x": 1.0, "y": 0, "z": 0})),
        # --- 轨迹（卡 22 已过，保持回归）---
        ("★ 相邻点确实相邻（最大间距 ≤ 1.5×步长）",
         max(gaps) <= step * 1.5 + 1e-6, round(max(gaps), 3)),
        ("★ 回归：旧扫描网格的最大间距 > 3×步长（卡 21 的 bug）",
         max(old_gaps) > step * 3, round(max(old_gaps), 3)),
        ("每个渲图点都在可达集里（没穿墙）",
         all(_key(p) in reach_keys for p in pts), len(pts)),
        ("★ 终点落在目标 1.5 m 内", info["goal_dist_m"] <= 1.5, info["goal_dist_m"]),
        ("★ 绕了 U 形而不是穿墙直连（测地 ≈ 3×欧氏）",
         info["path_len_m"] >= 2.5 * info["euclid_m"],
         (info["path_len_m"], info["euclid_m"])),
        ("★ 正前朝向 = 走廊前进方向（0°）",
         abs(yaw_towards(pts[0], pts[1])) < 1e-6, round(yaw_towards(pts[0], pts[1]), 3)),
        # ★ 卡 26：终点必须朝向目标，不是沿用行进方向（卡 25 的 14/16 一次都没拍到）。
        #   目标在终点侧面（+x 方向）⇒ 朝目标 90°，沿行进方向 180°，两者必须不同。
        ("★ 终点朝向目标 ≠ 沿用行进方向（差 90°）",
         abs(yaw_towards(pts[-1], {"x": arm + 1.0, "z": 0.0}) - 90.0) < 1e-6
         and abs(yaw_towards(pts[-2], pts[-1]) - 180.0) < 1e-6,
         (round(yaw_towards(pts[-1], {"x": arm + 1.0, "z": 0.0}), 1),
          round(yaw_towards(pts[-2], pts[-1]), 1))),
        ("目标不可达时报错而不是静默凑合",
         _raises(lambda: plan_trajectory(reach, (99.0, 99.0), grid_size=step,
                                         step_m=step, goal_radius_m=1.5)), "raised"),
        # --- ★ 修 1：objectgoal ---
        ("★ 目标名不再是 Undefined（卡 22 的 bug）",
         goal["name"].lower() != "undefined" and goal["name"] != "", goal["name"]),
        ("★ 目标名从 objectId 取且去掉实例编号",
         goal["name"] in ("microwave oven", "soft lumbar pillow"), goal["name"]),
        ("★ 小写结构件被挡住（wall / Ceiling_hallway / door）",
         all(is_structural(x) for x in ("wall|3|4", "Ceiling_hallway", "door", "Floor")),
         "all blocked"),
        ("house JSON 的语义名优先于 objectId",
         display_name({"objectId": "microwave oven-0"},
                      {"microwave oven-0": "kitchen microwave"}) == "kitchen microwave",
         "ok"),
        ("全是结构件时报错而不是返回 Undefined",
         _raises(lambda: pick_goal_object(holo[:2], 0)), "raised"),
        # --- ★ 卡 24 修 A：32 位 hex 不是人话 ---
        ("★ assetId 哈希不进 house_index（卡 23 的 bug）",
         hidx.get("microwave oven-0") == "microwave oven", hidx),
        ("★ 就算 house_index 里混进哈希，display_name 也不返回它",
         display_name({"objectId": "microwave oven-0"},
                      {"microwave oven-0": "20de33c317ce49a687b9fe8075d60e8a"})
         == "microwave oven", "ok"),
        # --- ★ 卡 24 修 B：房间 vs 物体 ---
        ("★ 房间名被认出来（bedroom 1 / bathroom / living room）",
         all(is_room(x) for x in ("bedroom 1", "bathroom", "living room", "hallway-2")),
         "all rooms"),
        ("实物不会被误判成房间",
         not any(is_room(x) for x in ("microwave oven", "soft lumbar pillow",
                                      "bookcase", "office chair",
                                      "living room lamp")) and is_room("master bedroom"),
         "no false room"),
        ("★ kind=object 挑不到房间", 
         pick_goal_object(holo, 0, kind="object")["goal_kind"] == "object",
         pick_goal_object(holo, 0, kind="object")["name"]),
        ("★ kind=room 只挑房间",
         pick_goal_object(holo, 0, kind="room")["name"] == "bedroom 1",
         pick_goal_object(holo, 0, kind="room")["name"]),
        ("没有该类目标时报错而不是退而求其次",
         _raises(lambda: pick_goal_object(holo[2:4], 0, kind="room")), "raised"),
        # --- ★ 卡 27：判据从"离得近"换成"看得见" ---
        ("★ 家具不再被当结构件滤掉（wall shelf / floor lamp）",
         not is_structural("wall shelf") and not is_structural("floor lamp")
         and is_structural("wall") and is_structural("Ceiling_hallway")
         and is_structural("ceiling light"),
         [is_structural(x) for x in ("wall shelf", "floor lamp", "wall",
                                     "Ceiling_hallway", "ceiling light")]),
        ("候选目标确定性排序且排掉结构件",
         [g["name"] for g in goal_candidates(holo)] == ["microwave oven",
                                                        "soft lumbar pillow"],
         [g["name"] for g in goal_candidates(holo)]),
        ("★ 看得见就选它，并记下距离与依据",
         _vis["how"] == "seg" and _vis["point"]["x"] == 5.0, _vis),
        ("★ 隔墙看不见的位姿会被跳过，选更远但看得见的那个",
         _vis["dist_m"] > 1.0, _vis["dist_m"]),
        ("★ 一个候选都看不见 ⇒ 抛异常，不静默退回看不见的目标（卡 24–26 那批数据的来路）",
         _raises(lambda: choose_goal_and_view(_FakeCtl(set()), holo, _reach, n_scan=10)),
         "raised"),
        # --- ★ 卡 28：Ubuntu 在 A0 找到的假阳性 ---
        ("★ seg 开着但未命中 ⇒ 判「看不见」，**不再掉到 1.5 m 量程的 metadata.visible**",
         _fp == (False, _fp[1], "seg-no-hit"), _fp[2]),
        ("seg 整个拿不到时，metadata 兜底仍然允许（只是标注了量程）",
         _fb[0] is True and "metadata.visible" in _fb[2], _fb[2]),
        # --- ★ 卡 28：反过来先扫描 ---
        ("★ 扫描能摸清哪些物体看得见", "microwave oven" in _smap and _sn == 2,
         (sorted(_smap), _sn)),
        ("★ 扫描后选出的目标确实可见，且记了房子级比例",
         _g2["name"] == "microwave oven" and _v2["how"] == "seg"
         and _d2["n_visible_candidates"] == 1 and _d2["n_candidates"] == 2,
         (_g2["name"], _d2["frac_visible"])),
        ("★ 显式 objectgoal 约束的是实际目标，不只改问题文本",
         _g3["name"] == "microwave oven" and _v3["how"] == "seg",
         _g3["name"]),
        ("★ 请求不可见类别会失败，不把问题与真实目标写成两件事",
         _raises(lambda: choose_goal_and_view(
             _FakeCtl({(5.0, 3.0)}), holo, _reach, n_scan=10,
             requested_category="television")), "raised"),
        ("★ RoboTHOR house_id 来自 corpus manifest 的真实哈希",
         _resolved_hid == _hid and _resolved_hid != "d41d8cd98f00", _resolved_hid),
        ("★ 缺 corpus 时立即报错，不再 hash 空串",
         _raises(lambda: corpus_house_id("", "FloorPlan_Train1_1")), "raised"),
        ("★ 房子里看不见的物体比例被算出来（这是关于生成器的独立事实）",
         _d2["frac_visible"] == 0.5, _d2["frac_visible"]),
        ("★ 终点由可视位姿给定，不再是欧氏最近点",
         plan_trajectory(reach, (arm, 0.0), grid_size=step, step_m=step,
                         start=(0.0, 0.0), terminal=(0.0, arm))[0][-1]["z"] == arm,
         "terminal honored"),
        ("显式终点时不再受 goal_radius 限制（可视位姿可能在 5 m 外）",
         not _raises(lambda: plan_trajectory(reach, (99.0, 99.0), grid_size=step,
                                             step_m=step, start=(0.0, 0.0),
                                             terminal=(arm, 0.0))), "ok"),
        ("★ 房间节点不进投影标签（卡 23 一致率被它拖垮）",
         "bedroom 1" not in proj and "bedroom" not in proj, sorted(proj)),
        # --- ★ 修 3：投影 ---
        ("★ 正前方的物体投影到画面中心",
         abs(proj["microwave oven"][0] - 0.5) < 1e-6, round(proj["microwave oven"][0], 4)),
        ("★ 右前 45° 的物体投影到画面右边缘（fov=90）",
         abs(proj["soft lumbar pillow"][0] - 1.0) < 1e-6,
         round(proj["soft lumbar pillow"][0], 4)),
        ("身后的物体不进标签", behind == {}, behind),
        ("结构件不进投影标签", "wall" not in proj and "Ceiling_hallway" not in proj,
         sorted(proj)),
        ("seg 与投影用同一套命名（可比）", sorted(seg) == ["microwave oven"], sorted(seg)),
        ("一致率算得对（|∩|=1, |∪|=3 ⇒ IoU=1/3）",
         abs(ag["iou"] - 1.0 / 3) < 1e-4 and ag["recall"] == 0.5, (ag["iou"], ag["recall"])),
        # 靠垫在画面右侧（cx=1.0），微波炉在中间（cx=0.5）⇒ SAGE 的写法是
        # 「靠垫 is to the right of 微波炉」，且反向那句也必须在（图是双向的）
        ("★ scene_graph 文本格式与 SAGE 一致（左右已按它的写法调换）",
         sg.startswith("The spatial relationship where ")
         and '"soft lumbar pillow" is to the right of the "microwave oven"' in sg
         and '"microwave oven" is to the left of the "soft lumbar pillow"' in sg,
         sg[:56]),
        # --- ★ 修 4：健康闸门 ---
        # --- ★ 卡 31：相机设定对齐 SAGE ---
        ("★ FOV=120 时三视角刚好拼满 360°（SAGE 的设计）",
         coverage_deg(120) == 360.0, coverage_deg(120)),
        ("★ FOV=90（THOR 默认）留 90° 盲区 —— 卡 21–30 就是这么渲的",
         coverage_deg(90) == 270.0, 360 - coverage_deg(90)),
        ("只有 1 个可达点 ⇒ 不健康（卡 22 的 scene_3）".replace("只有", "★ 只有"),
         not house_health([{"x": 0.0, "y": 0.9, "z": 0.0}], 1.0)["ok"],
         house_health([{"x": 0.0, "y": 0.9, "z": 0.0}], 1.0)["why"]),
        ("正常房子 ⇒ 健康且主连通块 100%",
         house_health(reach, 1.0, min_reachable=10)["ok"]
         and house_health(reach, 1.0, min_reachable=10)["main_frac"] == 1.0,
         house_health(reach, 1.0, min_reachable=10)["main_frac"]),
        ("两块不连通 ⇒ 主连通块占比被算出来",
         house_health(reach + [{"x": 99.0, "y": 0.9, "z": 99.0}], 1.0,
                      min_reachable=10)["main_frac"] < 1.0,
         house_health(reach + [{"x": 99.0, "y": 0.9, "z": 99.0}], 1.0,
                      min_reachable=10)["main_frac"]),
    ]
    for lab, good, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s（轨迹 %d 点 / 路径 %.1f m / 欧氏 %.1f m）"
          % ("PASS" if ok else "FAIL", info["n_points"], info["path_len_m"],
             info["euclid_m"]))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--house", default="", help="Holodeck/ProcTHOR 的 house JSON")
    ap.add_argument("--commit-id", default=os.environ.get("THOR_COMMIT_ID", ""))
    ap.add_argument("--local-build", default=os.environ.get("THOR_LOCAL_BUILD", ""))
    ap.add_argument("--objaverse-dir", default=os.environ.get("OBJAVERSE_ASSETS_DIR", ""),
                    help="ProceduralAssetHookRunner 的 asset_directory（卡 21 证明必需）")
    ap.add_argument("--platform", default="", choices=("", "cloudrendering"),
                    help="cloudrendering = headless GPU，不需要 xvfb（★ 修 2）")
    ap.add_argument("--gpu-device", type=int, default=None)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--fov", type=float, default=120.0,
                    help="★ 卡 31：对齐 SAGE 的 hfov=120。"
                         "三视角 ±120° 正是为 FOV=120 设计的（刚好拼满 360°）；"
                         "用 THOR 默认的 90 会留 1/4 盲区")
    ap.add_argument("--label-mode", default="seg", choices=("project", "seg"),
                    help="A2 默认用实例分割真值；project 会把遮挡物也算进标签，仅作对照")
    ap.add_argument("--compare-labels", action="store_true",
                    help="同时算 seg 真值并报一致率（需 seg 开着，慢 5×，只在校验时用）")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--corpus", default=os.environ.get("CORPUS", ""),
                    help="内容寻址语料库；render 时 house_id 必须从 manifest 解析")
    ap.add_argument("--scene-id", default="scene")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step-m", type=float, default=1.0)
    ap.add_argument("--goal-radius-m", type=float, default=1.5)
    ap.add_argument("--grid-size", type=float, default=0.25)
    ap.add_argument("--min-reachable", type=int, default=60)
    ap.add_argument("--min-main-frac", type=float, default=0.80)
    ap.add_argument("--objectgoal", default="",
                    help="要求选择的真实目标类别；不可见/不存在时直接失败")
    ap.add_argument("--goal-priority", default="",
                    help="逗号分隔的类别优先级；选择本场景第一个真实可见类别")
    ap.add_argument("--goal-kind", default="object", choices=("object", "room", "any"),
                    help="挑实物 / 房间 / 都要（★ 卡 24：两种任务，别静默混）")
    ap.add_argument("--goal-format", default="objectgoal",
                    choices=("objectgoal", "description", "imagegoal"),
                    help="题面类型，逐字复刻评测端（goal_specs）。"
                         "★ 第 2 轮只用 description / imagegoal，object 停训")
    ap.add_argument("--no-face-goal-at-end", action="store_true",
                    help="终点沿用行进方向（卡 25 之前的老行为，**只用于对照**）")
    ap.add_argument("--max-view-dist-m", type=float, default=8.0,
                    help="找可视位姿时搜索半径（★ 卡 27：判据是看得见，不是离得近）")
    ap.add_argument("--max-poses", type=int, default=16,
                    help="每个候选目标最多试几个位姿")
    ap.add_argument("--n-scan", type=int, default=40,
                    help="★ 卡 28：先扫几个可达点摸清「哪些物体看得见」（各转 3 个朝向）")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--health-only", action="store_true",
                    help="只查房子健不健康，不渲图（★ 修 4）")
    ap.add_argument("--scan-only", action="store_true",
                    help="★ 卡 29：只扫描、只报「哪些物体看得见、从几个位姿看得见」，"
                         "不渲图。用来查卡 28 那个 0% 与卡 26 的 4 个标签的矛盾")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.house:
        ap.error("需要 --house（或 --selftest）")
    # ★ RoboTHOR: scene name string, not a JSON file
    if a.house.startswith("FloorPlan_"):
        house = a.house
    else:
        with open(a.house, "r", encoding="utf-8") as fh:
            house = json.load(fh)

    # ★★ BUG（卡 27 自查）：可视选点靠 `instance_detections2D`，那要 seg 开着。
    #   若 seg 关着，`goal_visible_at` 会退到 `metadata.visible` —— 而 THOR 的
    #   visible 只在 `visibilityDistance`（默认 **1.5 m**）内为真
    #   ⇒ 又会挑回"1.5 m 内隔着墙"的那个点，**悄悄退回卡 26 的病**。
    #   所以只要走可视选点，seg 一律强制打开。
    seg_on = True    # noqa: F841  （--scan-only 也要它）
    info, c = probe(house, a.commit_id, a.local_build, a.objaverse_dir,
                    platform=a.platform, gpu_device=a.gpu_device, seg=seg_on,
                    width=a.width, height=a.height, fov=a.fov)
    if info is None:
        print("=" * 72)
        print("[FAIL] 全部起法失败。**别改 SAGE，也别改 Holodeck**——")
        print("       去 Holodeck 仓库 `grep -rn 'Controller(' ai2holodeck/`，原样抄。")
        return 2

    if a.health_only:
        ev = c.step(action="GetReachablePositions")
        h = house_health(ev.metadata.get("actionReturn") or [], a.grid_size,
                         a.min_reachable, a.min_main_frac)
        c.stop()
        print("=" * 72)
        # ★ 附带可行走面高度：Holodeck 的 floorPolygon 一律在 y=0，而 THOR 的
        #   智能体原点恒在所站表面上方 0.901，所以正常房子可达点 y≈0.901。
        #   偏高 = navmesh 建在家具台面上（W26-005d），下游 arm_filter 靠这个挡。
        _rp = ev.metadata.get("actionReturn") or []
        _y = min((p.get("y", 0.0) for p in _rp), default=float("nan"))
        print("健康闸门：%s ｜ 可达点 %d ｜ 主连通块 %.1f%% ｜ 可行走面 y=%.3f ｜ %s"
              % ("PASS" if h["ok"] else "**FAIL**", h["n_reachable"],
                 100 * h["main_frac"], _y, h["why"]))
        return 0 if h["ok"] else 2

    if a.scan_only:
        ev = c.step(action="GetReachablePositions")
        reach = ev.metadata.get("actionReturn") or []
        hidx = build_house_index(house) if not isinstance(house, str) else {}
        objs = ev.metadata.get("objects", [])
        vis, n_pts = scan_visible_objects(c, reach, hidx, a.n_scan)
        cand = goal_candidates(objs, hidx, a.goal_kind)
        c.stop()
        usable = [g["name"] for g in cand if g["name"] in vis]
        print("=" * 84)
        print("可达点 %d ｜ 扫了 %d 个点 × 3 朝向 = %d 帧"
              % (len(reach), n_pts, n_pts * 3))
        print("metadata 里的候选物体 %d ｜ **seg 扫到的名字 %d ｜ 两者交集 %d（%.1f%%）**"
              % (len(cand), len(vis), len(usable),
                 100.0 * len(usable) / max(len(cand), 1)))
        print("-" * 84)
        print("seg 扫到的名字（按被看见的位姿数排序，前 25）：")
        for name, poses in sorted(vis.items(), key=lambda kv: -len(kv[1]))[:25]:
            print("   %-42s 从 %d 个位姿看得见 %s"
                  % (name[:42], len(poses), "★候选" if name in usable else ""))
        if not vis:
            print("   （**一个都没有** —— 若卡 26 在同一栋房子上见过标签，"
                  "先核对 --house 指的是不是同一个文件）")
        print("-" * 84)
        print("候选物体里**扫不到**的前 15 个：")
        for g in [g for g in cand if g["name"] not in vis][:15]:
            print("   %s" % g["name"][:60])
        print("=" * 84)
        return 0 if vis else 2

    if not a.render:
        print("[PASS] 探测完成（起动 %.1f s）。加 --render 才会真的渲图。"
              % info["startup_s"])
        c.stop()
        return 0

    if not a.out_root:
        ap.error("--render 需要 --out-root（目录名必须含 'CG-DATA'，NavDataset 靠它分流）")
    if "CG-DATA" not in a.out_root:
        print("⚠ --out-root 不含 'CG-DATA' ⇒ verl 会走 RLHFDataset 而不是 NavDataset "
              "（data_loader.py:64）。**改名再跑。**")
        c.stop()
        return 2
    try:
        house_id = corpus_house_id(a.corpus, house, a.house)
    except RuntimeError as exc:
        c.stop()
        print("[FAIL] %s" % exc)
        return 2
    category_priority = [value.strip() for value in a.goal_priority.split(",")
                         if value.strip()]
    try:
        _seed, stat = render_to_sage(c, a.out_root, a.scene_id, a.seed, house=house,
                                     house_path=a.house,
                                     step_m=a.step_m, goal_radius_m=a.goal_radius_m,
                                     grid_size=a.grid_size, objectgoal=a.objectgoal,
                                     label_mode=a.label_mode,
                                     compare_labels=a.compare_labels,
                                     min_reachable=a.min_reachable,
                                     min_main_frac=a.min_main_frac,
                                     kind=a.goal_kind,
                                     face_goal_at_end=not a.no_face_goal_at_end,
                                     max_view_dist_m=a.max_view_dist_m,
                                     max_poses=a.max_poses, n_scan=a.n_scan,
                                     house_id=house_id,
                                     category_priority=category_priority,
                                     expected_width=a.width, expected_height=a.height,
                                     expected_fov=a.fov,
                                     goal_format=a.goal_format,
                                     assets_root=a.objaverse_dir)
    finally:
        c.stop()
    print("=" * 72)
    print("目标 = **%s**（%s）｜ 轨迹 %d 点（路径 %.1f m / 欧氏 %.1f m）｜ 渲图 %d 张 ｜ "
          "%.1f s ｜ **%.1f ms/帧** ｜ 起动 %.1f s"
          % (stat["objectgoal"], stat["goal_kind"], stat["n_points"], stat["path_len_m"],
             stat["euclid_m"], stat["n_images"], stat["seconds"],
             stat["ms_per_frame"], info["startup_s"]))
    if "label_agreement" in stat:
        la = stat["label_agreement"]
        print("标签一致率（投影 vs seg 真值，%d 个视角）：IoU %.3f ｜ 召回 %.3f ｜ 精确 %.3f"
              % (la["n_views"], la["iou"], la["recall"], la["precision"]))
        print("  只在投影里：%s" % la["only_proj_examples"])
        print("  只在 seg 里：%s" % la["only_seg_examples"])
    print("★ 目标被拍到 %d 次 ｜ **终点正前拍到目标 = %s**（那是 Memory 题的答案图）"
          % (stat["n_goal_seen"],
             "是" if stat["goal_visible_in_last_front"] else "**否 ⇒ 这条数据一半不可答**"))
    print("★ 这栋房子：候选物体 %d 个，**其中只有 %d 个（%.1f%%）从任何地方看得见**"
          % (stat["n_candidates"], int(round(stat["frac_visible_candidates"]
                                             * stat["n_candidates"])),
             100 * stat["frac_visible_candidates"]))
    if stat["goal_visible_at_start"]:
        print("⚠ **起点就拍到了目标** ⇒ 这条 episode 无需探索，frontier 任务退化")
    print("落盘：%s" % stat["seed_dir"])
    print("=" * 72)
    print("下一步：用 SAGE 自己的读取器验收 ——")
    print("  python -m tools.stage_a.check_navdataset --data-root <CG-DATA-*> "
          "--sage-root <SAGE 仓库>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
