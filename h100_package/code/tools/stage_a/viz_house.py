#!/usr/bin/env python3
"""**把生成的场景画出来** —— PI 要求（2026-08-07）：眼睛看一遍，别只看数字。

# 为什么值得单独做一个

卡 21–30 的每一个 bug，回头看都是"数字看着像对的"：

| 卡 | 数字说 | 实际是 |
|---|---|---|
| 21 | `Loaded 30 samples` | 轨迹是扫描网格，标签是噪声 |
| 22 | 闸门 8/8 全过 | 训练问题是 `Where can I find Undefined?` |
| 26 | 14/16 seed `hit=0` | 查了整整一张卡才找到根因 |
| 30 | 验收"有 toilet" | 造 episode 说"没有 toilet" |

**这四个只要看一眼图就能立刻发现。** 本模块画三样东西：

    ① 俯视占据图：房间多边形 + 类型标注 + 墙 + 门洞 + 物体位置
    ② 轨迹叠加：起点、终点、每个决策点，以及**每个 frontier 通向哪个房间类型**
    ③ 目标标注：目标在哪、从哪些位姿看得见（卡 28 的扫描结果）

第一人称三视角的 RGB 由 `thor_render_poses --render` 出，本模块负责**把它们拼成一张
对照图**，并在每张下面标上该视角的 `all_2d_labels` —— 一眼看出"图里到底有没有目标"。

⚠ 本模块**只画不判**。所有判定归闸门，画图是给人看的第二双眼睛。

用法：

    python -m tools.stage_a.viz_house --selftest
    python -m tools.stage_a.viz_house --house h.json --out map.png
    python -m tools.stage_a.viz_house --seed-dir <CG-DATA/eps_x/seed_0> --out views.png
"""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

# 房间类型 → 颜色（确定性，同一类型在所有图里同色，方便跨图对照）
ROOM_COLORS = {
    "bathroom": "#7fc7ff", "bedroom": "#ffd28a", "kitchen": "#a8e6a1",
    "living room": "#f4a3c8", "dining room": "#c9b3ff", "hallway": "#d9d9d9",
    "office": "#ffb3a7", "closet": "#b8b8ff", "laundry room": "#a7f0e2",
}
FALLBACK = "#e8e8e8"

_ROOM_NUM = re.compile(r"[\s\-_]*\d+$")


def _norm_room_type(rt):
    """`"bedroom 1"` → `"bedroom"`。与 `knob_dsl_semantic._norm_room_type` 同口径。"""
    return _ROOM_NUM.sub("", str(rt).lower().strip()).strip()


def _agg():
    """⚠ 图里一律用英文：matplotlib 默认字体没有 CJK，中文会画成方块（自测抓到）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_map(ex, house, out_png, traj=None, goal=None, vis_poses=None,
             title="", branch=None):
    """俯视图。`ex` 来自 `holodeck_export.export_house`。

    画：可走区域（灰）、房间多边形按类型上色、物体点、轨迹、目标、可视位姿。
    """
    from .category_names import canonical_category
    plt = _agg()
    free, origin, cell = ex["free"], ex["origin"], ex["cell"]
    h, w = free.shape
    extent = [origin[0], origin[0] + h * cell, origin[1], origin[1] + w * cell]

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(np.transpose(free).astype(float), origin="lower", extent=extent,
              cmap="Greys", alpha=0.30, aspect="equal")

    # 房间多边形 —— 类型用颜色 + 文字双重标注（颜色给一眼，文字防色盲/打印）
    for r in (house or {}).get("rooms", []) or []:
        poly = r.get("floorPolygon") or r.get("floor_polygon") or []
        pts = [(p.get("x"), p.get("z")) for p in poly
               if p.get("x") is not None and p.get("z") is not None]
        if len(pts) < 3:
            continue
        # ★ 卡 33 修：真房子的 roomType 是 "bedroom 1"/"bedroom 2"，不归一化就全渲成
        #   兜底灰。卡 32 的回执图上三个卧室都是灰的 —— 一眼就看得见的证据。
        #   与 knob_dsl_semantic._norm_room_type 同口径（他们卡 30 修过同一类）。
        raw = str(r.get("roomType", "") or "")
        rt = _norm_room_type(raw)
        c = ROOM_COLORS.get(rt, FALLBACK)
        ax.fill(*zip(*pts), facecolor=c, edgecolor="k", linewidth=1.2, alpha=0.55)
        cx = sum(p[0] for p in pts) / len(pts)
        cz = sum(p[1] for p in pts) / len(pts)
        # 标签留原名（bedroom 1 / bedroom 2 要能分辨），颜色按归一化后的类型
        ax.text(cx, cz, raw or rt or "?", ha="center", va="center", fontsize=9,
                fontweight="bold")

    for o in ex.get("objects", []) or []:
        x, z = o["center_xz"]
        ax.plot(x, z, "o", ms=3, color="#444444", zorder=3)

    if goal is not None:
        ax.plot(goal[0], goal[1], "*", ms=26, color="red", zorder=6,
                markeredgecolor="k")
        ax.annotate("GOAL", (goal[0], goal[1]), textcoords="offset points",
                    xytext=(10, 10), fontsize=11, color="red", fontweight="bold")

    if vis_poses:
        vx = [p["point"]["x"] for p in vis_poses]
        vz = [p["point"]["z"] for p in vis_poses]
        ax.plot(vx, vz, "^", ms=7, color="#00a000", zorder=5,
                label="poses that SEE the goal")

    if traj is not None and len(traj) >= 2:
        tx = [p[0] for p in traj]
        tz = [p[-1] for p in traj]
        ax.plot(tx, tz, "-o", ms=5, lw=2, color="#0050ff", zorder=4, label="trajectory")
        ax.plot(tx[0], tz[0], "s", ms=12, color="#0050ff", zorder=5)
        ax.annotate("START", (tx[0], tz[0]), textcoords="offset points",
                    xytext=(8, -14), fontsize=10, color="#0050ff")

    if branch:
        for b in branch:
            ax.annotate(canonical_category(b.get("room_type", "?")),
                        (b["x"], b["z"]), fontsize=8, color="#aa00aa",
                        textcoords="offset points", xytext=(4, 4))
            ax.plot(b["x"], b["z"], "P", ms=9, color="#aa00aa", zorder=5)

    ax.set_title(title or "house map", fontsize=12)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    if vis_poses or traj is not None:
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def draw_views(seed_dir, out_png, max_points=6, goal=""):
    """把一条轨迹的三视角拼成对照图，**每张下面标该视角的 `all_2d_labels`**。

    ★ 这是"图里到底有没有目标"最直接的证据 —— 卡 26 查了一整张卡的那件事，
      看一眼这张图就完了。
    """
    from PIL import Image
    from .category_names import canonical_category
    plt = _agg()
    with open(os.path.join(seed_dir, os.path.basename(seed_dir) + ".json"),
              "r", encoding="utf-8") as fh:
        d = json.load(fh)
    goal = goal or d.get("objectgoal", "")
    gc = canonical_category(goal)
    pts = sorted(d.get("points", []), key=lambda p: p["point_idx"])
    # 首、尾必看；中间等间隔
    idx = sorted({0, len(pts) - 1} |
                 {int(i * (len(pts) - 1) / max(max_points - 1, 1))
                  for i in range(max_points)})
    idx = [i for i in idx if 0 <= i < len(pts)][:max_points]

    fig, axes = plt.subplots(len(idx), 3, figsize=(13, 4.3 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        p = pts[i]
        for c, deg in enumerate((-120, 0, 120)):
            ax = axes[r][c]
            v = next((x for x in p["views"] if x.get("rotation_deg") == deg), None)
            ax.axis("off")
            if not v:
                continue
            fp = os.path.join(seed_dir, "point_%d" % p["point_idx"], v["filename"])
            if os.path.isfile(fp):
                ax.imshow(Image.open(fp))
            labs = [canonical_category(x) for x in (v.get("all_2d_labels") or [])]
            hit = gc and gc in labs
            head = "point %d  %s%s" % (p["point_idx"],
                                       {0: "FRONT", -120: "left", 120: "right"}[deg],
                                       "   <-- GOAL IN VIEW" if hit else "")
            ax.set_title(head, fontsize=10,
                         color=("red" if hit else "black"),
                         fontweight=("bold" if hit else "normal"))
            ax.set_xlabel(", ".join(labs[:6]) or "(no labels)", fontsize=7)
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("goal = %s   |   RED = goal present in this view's labels" % goal, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
def _has_cjk_in_figure_text():
    """扫本文件里所有会被画进图的字符串，看有没有 CJK。"""
    import re as _re
    src = open(__file__, encoding="utf-8").read()
    painted = _re.findall(r'(?:ax\.set_title|ax\.set_xlabel|ax\.set_ylabel|'
                          r'ax\.annotate|ax\.text|fig\.suptitle|label=)\s*\(?\s*'
                          r'([fru]?["\'][^"\']*["\'])', src)
    return any(_re.search(r"[\u4e00-\u9fff]", t) for t in painted)


def selftest():
    import tempfile
    ok = True
    tmp = tempfile.mkdtemp(prefix="viz_")

    def _tf(name, obj):
        fp = os.path.join(tmp, name + ".json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
        return fp
    free = np.zeros((60, 60), dtype=bool)
    free[5:55, 5:55] = True
    ex = {"free": free, "origin": (0.0, 0.0), "cell": 0.1,
          "objects": [{"center_xz": (2.0, 2.0), "category": "toilet"},
                      {"center_xz": (4.0, 4.0), "category": "bed"}]}
    house = {"rooms": [
        {"roomType": "bathroom", "floorPolygon": [{"x": 0.5, "z": 0.5},
                                                  {"x": 3, "z": 0.5},
                                                  {"x": 3, "z": 3}, {"x": 0.5, "z": 3}]},
        {"roomType": "bedroom", "floorPolygon": [{"x": 3, "z": 0.5}, {"x": 5.5, "z": 0.5},
                                                 {"x": 5.5, "z": 3}, {"x": 3, "z": 3}]}]}
    traj = [(0.8, 0.0, 0.8), (1.5, 0.0, 1.2), (2.0, 0.0, 2.0)]
    out1 = draw_map(ex, house, os.path.join(tmp, "m.png"), traj=traj,
                    goal=(2.0, 2.0),
                    vis_poses=[{"point": {"x": 1.5, "z": 1.5}}],
                    branch=[{"x": 1.2, "z": 1.0, "room_type": "bathroom"}],
                    title="selftest")
    checks = [
        ("俯视图画得出来且非空", os.path.getsize(out1) > 8000, os.path.getsize(out1)),
        ("房间类型配色是确定性的（跨图可对照）",
         ROOM_COLORS["bathroom"] != ROOM_COLORS["bedroom"]
         and ROOM_COLORS["bathroom"] == ROOM_COLORS["bathroom"], "stable"),
        ("未知房间类型有兜底色，不炸",
         draw_map(ex, {"rooms": [{"roomType": "dungeon",
                                  "floorPolygon": house["rooms"][0]["floorPolygon"]}]},
                  os.path.join(tmp, "m2.png")) is not None, "ok"),
        ("没有轨迹/目标也能画（只画地图）",
         draw_map(ex, house, os.path.join(tmp, "m3.png")) is not None, "ok"),
        ("★ 图里不出现 CJK（默认字体没有，会画成方块 —— 自测抓到过）",
         not _has_cjk_in_figure_text(), "ascii-only"),
        # --- ★ 卡 33：我在卡 32 暴露的两个缺陷 ---
        ("★ 房间类型归一化：bedroom 1 上卧室色不是兜底灰（卡 32 图上三个卧室全灰）",
         _norm_room_type("bedroom 1") == "bedroom"
         and ROOM_COLORS.get(_norm_room_type("bedroom 2")) == ROOM_COLORS["bedroom"],
         _norm_room_type("bedroom 1")),
        ("★ CLI 能解析轨迹（卡 32「叠上轨迹」做不到，是我 CLI 缺参数）",
         len(_load_traj(_tf("traj", [[0, 0, 0], [1, 0, 1]]))) == 2
         and len(_load_traj(_tf("t2", {"points": [{"point_coord": [0, 0, 0]},
                                                  {"point_coord": [2, 0, 2]}]}))) == 2,
         "parsed"),
        ("轨迹格式认 dict/list 两种点表示",
         _load_traj(_tf("t3", [{"x": 1, "y": 0, "z": 2}]))[0] == (1, 0, 2), "ok"),
        ("目标格式认 {x,z} 与 [x,z]",
         _load_goal(_tf("g1", {"x": 3, "z": 4})) == (3, 4)
         and _load_goal(_tf("g2", [5, 6])) == (5, 6), "ok"),
        ("解析不出来时返回 None 而不是半个轨迹",
         _load_traj(_tf("g3", {"nothing": 1})) is None, "None"),
        ("退化输入不炸：空房间列表 / 单点轨迹",
         draw_map(ex, {"rooms": []}, os.path.join(tmp, "m4.png"),
                  traj=[(0.0, 0.0, 0.0)]) is not None, "ok"),
    ]
    for lab, good, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--house", default="", help="Holodeck house JSON → 画俯视图")
    ap.add_argument("--seed-dir", default="", help="CG-DATA 的 seed 目录 → 拼三视角")
    ap.add_argument("--geo", default="", help="make_geo 的输出，用来标分叉点")
    # ★★ 卡 33 修：`draw_map` 一直支持 traj/goal/vis_poses，**但 CLI 传不进去** ——
    #   卡 32 要求"SPL=0 那栋叠上轨迹看 agent 冻在哪"，他们物理上做不到。我的锅。
    ap.add_argument("--traj", default="",
                    help="轨迹 JSON：[[x,y,z], ...] 或 {\"path\": [...]}。"
                         "**这是诊断 stuck 最关键的一张图**")
    ap.add_argument("--goal", default="", help="目标 JSON：{\"x\":..,\"z\":..} 或 [x,z]")
    ap.add_argument("--vis-poses", default="", help="看得见目标的位姿 JSON（扫描产物）")
    ap.add_argument("--out", default="viz.png")
    ap.add_argument("--max-points", type=int, default=6)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.seed_dir:
        print(draw_views(a.seed_dir, a.out, a.max_points))
        return 0
    if not a.house:
        ap.error("需要 --house 或 --seed-dir（或 --selftest）")
    from .holodeck_export import export_house
    with open(a.house, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    ex = export_house(house)
    geo = None
    if a.geo and os.path.isfile(a.geo):
        with open(a.geo, "r", encoding="utf-8") as fh:
            geo = json.load(fh)
    traj = _load_traj(a.traj)
    goal = _load_goal(a.goal)
    vps = _load_json(a.vis_poses)
    if a.traj and not traj:
        print("⚠ --traj 给了但解析不出轨迹 —— 图会缺最关键的那一层，先查格式")
    print(draw_map(ex, house, a.out, traj=traj, goal=goal, vis_poses=vps,
                   title=os.path.basename(a.house),
                   branch=(geo or {}).get("branch_points")))
    return 0


def _load_json(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_traj(path):
    """宽松解析：`[[x,y,z]...]` / `{"path":[...]}` / `{"points":[{"point_coord":[...]}]}`。"""
    d = _load_json(path)
    if d is None:
        return None
    if isinstance(d, dict):
        if "path" in d:
            d = d["path"]
        elif "points" in d:
            d = [p.get("point_coord") for p in d["points"] if p.get("point_coord")]
        elif "traj" in d:
            d = d["traj"]
    if not isinstance(d, list) or not d:
        return None
    out = []
    for p in d:
        if isinstance(p, dict):
            out.append((p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append((p[0], p[1] if len(p) > 2 else 0.0, p[-1]))
    return out or None


def _load_goal(path):
    d = _load_json(path)
    if d is None:
        return None
    if isinstance(d, dict):
        if "position" in d:
            d = d["position"]
        return (d.get("x"), d.get("z")) if "x" in d else None
    if isinstance(d, (list, tuple)) and len(d) >= 2:
        return (d[0], d[-1])
    return None


if __name__ == "__main__":
    raise SystemExit(main())
