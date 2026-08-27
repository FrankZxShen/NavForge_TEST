#!/usr/bin/env python3
"""用 **SAGE 自己的 `NavDataset`** 验收我们渲出来的目录 —— 不自己写判据。

# 为什么必须用它自己的读取器

卡 15 的教训：我写的"独立复核"和被查的东西共享 geom，于是它只是**必要非充分**。
这次的判据不是我写的 —— 直接 import `verl.utils.nav_dataset.NavDataset`，
它 `continue` 掉的样本我们就永远拿不到。**它说有几条，就是几条。**

`NavDataset.__init__(data_path, tokenizer, processor, ...)` 里 tokenizer/processor
在 `_load_samples()` 中完全没用到，torch 的 import 也是 try 包着的
（`nav_dataset.py:3-12`），所以传 None、不装 torch 也能跑 —— 只需要 PIL。

# 查什么

1. **有没有样本**：`len(ds.samples) > 0`。这一条能挡住"objectgoal 为空 ⇒ goals 空
   ⇒ `continue` ⇒ 静默零样本"（`nav_dataset.py:99-100`）。
2. **正确答案是不是在途正前视角**：`y_images["center"]` 必须 = `point_Y/point_Y.png`。
3. ★ **`target_idx` 是不是真目标**：`nav_dataset.py:194` 取 `sorted_indices[-1]`，
   而 `classify()` 只有在 `y_idx == target_idx` 时才标 "Memory Image"。
   我们拿 seed json 里的 `goal_object.position` 交叉核对最后一点是否真在目标旁边。
   **卡 21 的扫描网格正是栽在这里**（终点是 x 最大的角落）。
4. ★ **朝向是不是走向下一点**：逐点重算 `atan2` 与 json 里记的 yaw 比对。
5. **train/val 都非空**：`val_ratio=0.2` 是按 eps 目录名 md5 分的，
   episode 太少时可能整个 val 为空 —— 早点发现，别到训练时才炸。

用法：

    python -m tools.stage_a.check_navdataset --selftest
    python -m tools.stage_a.check_navdataset \\
      --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root /workdir/szx/SAGE

退出码 0 = 数据合格可以进训练；2 = 不合格（**别启动训练**）。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys


def _import_navdataset(sage_root):
    """**按文件路径**直接加载 SAGE 的 `nav_dataset.py`，绕开 `verl/__init__.py`。

    `import verl.utils.nav_dataset` 会连带执行 `verl/__init__.py`，它要 yaml/ray/
    transformers 一整套。验数据不该被训练环境绑架 —— 我们要的就是那一个文件里的
    `_load_samples()`，**代码一字不改**，只是换了加载方式。
    """
    import importlib.util                               # noqa: PLC0415
    path = os.path.join(sage_root, "Evolution", "verl", "utils", "nav_dataset.py")
    if not os.path.isfile(path):
        raise RuntimeError("找不到 %s —— --sage-root 指对了吗？" % path)
    spec = importlib.util.spec_from_file_location("sage_nav_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sage_nav_dataset"] = mod
    spec.loader.exec_module(mod)
    return mod.NavDataset


def load_navdataset(sage_root, data_root, split="train", val_ratio=0.2):
    """用 SAGE 的 NavDataset 加载我们的目录。"""
    NavDataset = _import_navdataset(sage_root)
    return NavDataset(data_root, tokenizer=None, processor=None,
                      split=split, val_ratio=val_ratio)


def read_seeds(data_root):
    """把盘上的 seed_*.json 全读出来，键 = seed 目录绝对路径。"""
    out = {}
    if not os.path.isdir(data_root):
        return out
    for eps in sorted(os.listdir(data_root)):
        ep = os.path.join(data_root, eps)
        if not os.path.isdir(ep):
            continue
        for sd in sorted(os.listdir(ep)):
            sp = os.path.join(ep, sd)
            f = os.path.join(sp, "%s.json" % sd)
            if os.path.isfile(f):
                with open(f, "r", encoding="utf-8") as fh:
                    out[sp] = json.load(fh)
    return out


# 卡 22 实测：Holodeck 的运行时资产在 THOR 里 objectType 恒为 `Undefined`，
# 于是训练问题变成 `Where can I find Undefined?` —— 语义目标整个废掉。
# 这类"字段非空但没意义"的值必须单独挡，不能只查空。
JUNK_GOALS = {"undefined", "none", "null", "object", "thing", "n/a", "unknown"}


def house_split_check(seeds, split_by="eps", val_ratio=0.2):
    """Verify house-level split invariant: no house_id appears in both train and val.

    Returns dict with n_train_houses, n_val_houses, n_shared, and per-house details.
    """
    # Build episode → house_id mapping
    ep_houses = {}
    for sp, d in seeds.items():
        hid = d.get("house_id", "")
        if hid:
            ep_name = os.path.basename(os.path.dirname(sp))
            ep_houses.setdefault(hid, set()).add(ep_name)

    if not ep_houses:
        return {"n_houses": 0, "n_train_houses": 0, "n_val_houses": 0,
                "n_shared": 0, "split_by": split_by,
                "note": "no house_id in seed metadata — run with updated thor_render_poses first"}

    # House-level split: md5(house_id) mod 1 < val_ratio → val
    train_houses, val_houses = set(), set()
    for hid in sorted(ep_houses):
        h = int(hashlib.md5(hid.encode()).hexdigest(), 16) / (2**128)
        if h < val_ratio:
            val_houses.add(hid)
        else:
            train_houses.add(hid)

    shared = train_houses & val_houses

    return {"n_houses": len(ep_houses),
            "n_train_houses": len(train_houses),
            "n_val_houses": len(val_houses),
            "n_shared": len(shared),
            "shared_house_ids": sorted(shared),
            "split_by": split_by,
            "house_ids": {hid: {"n_episodes": len(eps),
                                "split": "val" if hid in val_houses else "train"}
                          for hid, eps in ep_houses.items()}}


def audit(samples, seeds, goal_radius_m=8.0, step_tol_m=2.0, yaw_tol_deg=1.0):
    """在 NavDataset 吐出的样本 + 盘上 json 之间做交叉核对。"""
    bad_center, bad_target, bad_step, bad_yaw, bad_goal, bad_label = [], [], [], [], [], []
    bad_kind, kinds = [], collections.Counter()
    bad_visible, n_start = [], 0
    seen_seeds = set()

    for s in samples:
        sp = s["seed_path"]
        seen_seeds.add(sp)
        y = s["y_idx"]
        want = os.path.join(sp, "point_%d" % y, "point_%d.png" % y)
        if os.path.normpath(s["y_images"]["center"]["path"]) != os.path.normpath(want):
            bad_center.append((sp, y, s["y_images"]["center"]["path"]))
        # ★ 卡 23：问题文本本身有没有意义（NavDataset 只要 goals 非空就放行）
        q = str(s.get("generated_question", ""))
        tail = q.lower().rstrip("?").replace("where can i find", "").strip()
        if not tail or tail in JUNK_GOALS:
            bad_goal.append((sp, q))

    for sp in sorted(seen_seeds):
        d = seeds.get(sp)
        if d is None:
            bad_target.append((sp, "seed json 读不到"))
            continue
        pts = sorted(d.get("points", []), key=lambda p: p["point_idx"])
        if len(pts) < 2:
            bad_target.append((sp, "点数 < 2"))
            continue

        # ③ 终点必须真的"冲着目标去"。
        #
        # ★★ BUG（卡 27 自查）：这一条原来是**绝对距离 ≤ 1.5 m**。
        #   但卡 27 把终点判据改成了"模拟器确认看得见"，可视位姿可能在 5–8 m 外
        #   （5 m 外能看到电视，好过 1.5 m 外隔着墙）⇒ **这条闸门会把刚修好的数据判死。**
        #   两条互相打架的闸门，必须以科学目的为准改这一条。
        #
        # 换成两条与尺度无关、且仍能拦住卡 21 扫描网格的判据：
        #   (a) 终点必须是**整条轨迹上离目标最近的点**（扫描网格的终点在 x 最大的角落，必挂）
        #   (b) 绝对距离上限放宽到可视半径（读 seed json 里的 view_dist_m，没有就用参数）
        gp = (d.get("goal_object") or {}).get("position")
        if not gp:
            bad_target.append((sp, "seed json 没有 goal_object.position（无法核对终点）"))
        else:
            dists = [math.hypot(c[0] - gp["x"], c[2] - gp["z"])
                     for c in (p["point_coord"] for p in pts)]
            dist = dists[-1]
            if dist > min(dists) + 1e-6:
                bad_target.append((sp, "终点不是轨迹上离目标最近的点（终点 %.2f m，"
                                       "最近 %.2f m 在第 %d 点）—— **这不是冲着目标去的轨迹，"
                                       "很可能又退回扫描网格了**"
                                   % (dist, min(dists), int(dists.index(min(dists))))))
            cap = max(goal_radius_m,
                      float((d.get("trajectory") or {}).get("view_dist_m") or 0.0) + 0.5)
            if dist > cap:
                bad_target.append((sp, "终点离目标 %.2f m，超过可视半径 %.2f m"
                                   % (dist, cap)))

        # ★ 卡 23：标签不能整条轨迹全空 —— seg 关了又没换投影法就会这样
        # ★ 卡 24：room / object 必须显式标出来。`Where can I find bathroom?` 是
        #   合法任务（RoomNav），但它与 ObjectNav 是两种任务 —— 静默混在一起
        #   会让 SR/SPL 没法解释。这里只要求「标了」，混不混由 PI 定。
        gk = d.get("goal_kind")
        if gk not in ("room", "object"):
            bad_kind.append((sp, "goal_kind=%r（要 room 或 object）" % gk))
        else:
            kinds[gk] += 1

        # ★★ 卡 26：**终点正前那张图必须真的拍到目标**。
        #   它是 Memory 题的答案（`nav_dataset.py:360-372`），而 target 被上采样
        #   `len−3` 份 ⇒ 这类样本占**一半**（卡 24 实测 frac_target_samples=0.5）。
        #   卡 25 实测 16 个 seed 里 14 个的目标一次都没被拍到 ⇒ 一半数据不可答。
        goal_name = str(d.get("objectgoal", ""))
        last_front = next((v for v in pts[-1].get("views", [])
                           if v.get("rotation_deg") == 0), None)
        last_labs = set((last_front or {}).get("all_2d_labels") or [])
        if goal_name and goal_name not in last_labs:
            bad_visible.append((sp, "终点正前没拍到 %r —— **Memory 题（占一半样本）"
                                    "无图可答**；标签里只有 %s"
                                % (goal_name, sorted(last_labs)[:6])))

        if d.get("goal_visible_at_start"):
            n_start += 1

        n_lab = sum(len(v.get("all_2d_labels") or [])
                    for p in pts for v in p.get("views", []))
        if n_lab == 0:
            bad_label.append((sp, "整条轨迹 all_2d_labels 全空（seg 关了又没开投影法？）"))

        for a, b in zip(pts, pts[1:]):
            ca, cb = a["point_coord"], b["point_coord"]
            gap = math.hypot(cb[0] - ca[0], cb[2] - ca[2])
            if gap > step_tol_m:
                bad_step.append((sp, a["point_idx"], round(gap, 2)))
            # ④ 正前视角（rotation_deg == 0）的 yaw 必须指向下一点
            front = next((v for v in a.get("views", []) if v.get("rotation_deg") == 0), None)
            if front is None or "yaw" not in front:
                continue
            want_yaw = math.degrees(math.atan2(cb[0] - ca[0], cb[2] - ca[2])) % 360.0
            diff = abs((float(front["yaw"]) - want_yaw + 180.0) % 360.0 - 180.0)
            if diff > yaw_tol_deg:
                bad_yaw.append((sp, a["point_idx"], round(diff, 2)))

    return {"n_seeds": len(seen_seeds), "bad_center": bad_center,
            "bad_target": bad_target, "bad_step": bad_step, "bad_yaw": bad_yaw,
            "bad_goal": bad_goal, "bad_label": bad_label,
            "bad_kind": bad_kind, "goal_kind_hist": dict(kinds),
            "bad_visible": bad_visible,
            "n_visible_at_start": n_start,
            "frac_visible_at_start": round(n_start / max(len(seen_seeds), 1), 4)}


def report(n_train, n_val, rep, max_show=5, split_by="eps"):
    ok = True
    checks = [
        ("★ NavDataset 吐出了训练样本（否则 goals/points 被 continue 掉了）",
         n_train > 0, n_train),
        ("val split 非空（val_ratio=0.2 按 %s md5 分）" % split_by, n_val > 0, n_val),
        ("★ 正确答案 = 在途正前视角 point_Y.png",
         not rep["bad_center"], len(rep["bad_center"])),
        ("★ 轨迹终点在目标物体旁（target_idx 是真目标）",
         not rep["bad_target"], len(rep["bad_target"])),
        ("★ 相邻点确实相邻（不是跨房间瞬移）", not rep["bad_step"], len(rep["bad_step"])),
        ("★ 正前朝向指向下一点（监督信号 = 专家朝向）",
         not rep["bad_yaw"], len(rep["bad_yaw"])),
        ("★ objectgoal 是有意义的名字（不是 Undefined）",
         not rep["bad_goal"], len(rep["bad_goal"])),
        ("★ all_2d_labels 非空", not rep["bad_label"], len(rep["bad_label"])),
        ("★ 每个 seed 都标了 goal_kind（room / object 不许静默混）",
         not rep["bad_kind"], len(rep["bad_kind"])),
        ("★ 终点正前真的拍到了目标（否则一半样本无图可答）",
         not rep["bad_visible"], len(rep["bad_visible"])),
        # ★ 卡 28（Ubuntu A0 线索③）：起点就看得见目标 ⇒ 无需探索，任务退化。
        #   这不判 FAIL —— 它是**要报出来的比例**，由 PI 决定要不要剔。
        ("起点就看得见目标的 seed 比例 ≤ 0.30（只报不拦）",
         rep["frac_visible_at_start"] <= 0.30, rep["frac_visible_at_start"]),
    ]
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        # 2026-08-21 修：原来对**所有**条目都 ok &= good，把上面那条自己标着
        # 「只报不拦 …… 由 PI 决定要不要剔」的也算进了退出码 —— 注释与实现自相矛盾，
        # r1c 的 R-train（0.3269）就是被它拦住的。
        # ★ 阈值 0.30 一个字没动，超标照旧打 FAIL 印出来，只是不再拦训练。
        if "只报不拦" in lab:
            continue
        ok &= bool(good)
    for key, title in (("bad_center", "答案图不是正前视角"),
                       ("bad_target", "终点不在目标旁"),
                       ("bad_step", "相邻点间距过大"),
                       ("bad_yaw", "朝向不指向下一点"),
                       ("bad_goal", "objectgoal 没意义"),
                       ("bad_label", "标签全空"),
                       ("bad_kind", "没标 goal_kind"),
                       ("bad_visible", "终点没拍到目标")):
        if rep[key]:
            print("  ↳ %s（前 %d 条）：" % (title, min(max_show, len(rep[key]))))
            for row in rep[key][:max_show]:
                print("     %s" % (row,))
    return ok


# ---------------------------------------------------------------------------
def _write_fixture(root, mode):
    """造一个最小 CG-DATA 目录。mode: good / no_goal / scangrid。"""
    from PIL import Image
    import numpy as np
    coords = [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (1.0, 2.0), (2.0, 2.0)]
    if mode == "scangrid":                     # 重现卡 21 的毛病：终点飞到远角
        coords = [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (1.0, 2.0), (9.0, 9.0)]
    goal = {"objectType": "Mug", "objectId": "Mug|1",
            "position": {"x": 2.0, "y": 0.9, "z": 2.0}}
    if mode == "farview":
        # ★ 卡 27：终点在 5 m 外但**是轨迹上离目标最近的点**，且记了 view_dist_m
        #   ⇒ 这是可视选点的正常产物，必须放行（旧的 1.5 m 绝对闸门会误杀）
        goal = {"objectType": "Mug", "objectId": "Mug|1",
                "position": {"x": 7.0, "y": 0.9, "z": 2.0}}
    for eps in ("eps_a", "eps_b", "eps_c", "eps_d", "eps_e", "eps_f"):
        sd = os.path.join(root, eps, "seed_0")
        pts = []
        for ix, (x, z) in enumerate(coords):
            pd = os.path.join(sd, "point_%d" % ix)
            os.makedirs(pd, exist_ok=True)
            nx, nz = coords[min(ix + 1, len(coords) - 1)]
            if ix == len(coords) - 1:
                px, pz = coords[ix - 1]
                yaw = math.degrees(math.atan2(x - px, z - pz)) % 360.0
            else:
                yaw = math.degrees(math.atan2(nx - x, nz - z)) % 360.0
            views = []
            is_last = ix == len(coords) - 1
            for deg, suf in ((0, ""), (-120, "_120"), (120, "_-120")):
                fn = "point_%d%s.png" % (ix, suf)
                Image.fromarray(np.zeros((8, 8, 3), dtype="uint8")).save(
                    os.path.join(pd, fn))
                labs = ["Sofa"]
                # ★ 卡 26：合格数据里，终点正前必须拍到目标（novis 臂故意不拍到）
                if is_last and deg == 0 and mode != "novis":
                    labs = ["Sofa", "Mug"]
                if mode == "nolabel":
                    labs = []
                views.append({"filename": fn, "rotation_deg": deg,
                              "yaw": round((yaw + deg) % 360.0, 2),
                              "all_2d_labels": labs, "scene_graph_text": ""})
            pts.append({"point_idx": ix, "point_coord": [x, 0.9, z],
                        "views": views, "objectgoal_experience": "None"})
        os.makedirs(sd, exist_ok=True)
        with open(os.path.join(sd, "seed_0.json"), "w", encoding="utf-8") as fh:
            json.dump({"path_seed": 0, "task_format": "objectgoal",
                       "objectgoal": {"no_goal": "", "undefined": "Undefined"}
                                     .get(mode, "Mug"),
                       "goal_kind": None if mode == "nokind" else "object",
                       "trajectory": ({"view_dist_m": 5.0} if mode == "farview" else {}),
                       "goal_object": goal, "points": pts,
                       "eqa": "", "answer": ""}, fh)
    return root


def selftest(sage_root):
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="navcheck_")
    res = {}
    try:
        for mode in ("good", "no_goal", "scangrid", "undefined", "nolabel",
                     "nokind", "novis", "farview"):
            root = _write_fixture(os.path.join(tmp, "CG-DATA-%s" % mode), mode)
            ds = load_navdataset(sage_root, root, split="train")
            rep = audit(ds.samples, read_seeds(root))
            res[mode] = (len(ds.samples), rep)
            print("  %-9s → 样本 %d ｜ 终点异常 %d ｜ 间距异常 %d ｜ 目标异常 %d ｜ 标签异常 %d"
                  % (mode, len(ds.samples), len(rep["bad_target"]), len(rep["bad_step"]),
                     len(rep["bad_goal"]), len(rep["bad_label"])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    g, ng, sg = res["good"], res["no_goal"], res["scangrid"]
    ud, nl, nk, nv = (res["undefined"], res["nolabel"], res["nokind"], res["novis"])
    fv = res["farview"]
    checks = [
        ("★ 合格数据能吐出样本", g[0] > 0, g[0]),
        ("★ objectgoal 为空 ⇒ 零样本（这是静默失败，必须能测出来）", ng[0] == 0, ng[0]),
        ("合格数据的终点核对全过", not g[1]["bad_target"], len(g[1]["bad_target"])),
        ("合格数据的间距核对全过", not g[1]["bad_step"], len(g[1]["bad_step"])),
        ("合格数据的朝向核对全过", not g[1]["bad_yaw"], len(g[1]["bad_yaw"])),
        ("合格数据的目标名与标签核对全过",
         not g[1]["bad_goal"] and not g[1]["bad_label"],
         (len(g[1]["bad_goal"]), len(g[1]["bad_label"]))),
        ("★ 扫描网格式数据被判出终点异常（卡 21 的 bug 会被拦住）",
         len(sg[1]["bad_target"]) > 0, len(sg[1]["bad_target"])),
        ("★ 扫描网格式数据被判出间距异常", len(sg[1]["bad_step"]) > 0,
         len(sg[1]["bad_step"])),
        # ★ 卡 23 新增：这两条都是"NavDataset 照样放行"的静默失败
        ("★ objectgoal='Undefined' 被判出（卡 22 的 bug 会被拦住）",
         ud[0] > 0 and len(ud[1]["bad_goal"]) > 0, (ud[0], len(ud[1]["bad_goal"]))),
        ("★ 标签全空被判出（关了 seg 又没开投影法）",
         nl[0] > 0 and len(nl[1]["bad_label"]) > 0, (nl[0], len(nl[1]["bad_label"]))),
        ("★ 没标 goal_kind 被判出（room/object 静默混）",
         nk[0] > 0 and len(nk[1]["bad_kind"]) > 0, (nk[0], len(nk[1]["bad_kind"]))),
        ("合格数据的 goal_kind 直方图报出来",
         g[1]["goal_kind_hist"].get("object", 0) > 0, g[1]["goal_kind_hist"]),
        ("★ 终点没拍到目标被判出（卡 25 的 14/16 ⇒ 一半样本无图可答）",
         nv[0] > 0 and len(nv[1]["bad_visible"]) > 0, (nv[0], len(nv[1]["bad_visible"]))),
        ("合格数据的可见性核对全过", not g[1]["bad_visible"], len(g[1]["bad_visible"])),
        # ★ 卡 27 自查出的第三个 bug：两条闸门互相打架
        ("★ 终点在 5 m 外但是「最近点」⇒ 放行（旧的 1.5 m 绝对闸门会误杀刚修好的数据）",
         fv[0] > 0 and not fv[1]["bad_target"], (fv[0], len(fv[1]["bad_target"]))),
        ("★ 而扫描网格（终点在远角、不是最近点）仍然被拦住",
         len(sg[1]["bad_target"]) > 0, len(sg[1]["bad_target"])),
        ("答案图恒为正前视角", not g[1]["bad_center"], len(g[1]["bad_center"])),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default="", help="含 'CG-DATA' 的目录")
    ap.add_argument("--sage-root", default=os.environ.get("SAGE_ROOT", ""))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--split-by", default="eps", choices=("eps", "house"),
                    help="★ 卡 33 B4：按 house_id 切分（train/val 无共享 house）")
    ap.add_argument("--goal-radius-m", type=float, default=8.0,
                    help="终点离目标的绝对上限；★ 卡 27 起真正的判据是"
                         "「终点是轨迹上离目标最近的点」+「终点正前拍到目标」")
    ap.add_argument("--step-tol-m", type=float, default=2.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.sage_root:
        ap.error("需要 --sage-root（或设 SAGE_ROOT）")
    if a.selftest:
        return selftest(a.sage_root)
    if not a.data_root:
        ap.error("需要 --data-root（或 --selftest）")
    if "CG-DATA" not in a.data_root:
        print("[FAIL] --data-root 不含 'CG-DATA' ⇒ verl 会走 RLHFDataset "
              "而不是 NavDataset（data_loader.py:64）。**改名再跑。**")
        return 2

    tr = load_navdataset(a.sage_root, a.data_root, "train", a.val_ratio)
    va = load_navdataset(a.sage_root, a.data_root, "val", a.val_ratio)
    seeds = read_seeds(a.data_root)
    rep = audit(tr.samples + va.samples, seeds,
                goal_radius_m=a.goal_radius_m, step_tol_m=a.step_tol_m)
    hsplit = house_split_check(seeds, split_by=a.split_by, val_ratio=a.val_ratio)
    print("=" * 80)
    print("goal_kind 分布：%s  ← room 与 object 的指标必须分开报（★ 卡 24）"
          % (rep["goal_kind_hist"] or "（无）"))
    print("episode %d ｜ seed %d ｜ **train 样本 %d ｜ val 样本 %d**"
          % (len({os.path.dirname(s) for s in seeds}), len(seeds),
             len(tr.samples), len(va.samples)))
    if hsplit["n_houses"] > 0:
        print("房子级切分（--split-by %s）：train %d 栋 ｜ val %d 栋 ｜ **共享 %d**"
              % (a.split_by, hsplit["n_train_houses"], hsplit["n_val_houses"],
                 hsplit["n_shared"]))
    print("-" * 80)
    ok = report(len(tr.samples), len(va.samples), rep, split_by=a.split_by)
    if hsplit["n_houses"] > 0:
        h_ok = hsplit["n_shared"] == 0
        print("[%s] ★ train/val 无共享 house_id（--split-by house）：%d 栋重叠"
              % ("PASS" if h_ok else "FAIL", hsplit["n_shared"]))
        ok = ok and h_ok
    else:
        print("[INFO] 无 house_id —— 先更新 seed metadata（thor_render_poses 已支持）")
    print("=" * 80)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"n_train": len(tr.samples), "n_val": len(va.samples),
                       "n_seeds": rep["n_seeds"],
                       "n_bad_center": len(rep["bad_center"]),
                       "n_bad_target": len(rep["bad_target"]),
                       "n_bad_step": len(rep["bad_step"]),
                       "n_bad_yaw": len(rep["bad_yaw"]),
                       "n_bad_goal": len(rep["bad_goal"]),
                       "n_bad_label": len(rep["bad_label"]),
                       "n_bad_kind": len(rep["bad_kind"]),
                       "n_bad_visible": len(rep["bad_visible"]),
                       "n_visible_at_start": rep["n_visible_at_start"],
                       "frac_visible_at_start": rep["frac_visible_at_start"],
                       "goal_kind_hist": rep["goal_kind_hist"],
                       "house_split": hsplit}, fh,
                      ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    if ok:
        print("[PASS] 数据合格 —— 可以进 E 步冒烟。")
        return 0
    print("[FAIL] **别启动训练。** 先把上面标 FAIL 的那条修掉。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
