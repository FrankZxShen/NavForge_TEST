#!/usr/bin/env python3
"""造一套**送分题**，判定"模型到底有没有在看图" —— 两臂设计，带安慰剂。

# 要回答的问题

卡 24 实测：128 条 rollout 里模型说出的索引 **127 次是 0**，1/2/3 一次没出现；
按 GT 索引分层，`GT=0` 那层 acc **0.969**、`GT=1` 那层 acc **0.000**。
这有两种完全不同的解释，后续动作也完全不同：

| 解释 | 该做什么 |
|---|---|
| **A. 模型看得见，只是这题太难/标签太吵** | 加数据、降噪、SFT 都有用 |
| **B. 模型根本没在用图（图文对齐坏了 / 位置偏置）** | 加数据毫无意义，得先修 prompt 或图序 |

**分辨它们不需要新渲染，也不需要训练。** 用我们已有的 seg 标签就能造：

* **easy 臂**：正确答案那张图**确实拍到了目标物体**，三个干扰项**确实没有**。
* **null 臂（安慰剂）**：**四张图都没有**目标物体 —— 谁也答不出。

读法（和插墙旋钮的 A/C/B 一个道理，差值才是信号）：

    acc(easy) − acc(null) ≈ 0   ⇒ **解释 B**：模型压根没在看图
    acc(easy) ≫ acc(null)       ⇒ **解释 A**：看得见，问题在难度/噪声

# 怎么造（不新渲一张图）

从已渲好的 CG-DATA 里挑：`hit` = 正前视角的 `all_2d_labels` 里有 objectgoal 的点；
`miss` = 三个视角都没有的点。然后拼一个 **2 点** 的 probe seed：

    point_0/  三视角全用 miss 的图
    point_1/  point_1.png = hit 的正前图；两张侧视图**也用 miss 的图**
              （NavDataset 要求三个文件都在，但我们要干扰项干净）

2 点 ⇒ `sorted_indices=[0,1]` ⇒ Y 只能是 1 ⇒ **每个 probe seed 恰好一条样本**，
且 `y_idx == target_idx` ⇒ GT 是 `Memory Image i`（`nav_dataset.py:360-372`）。
候选池 5 张，抽 3 张全是 miss ⇒ **正确答案是唯一拍到目标的那张**。

⚠ 这是**诊断集，不是训练集**：point_1 的侧视图是拼进来的，不构成真实轨迹。
所以它落在单独的目录（默认 `CG-DATA-PROBE-{easy,null}`），**永远不要混进训练数据**。
manifest 里记了每条的来源，可追溯。

# 用法

    python -m tools.stage_a.make_probe_set --selftest
    python -m tools.stage_a.make_probe_set \\
      --src "$NAVFORGE_WORK/CG-DATA-Holodeck" \\
      --out-root "$NAVFORGE_WORK/probe" --max-per-seed 4

退出码 0 = 两臂都造够了；2 = 造不出（多半是 hit 点太少，回传诊断表）。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil


def load_seeds(src):
    """读 CG-DATA 里所有 seed_*.json，返回 [(seed_dir, dict)]。"""
    out = []
    if not os.path.isdir(src):
        return out
    for eps in sorted(os.listdir(src)):
        ep = os.path.join(src, eps)
        if not os.path.isdir(ep):
            continue
        for sd in sorted(os.listdir(ep)):
            sp = os.path.join(ep, sd)
            f = os.path.join(sp, "%s.json" % sd)
            if os.path.isfile(f):
                with open(f, "r", encoding="utf-8") as fh:
                    out.append((sp, json.load(fh)))
    return out


def _front(point):
    for v in point.get("views", []):
        if v.get("rotation_deg") == 0:
            return v
    return None


def classify_points(seed, goal):
    """把点分成 hit / miss。

    hit  = **正前视角**的标签里有 goal（正前图才会当正确答案）
    miss = **三个视角全都没有** goal（这样它当干扰项才干净）
    """
    hit, miss = [], []
    for p in seed.get("points", []):
        labs = [set(v.get("all_2d_labels") or []) for v in p.get("views", [])]
        f = _front(p)
        fl = set((f or {}).get("all_2d_labels") or [])
        if goal in fl:
            hit.append(p)
        elif not any(goal in s for s in labs):
            miss.append(p)
    return hit, miss


def _views_of(point):
    """按 (rotation_deg) 排出三视角，返回 {suffix: filename}。"""
    out = {}
    for v in point.get("views", []):
        deg = v.get("rotation_deg")
        out[{0: "", -120: "_120", 120: "_-120"}.get(deg, "?")] = v.get("filename")
    return out


def build_item(src_seed_dir, seed, hit, miss_a, miss_b, dst_dir, arm, link=True):
    """拼一条 probe。`arm='easy'` 用 hit 当正确答案；`arm='null'` 用 miss 顶替。

    两臂**唯一的差别**就是 point_1 的正前图有没有拍到目标 —— 其余完全一致。
    """
    center_src = hit if arm == "easy" else miss_b
    os.makedirs(dst_dir, exist_ok=True)
    plan = [
        # (目标点目录, 目标文件名, 源点, 源文件后缀)
        (0, "point_0.png", miss_a, ""), (0, "point_0_120.png", miss_a, "_120"),
        (0, "point_0_-120.png", miss_a, "_-120"),
        (1, "point_1.png", center_src, ""),
        # ★ 侧视图故意用 miss 的图 —— 干扰项必须干净
        (1, "point_1_120.png", miss_b, "_120"), (1, "point_1_-120.png", miss_b, "_-120"),
    ]
    for pid, dst_name, src_pt, suf in plan:
        pdir = os.path.join(dst_dir, "point_%d" % pid)
        os.makedirs(pdir, exist_ok=True)
        srcf = os.path.join(src_seed_dir, "point_%d" % src_pt["point_idx"],
                            _views_of(src_pt).get(suf, ""))
        dstf = os.path.join(pdir, dst_name)
        if os.path.exists(dstf):
            os.remove(dstf)
        if link:
            os.symlink(os.path.abspath(srcf), dstf)
        else:
            shutil.copyfile(srcf, dstf)

    def mk(pid, src_pt, center_pt):
        views = []
        for deg, suf in ((0, ""), (-120, "_120"), (120, "_-120")):
            who = center_pt if deg == 0 else src_pt
            v = next((x for x in who.get("views", []) if x.get("rotation_deg") == deg),
                     {}) if deg == 0 else \
                next((x for x in src_pt.get("views", []) if x.get("rotation_deg") == deg), {})
            views.append({"filename": "point_%d%s.png" % (pid, suf),
                          "rotation_deg": deg, "yaw": v.get("yaw", 0.0),
                          "all_2d_labels": list(v.get("all_2d_labels") or []),
                          "scene_graph_text": v.get("scene_graph_text", "")})
        return {"point_idx": pid, "point_coord": src_pt.get("point_coord", [0, 0, 0]),
                "views": views, "objectgoal_experience": "None",
                "eqa_experience": "None"}

    out = {"path_seed": 0, "scene_id": os.path.basename(dst_dir),
           "task_format": "objectgoal", "objectgoal": seed["objectgoal"],
           "goal_kind": seed.get("goal_kind", "object"),
           "goal_object": seed.get("goal_object", {}),
           "probe_arm": arm, "probe_source": src_seed_dir,
           "points": [mk(0, miss_a, miss_a), mk(1, miss_b, center_src)],
           "eqa": "", "answer": ""}
    with open(os.path.join(dst_dir, "seed_0.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    return out


def build(src, out_root, max_per_seed=4, seed=0, link=True):
    rng = random.Random(seed)
    seeds = load_seeds(src)
    diag, made = [], {"easy": 0, "null": 0}
    manifest = []
    for sp, d in seeds:
        goal = d.get("objectgoal", "")
        hits, misses = classify_points(d, goal)
        diag.append({"seed": sp, "goal": goal, "n_hit": len(hits),
                     "n_miss": len(misses), "n_points": len(d.get("points", []))})
        if not hits or len(misses) < 2:
            continue                      # 造不出干净的题，跳过（诊断表里有记录）
        k = min(max_per_seed, len(hits))
        for i, h in enumerate(rng.sample(hits, k)):
            ma, mb = rng.sample(misses, 2)
            tag = "%s_%d" % (os.path.basename(os.path.dirname(sp)), i)
            for arm in ("easy", "null"):
                dst = os.path.join(out_root, "CG-DATA-PROBE-%s" % arm,
                                   "eps_%s" % tag, "seed_0")
                build_item(sp, d, h, ma, mb, dst, arm, link=link)
                made[arm] += 1
            manifest.append({"tag": tag, "source": sp, "goal": goal,
                             "hit_idx": h["point_idx"],
                             "miss_idx": [ma["point_idx"], mb["point_idx"]]})
    return made, manifest, diag


# ---------------------------------------------------------------------------
def _fixture(root):
    """造一个最小 CG-DATA：4 个点，其中 point_2 正前拍到了 'mug'。"""
    from PIL import Image
    import numpy as np
    sd = os.path.join(root, "eps_x", "seed_0")
    pts = []
    for ix in range(4):
        pdir = os.path.join(sd, "point_%d" % ix)
        os.makedirs(pdir, exist_ok=True)
        views = []
        for deg, suf in ((0, ""), (-120, "_120"), (120, "_-120")):
            fn = "point_%d%s.png" % (ix, suf)
            Image.fromarray(np.zeros((8, 8, 3), dtype="uint8")).save(
                os.path.join(pdir, fn))
            labs = ["sofa"]
            if ix == 2 and deg == 0:
                labs = ["sofa", "mug"]
            views.append({"filename": fn, "rotation_deg": deg, "yaw": 0.0,
                          "all_2d_labels": labs, "scene_graph_text": ""})
        pts.append({"point_idx": ix, "point_coord": [ix, 0.9, 0.0], "views": views,
                    "objectgoal_experience": "None"})
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "seed_0.json"), "w", encoding="utf-8") as fh:
        json.dump({"path_seed": 0, "task_format": "objectgoal", "objectgoal": "mug",
                   "goal_kind": "object",
                   "goal_object": {"name": "mug", "position": {"x": 2, "y": 0, "z": 0}},
                   "points": pts, "eqa": "", "answer": ""}, fh)
    return root


def selftest(sage_root=""):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="probeset_")
    ok = True
    try:
        src = _fixture(os.path.join(tmp, "CG-DATA-src"))
        made, man, diag = build(src, os.path.join(tmp, "probe"), max_per_seed=2, link=False)
        easy = os.path.join(tmp, "probe", "CG-DATA-PROBE-easy")
        null = os.path.join(tmp, "probe", "CG-DATA-PROBE-null")

        def read(root):
            sd = os.path.join(root, os.listdir(root)[0], "seed_0")
            with open(os.path.join(sd, "seed_0.json"), "r", encoding="utf-8") as fh:
                return sd, json.load(fh)
        sde, de = read(easy)
        sdn, dn = read(null)
        goal = "mug"
        e_center = next(v for v in de["points"][1]["views"] if v["rotation_deg"] == 0)
        n_center = next(v for v in dn["points"][1]["views"] if v["rotation_deg"] == 0)
        e_others = [v for p in de["points"] for v in p["views"]
                    if not (p["point_idx"] == 1 and v["rotation_deg"] == 0)]
        files = [os.path.join(sde, "point_%d" % p, f)
                 for p in (0, 1) for f in os.listdir(os.path.join(sde, "point_%d" % p))]

        checks = [
            ("诊断表认出了 hit / miss", diag[0]["n_hit"] == 1 and diag[0]["n_miss"] == 3,
             (diag[0]["n_hit"], diag[0]["n_miss"])),
            ("两臂各造了同样多条", made["easy"] == made["null"] == 1, made),
            ("★ easy 臂：正确答案那张图确实有目标", goal in e_center["all_2d_labels"],
             e_center["all_2d_labels"]),
            ("★ easy 臂：三个干扰项都没有目标",
             all(goal not in (v["all_2d_labels"] or []) for v in e_others),
             [v["all_2d_labels"] for v in e_others]),
            ("★ null 臂（安慰剂）：正确答案那张图也没有目标",
             goal not in n_center["all_2d_labels"], n_center["all_2d_labels"]),
            ("★ 两臂唯一差别就是那张正前图，其余文件名一一对应",
             sorted(os.listdir(os.path.join(sde, "point_1")))
             == sorted(os.listdir(os.path.join(sdn, "point_1"))),
             sorted(os.listdir(os.path.join(sde, "point_1")))),
            ("恰好 2 个点 ⇒ NavDataset 每个 seed 只出 1 条样本",
             len(de["points"]) == 2, len(de["points"])),
            ("六张图都真的落盘了", len(files) == 6, len(files)),
            ("文件名与 SAGE 契约一致",
             sorted(os.listdir(os.path.join(sde, "point_1")))
             == ["point_1.png", "point_1_-120.png", "point_1_120.png"],
             sorted(os.listdir(os.path.join(sde, "point_1")))),
            ("★ 目录名含 CG-DATA（NavDataset 靠它分流）",
             "CG-DATA" in easy and "CG-DATA" in null, "ok"),
            ("★ 标了 probe_arm，可追溯、不会误当训练集",
             de["probe_arm"] == "easy" and dn["probe_arm"] == "null"
             and de["probe_source"], de["probe_arm"]),
            ("objectgoal 透传（否则 NavDataset 会 continue 掉）",
             de["objectgoal"] == "mug", de["objectgoal"]),
            ("manifest 记了来源", len(man) == 1 and man[0]["hit_idx"] == 2, man),
            ("没有 hit 时安静跳过而不是造假题",
             build(_fixture_nohit(os.path.join(tmp, "CG-DATA-nohit")),
                   os.path.join(tmp, "probe2"), link=False)[0] == {"easy": 0, "null": 0},
             "skipped"),
        ]
        for lab, good, got in checks:
            print("[%s] %-50s got=%s" % ("PASS" if good else "FAIL", lab, got))
            ok &= bool(good)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _fixture_nohit(root):
    """目标物体一次都没被拍到 ⇒ 造不出送分题。"""
    _fixture(root)
    sd = os.path.join(root, "eps_x", "seed_0", "seed_0.json")
    with open(sd, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    for p in d["points"]:
        for v in p["views"]:
            v["all_2d_labels"] = ["sofa"]
    with open(sd, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="", help="已渲好的 CG-DATA 目录")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--max-per-seed", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="复制而不是软链（跨机时用）")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.src or not a.out_root:
        ap.error("需要 --src 和 --out-root（或 --selftest）")

    made, man, diag = build(a.src, a.out_root, a.max_per_seed, a.seed, link=not a.copy)
    print("=" * 84)
    print("源 seed %d ｜ **easy 臂 %d 条 ｜ null 臂 %d 条**"
          % (len(diag), made["easy"], made["null"]))
    print("-" * 84)
    usable = sum(1 for r in diag if r["n_hit"] > 0 and r["n_miss"] >= 2)
    print("可用源 seed %d/%d（要求：≥1 个正前拍到目标的点，且 ≥2 个完全没拍到的点）"
          % (usable, len(diag)))
    for r in diag[:8]:
        print("   %-46s goal=%-22s hit %d ｜ miss %d ｜ 点 %d"
              % (os.path.basename(os.path.dirname(r["seed"])), r["goal"][:22],
                 r["n_hit"], r["n_miss"], r["n_points"]))
    print("-" * 84)
    print("落盘：%s/CG-DATA-PROBE-{easy,null}" % a.out_root)
    print("读法：**acc(easy) − acc(null)** 才是信号。")
    print("      ≈ 0  ⇒ 模型压根没在看图（先修图文对齐 / 图序，加数据没用）")
    print("      ≫ 0  ⇒ 模型看得见，问题在难度与标签噪声（SFT / 降噪有用）")
    print("⚠ 这是诊断集，**永远不要混进训练数据**（seed json 里有 probe_arm 标记）。")
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"made": made, "manifest": man, "diagnostics": diag},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    if made["easy"] == 0:
        print("[FAIL] 一条都造不出 —— 多半是 seg 标签里没有 objectgoal（目标太小/太远）。"
              "把上面的诊断表回传。")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
