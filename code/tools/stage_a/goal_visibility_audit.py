#!/usr/bin/env python3
"""查一件卡 25 挖出来的事：**目标物体到底有没有被拍进过任何一张图**。

# 卡 25 的发现

造送分题时，16 个 seed 里 **14 个 `hit=0`** —— objectgoal 在**全部 24–30 张图**里
一次都没出现过，尽管轨迹**按构造结束在离它 1.5 m 以内**。

而 `NavDataset` 的样本有**整整一半**是终点的 Memory 题
（`nav_dataset.py:250-257` 对 target 上采样 `len−3` 份；卡 24 实测
`frac_target_samples = 0.5`、GT 里 `M*` 占 384/768）。

⇒ **一半的训练数据在问"哪张图里有电视"，而没有一张图里有电视。**
这不是模型的问题，是数据的问题。**在修好它之前，"模型有没有在看图"这个问题问不了。**

# 三种可能，本模块**不用 GPU、不重渲**就能分开前两种

| 假设 | 签名 | 怎么办 |
|---|---|---|
| **① 名字对不上**：`objectgoal` 与 seg 标签由不同路径生成 | 标签里有个**很像**的名字（如 `abstract_painting-1 (living room)` vs `abstract_painting`） | 统一命名 |
| **② 镜头没对着它**：终点朝向沿用行进方向，目标在身后 | 标签里**没有任何相似名**，但目标类别的**同类物**出现过 | 终点改为朝向目标 |
| **③ 分割不上报运行时资产** | 该房子**所有** Objaverse 资产都不在标签里 | 换标注方式 |

判据用 `difflib` 的相似度，**只报证据不下结论** —— 真正的裁决要靠卡 26 的对照渲染。

# 用法

    python -m tools.stage_a.goal_visibility_audit --selftest
    python -m tools.stage_a.goal_visibility_audit \\
      --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --out audit.json

退出码 0 = 每个 seed 的目标都至少被拍到过一次；2 = 有 seed 一次都没拍到（**数据有问题**）。
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os


def load_seeds(root):
    out = []
    if not os.path.isdir(root):
        return out
    for eps in sorted(os.listdir(root)):
        ep = os.path.join(root, eps)
        if not os.path.isdir(ep):
            continue
        for sd in sorted(os.listdir(ep)):
            sp = os.path.join(ep, sd)
            f = os.path.join(sp, "%s.json" % sd)
            if os.path.isfile(f):
                with open(f, "r", encoding="utf-8") as fh:
                    out.append((sp, json.load(fh)))
    return out


def audit_seed(seed, near_cutoff=0.60):
    """一个 seed：目标在哪些点/视角出现过；没出现就找最像的标签。"""
    goal = str(seed.get("objectgoal", ""))
    pts = sorted(seed.get("points", []), key=lambda p: p["point_idx"])
    last = pts[-1]["point_idx"] if pts else -1

    seen, labels = [], collections.Counter()
    for p in pts:
        for v in p.get("views", []):
            labs = v.get("all_2d_labels") or []
            labels.update(labs)
            if goal in labs:
                seen.append((p["point_idx"], v.get("rotation_deg")))

    front_last = [d for (i, d) in seen if i == last and d == 0]
    near = []
    if not seen and goal:
        # ① 名字对不上？找最像的标签
        for lab, cnt in labels.items():
            r = difflib.SequenceMatcher(None, goal.lower(), str(lab).lower()).ratio()
            if r >= near_cutoff:
                near.append({"label": lab, "ratio": round(r, 3), "count": cnt})
        near.sort(key=lambda x: -x["ratio"])
    return {"seed": seed.get("scene_id", ""), "goal": goal,
            "n_points": len(pts), "n_labels_union": len(labels),
            "seen_at": seen[:12], "n_seen": len(seen),
            "visible_in_last_front": bool(front_last),
            "near_matches": near[:5],
            "top_labels": [l for l, _ in labels.most_common(8)]}


def summarize(rows):
    n = len(rows)
    never = [r for r in rows if r["n_seen"] == 0]
    withnear = [r for r in never if r["near_matches"]]
    empty = [r for r in rows if r["n_labels_union"] == 0]
    return {"n_seeds": n,
            "n_goal_never_seen": len(never),
            "frac_goal_never_seen": round(len(never) / max(n, 1), 4),
            "n_visible_in_last_front": sum(1 for r in rows if r["visible_in_last_front"]),
            "n_never_but_near_match": len(withnear),
            "n_seeds_with_no_labels_at_all": len(empty)}


def verdict(s):
    """只在证据足够时给指向，否则明说不确定。"""
    if s["n_seeds"] == 0:
        return "NO-DATA", "没读到任何 seed"
    if s["n_seeds_with_no_labels_at_all"] == s["n_seeds"]:
        return "假设③", "所有 seed 的标签全空 ⇒ 分割根本没上报 ⇒ 换标注方式"
    if s["n_goal_never_seen"] == 0:
        return "OK", "每个 seed 的目标都至少被拍到过一次"
    if s["n_never_but_near_match"] >= max(1, s["n_goal_never_seen"] // 2):
        return "假设①", ("过半「没拍到」的 seed 在标签里有**很像的名字** ⇒ "
                         "多半是命名对不上，统一命名即可")
    return "假设②", ("没拍到，且标签里也没有相似名 ⇒ 多半是**镜头没对着它**"
                     "（终点朝向沿用了行进方向）⇒ 卡 26 的对照渲染裁决")


# ---------------------------------------------------------------------------
def _mk(goal, label_plan):
    """label_plan[i] = 第 i 个点三个视角各自的标签列表。"""
    pts = []
    for i, views in enumerate(label_plan):
        vs = []
        for (deg, suf), labs in zip(((0, ""), (-120, "_120"), (120, "_-120")), views):
            vs.append({"filename": "point_%d%s.png" % (i, suf), "rotation_deg": deg,
                       "all_2d_labels": list(labs), "scene_graph_text": ""})
        pts.append({"point_idx": i, "views": vs})
    return {"scene_id": "s", "objectgoal": goal, "points": pts}


def selftest():
    S = ["sofa"]
    ok_seed = _mk("mug", [[S, S, S], [S, S, ["sofa", "mug"]]])
    last_front = _mk("mug", [[S, S, S], [["mug"], S, S]])
    never = _mk("mug", [[S, S, S], [S, S, S]])
    namemis = _mk("abstract_painting",
                  [[["abstract_painting-1 (living room)"], S, S], [S, S, S]])
    nolabels = _mk("mug", [[[], [], []], [[], [], []]])

    a_ok, a_lf = audit_seed(ok_seed), audit_seed(last_front)
    a_nv, a_nm, a_nl = audit_seed(never), audit_seed(namemis), audit_seed(nolabels)

    checks = [
        ("拍到过就记下点与视角", a_ok["n_seen"] == 1 and a_ok["seen_at"] == [(1, 120)],
         a_ok["seen_at"]),
        ("★ 终点正前是否拍到，单独一列（那是 Memory 题的答案图）",
         a_lf["visible_in_last_front"] and not a_ok["visible_in_last_front"],
         (a_lf["visible_in_last_front"], a_ok["visible_in_last_front"])),
        ("★ 一次都没拍到会被判出（卡 25 的 14/16）", a_nv["n_seen"] == 0, a_nv["n_seen"]),
        ("★ 假设①：有相似名时列出来",
         a_nm["n_seen"] == 0 and a_nm["near_matches"]
         and a_nm["near_matches"][0]["label"] == "abstract_painting-1 (living room)",
         a_nm["near_matches"][:1]),
        ("★ 假设②：没相似名就不硬凑", a_nv["near_matches"] == [], a_nv["near_matches"]),
        ("标签全空单独统计（假设③）", a_nl["n_labels_union"] == 0, a_nl["n_labels_union"]),
        ("汇总：全好 ⇒ OK", verdict(summarize([a_ok, a_lf]))[0] == "OK",
         verdict(summarize([a_ok, a_lf]))[0]),
        ("★ 汇总：多数没拍到且有相似名 ⇒ 指向假设①",
         verdict(summarize([a_nm, a_nm, a_ok]))[0] == "假设①",
         verdict(summarize([a_nm, a_nm, a_ok]))[0]),
        ("★ 汇总：没拍到也没相似名 ⇒ 指向假设②",
         verdict(summarize([a_nv, a_nv, a_ok]))[0] == "假设②",
         verdict(summarize([a_nv, a_nv, a_ok]))[0]),
        ("汇总：标签全空 ⇒ 指向假设③",
         verdict(summarize([a_nl, a_nl]))[0] == "假设③",
         verdict(summarize([a_nl, a_nl]))[0]),
        ("复刻卡 25 的比例：14/16 没拍到",
         summarize([a_nv] * 14 + [a_ok] * 2)["frac_goal_never_seen"] == 0.875,
         summarize([a_nv] * 14 + [a_ok] * 2)["frac_goal_never_seen"]),
        ("空数据不炸", verdict(summarize([]))[0] == "NO-DATA", "ok"),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default="")
    ap.add_argument("--near-cutoff", type=float, default=0.60)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.data_root:
        ap.error("需要 --data-root（或 --selftest）")

    seeds = load_seeds(a.data_root)
    rows = [audit_seed(d, a.near_cutoff) for _sp, d in seeds]
    s = summarize(rows)
    tag, why = verdict(s)

    print("=" * 88)
    print("seed %d ｜ **目标一次都没拍到的 %d（%.1f%%）** ｜ 终点正前拍到的 %d ｜ "
          "没拍到但有相似名的 %d"
          % (s["n_seeds"], s["n_goal_never_seen"], 100 * s["frac_goal_never_seen"],
             s["n_visible_in_last_front"], s["n_never_but_near_match"]))
    print("-" * 88)
    for r in rows[:20]:
        mark = "✅" if r["n_seen"] else "❌"
        print("  %s %-26s 出现 %2d 次 ｜ 终点正前 %s ｜ 标签并集 %d"
              % (mark, r["goal"][:26], r["n_seen"],
                 "有" if r["visible_in_last_front"] else "无", r["n_labels_union"]))
        if r["near_matches"]:
            print("       相似名：%s"
                  % ", ".join("%s(%.2f)" % (m["label"][:34], m["ratio"])
                              for m in r["near_matches"][:3]))
    print("-" * 88)
    print("**指向：%s** —— %s" % (tag, why))
    print("⚠ 这一步只给证据方向，**裁决要靠卡 26 的对照渲染**"
          "（终点加一张朝向目标的图，看目标进不进标签）。")
    print("=" * 88)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "verdict": tag, "why": why, "rows": rows},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if s["n_goal_never_seen"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
