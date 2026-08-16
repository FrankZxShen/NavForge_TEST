#!/usr/bin/env python3
"""渲染之后、打包之前：把两臂裁到**逐题面类型精确相等**。

# 为什么需要

`arm_filter` 的裁齐（`EXCLUSION_RULES §2.4`）是**房子级、渲染之前**的。
但渲染本身会掉 episode，而且掉得不对称：第 2 轮 D 臂实测

    4× 渲不出 image goal ｜ 3× 轨迹太短 ｜ 1× 无唯一描述 ｜ 1× 正对着拍不到

若 D 掉了 4 个 imagegoal 而 R 掉了 1 个，两臂的**题面配比**就不一样了 ——
那么 D 与 R 的差就可能只是"练了哪类题"，而不是"配方是否失败驱动"。
这是本项目要测的唯一变量，不能被这种事污染。

⚠ **不靠重渲来补齐。** 改渲染参数会改指纹，已渲的全部作废；
而且"补到齐为止"等于按结果调数据。**裁，不补。**

# 判据

    单位 = (split, task_format)          例：(train, description)
    目标 = 两臂在该单位上的最小值
    多的一臂随机去尾（seed 47，与 arm_filter 同一个），移入 trimmed_<臂>/，**不删**

裁完两臂在每个单位上精确相等 ⇒ `render_verify` 的题面配比闸门自然过。

# 用法

    python -m tools.stage_a.balance_arms --selftest
    python -m tools.stage_a.balance_arms plan  --paper <paper/rounds/rN>
    python -m tools.stage_a.balance_arms apply --paper <paper/rounds/rN> [--out balance.json]

`plan` **只看不动**（第 1 轮踩过 plan 偷偷 mkdir 的坑，这里一个字节都不写）。
退出码 0 = 已平衡 / 裁齐成功 ｜ 3 = 有单位裁完为 0 ｜ 1 = 输入有问题
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil

SCHEMA = "navforge.balance_arms.v1"
TRIM_SEED = 47          # 与 arm_filter §2.4 同一个 seed
ARMS = ("D", "R")


def scan(paper):
    """→ [{arm, split, task_format, house, seed, seed_dir}]，按路径排序（确定性）。"""
    rows = []
    for arm in ARMS:
        for split in ("train", "val"):
            root = os.path.join(paper, "CG-DATA-HD-%s-%s" % (arm, split))
            if not os.path.isdir(root):
                continue
            for eps in sorted(os.listdir(root)):
                if not eps.startswith("eps_"):
                    continue
                edir = os.path.join(root, eps)
                if not os.path.isdir(edir):
                    continue
                for sd in sorted(os.listdir(edir)):
                    if not sd.startswith("seed_"):
                        continue
                    sdir = os.path.join(edir, sd)
                    jf = os.path.join(sdir, sd + ".json")
                    if not os.path.isfile(jf):
                        continue
                    try:
                        d = json.load(open(jf, encoding="utf-8"))
                    except Exception:
                        continue
                    rows.append({
                        "arm": arm, "split": split,
                        "task_format": d.get("task_format", "?"),
                        "house": d.get("house_id", eps),
                        "seed": sd, "seed_dir": sdir,
                        "goal_name": d.get("goal_name") or d.get("objectgoal") or "?",
                    })
    return rows


def plan(rows, seed=TRIM_SEED):
    """算出每个 (split, task_format) 要从哪一臂裁掉哪些 —— **不碰盘**。"""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r["split"], r["task_format"])][r["arm"]].append(r)

    units, drops = {}, []
    for unit in sorted(by):
        cnt = {a: len(by[unit].get(a, [])) for a in ARMS}
        target = min(cnt.values()) if len(cnt) == len(ARMS) else 0
        units["%s/%s" % unit] = {"before": cnt, "target": target,
                                 "trim": {a: cnt[a] - target for a in ARMS}}
        for a in ARMS:
            lst = sorted(by[unit].get(a, []), key=lambda r: r["seed_dir"])
            if len(lst) <= target:
                continue
            rng = random.Random("%s|%s|%s|%d" % (unit[0], unit[1], a, seed))
            rng.shuffle(lst)
            drops += lst[target:]
    drops.sort(key=lambda r: r["seed_dir"])

    after = collections.Counter()
    dropped = {r["seed_dir"] for r in drops}
    for r in rows:
        if r["seed_dir"] not in dropped:
            after[(r["arm"], r["split"], r["task_format"])] += 1

    rep = {"schema": SCHEMA, "seed": seed, "units": units,
           "n_before": len(rows), "n_drop": len(drops),
           "n_after": len(rows) - len(drops),
           "drops": [r["seed_dir"] for r in drops],
           "after": {"%s/%s/%s" % k: v for k, v in sorted(after.items())}}

    # 闸门
    g = []
    empties = [u for u, v in units.items() if v["target"] == 0]
    g.append({"name": "没有单位被裁空", "value": empties, "ok": not empties,
              "why": "某个 (split, 题面) 在某一臂一条都不剩 ⇒ 该类无法对照"})
    per_arm = collections.Counter()
    for (a, s, t), n in after.items():
        per_arm[(s, t)] += 0
    bal = all(after[("D", s, t)] == after[("R", s, t)]
              for (s, t) in {(s, t) for (_a, s, t) in after})
    g.append({"name": "两臂逐单位精确相等", "value": bal, "ok": bal,
              "why": "不等就没裁干净"})
    rep["gates"] = g
    return rep


def apply(paper, rep):
    """把 plan 里列的目录移进 trimmed_<臂>/。**移动不删除。**"""
    moved = []
    for src in rep["drops"]:
        rel = os.path.relpath(src, paper)
        arm = rel.split(os.sep)[0].split("-")[3]      # CG-DATA-HD-D-train → D
        dst = os.path.join(paper, "trimmed_%s" % arm, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.move(src, dst)
        moved.append({"from": src, "to": dst})
        # 空掉的 eps_ 目录顺手收走，免得 NavDataset 扫到空壳
        parent = os.path.dirname(src)
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
    return moved


def _print(rep):
    print("\033[1m== 两臂逐题面裁齐\033[0m（seed %d）" % rep["seed"])
    for u, v in sorted(rep["units"].items()):
        print("  %-22s D %3d → %3d ｜ R %3d → %3d   （裁 D %d / R %d）"
              % (u, v["before"].get("D", 0), v["target"],
                 v["before"].get("R", 0), v["target"],
                 v["trim"].get("D", 0), v["trim"].get("R", 0)))
    print("  合计 %d → %d（裁掉 %d）" % (rep["n_before"], rep["n_after"], rep["n_drop"]))
    for g in rep["gates"]:
        print("  [%s] %-24s %s%s" % ("OK  " if g["ok"] else "FAIL", g["name"],
                                     g["value"], "" if g["ok"] else "  ← " + g["why"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for n in ("plan", "apply"):
        sp = sub.add_parser(n)
        sp.add_argument("--paper", required=True)
        sp.add_argument("--seed", type=int, default=TRIM_SEED)
        sp.add_argument("--out")
    a = ap.parse_args()

    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    rows = scan(a.paper)
    if not rows:
        print("  %s 下没扫到 episode" % a.paper)
        return 1
    rep = plan(rows, a.seed)
    _print(rep)

    if a.cmd == "apply":
        rep["moved"] = apply(a.paper, rep)
        print("  已移动 %d 个 seed 目录到 trimmed_<臂>/（未删除）" % len(rep["moved"]))
    else:
        print("  （plan 只看不动）")

    out = a.out or os.path.join(a.paper, "balance.json")
    if a.cmd == "apply":
        json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("  记账 → %s" % out)
    return 0 if all(g["ok"] for g in rep["gates"]) else 3


def _selftest():
    import tempfile
    ok = fail = 0

    def check(name, cond, got=""):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s  got=%r" % (name, got))

    def mkpaper(w, spec):
        """spec: {(arm, split, fmt): n}"""
        for (arm, split, fmt), n in spec.items():
            for i in range(n):
                sd = "seed_0" if fmt == "description" else "seed_1"
                d = os.path.join(w, "CG-DATA-HD-%s-%s" % (arm, split),
                                 "eps_%s_h%s%02d" % (arm, fmt[:3], i), sd)
                os.makedirs(d)
                json.dump({"task_format": fmt, "house_id": "h%s%02d" % (fmt[:3], i),
                           "goal_name": "obj%d" % i},
                          open(os.path.join(d, sd + ".json"), "w"))
                open(os.path.join(d, "point_0.png"), "w").write("x")
        return w

    with tempfile.TemporaryDirectory() as w:
        mkpaper(w, {("D", "train", "description"): 10, ("R", "train", "description"): 8,
                    ("D", "train", "imagegoal"): 6, ("R", "train", "imagegoal"): 9,
                    ("D", "val", "description"): 3, ("R", "val", "description"): 3})
        rows = scan(w)
        check("扫到全部 episode", len(rows) == 39, len(rows))
        check("读出 task_format",
              {r["task_format"] for r in rows} == {"description", "imagegoal"})
        rep = plan(rows)
        check("★ description/train 取小 8",
              rep["units"]["train/description"]["target"] == 8)
        check("★ imagegoal/train 取小 6",
              rep["units"]["train/imagegoal"]["target"] == 6)
        check("val 已平衡不动", rep["units"]["val/description"]["target"] == 3
              and rep["units"]["val/description"]["trim"] == {"D": 0, "R": 0})
        check("裁掉 2+3=5", rep["n_drop"] == 5, rep["n_drop"])
        check("闸门全过", all(g["ok"] for g in rep["gates"]), rep["gates"])
        # D 的 description 多（10 vs 8）⇒ 裁 D；R 的 imagegoal 多（9 vs 6）⇒ 裁 R
        check("★ 裁的是多的那一臂",
              all(("/CG-DATA-HD-D-" in p) == ("hdes" in p) for p in rep["drops"]),
              rep["drops"])
        check("可复现", plan(scan(w))["drops"] == rep["drops"])
        check("★ plan 不碰盘（episode 数没变）", len(scan(w)) == 39)
        check("trimmed_ 目录还没出现", not os.path.exists(os.path.join(w, "trimmed_D")))

        apply(w, rep)
        rows2 = scan(w)
        check("★ apply 之后剩 34", len(rows2) == 34, len(rows2))
        c = collections.Counter((r["arm"], r["split"], r["task_format"]) for r in rows2)
        check("★ 两臂逐单位精确相等",
              c[("D", "train", "description")] == c[("R", "train", "description")] == 8
              and c[("D", "train", "imagegoal")] == c[("R", "train", "imagegoal")] == 6,
              dict(c))
        check("★ 裁掉的没删，在 trimmed_ 里",
              len(glob_seeds(os.path.join(w, "trimmed_D"))
                  + glob_seeds(os.path.join(w, "trimmed_R"))) == 5)
        check("空 eps_ 目录被收走",
              all(os.listdir(os.path.join(r, e))
                  for r in [os.path.join(w, "CG-DATA-HD-D-train")]
                  for e in os.listdir(r)))
        check("apply 幂等（再 plan 无可裁）", plan(scan(w))["n_drop"] == 0)

    # 一臂缺失整个单位 ⇒ 闸门 FAIL
    with tempfile.TemporaryDirectory() as w:
        mkpaper(w, {("D", "train", "description"): 5, ("R", "train", "description"): 5,
                    ("D", "train", "imagegoal"): 4})
        rep = plan(scan(w))
        check("★ R 臂没有 imagegoal ⇒ 目标 0 且闸门 FAIL",
              rep["units"]["train/imagegoal"]["target"] == 0
              and not rep["gates"][0]["ok"], rep["units"])

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


def glob_seeds(root):
    out = []
    for dp, dn, fn in os.walk(root or ""):
        if os.path.basename(dp).startswith("seed_"):
            out.append(dp)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
