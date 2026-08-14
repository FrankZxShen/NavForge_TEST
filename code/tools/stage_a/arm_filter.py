#!/usr/bin/env python3
"""双臂场景的健康筛 + 精确裁齐。**顺序是死的：先筛健康，再裁齐。**

# 为什么要这一步

Holodeck 偶尔产出**退化场景** —— 房子看着正常、JSON 合法、`scene_pack check` 也过，
但 `GetReachablePositions` 只有个位数可达点。卡 48 第 1 轮实测：

    D 臂  45 栋里 3 栋退化（可达点 3 / 52 / 44）
    R 臂  49 栋里 5 栋退化（可达点 1 / 26 / 3 / 1 / 1）

这种房子渲不出有意义的轨迹，**却会占掉 matched budget 的名额**。

# ★ 顺序错了会怎样（我们真犯过）

第 1 轮先按"两臂栋数对齐"随机裁掉 4 栋 R，事后才发现：
**那 4 栋全是健康的，而 5 栋退化的原封不动留在包里。**
⇒ 名义 45 vs 45，实际有效 45 vs 40。

**先筛健康，再裁齐。** 本模块把这个顺序固化下来，不再靠人记。

# 为什么裁到"精确相等"而不是闸门的 ≤20%

论文要能直说 *exactly matched scene budget*。8% 的差三轮累积会被审稿人追问
「你们是不是给诊断臂多喂了数据」—— 那正是 R 臂要排除的解释。

# 用法

    python -m tools.stage_a.arm_filter --selftest
    python -m tools.stage_a.arm_filter --work $WORK/round1 \\
        --commit-id 8524eadd... --asset-root <objathor assets>

退化的移入 `degenerate_<臂>/`，裁齐移出的移入 `trimmed_<臂>/`，**都不删**。
产出 `arm_filter.json` 记录全过程，供论文溯源。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys

SCHEMA = "navforge.arm_filter.v1"
MIN_REACHABLE = 60          # 与 thor_render_poses 的 --min-reachable 默认一致


class ProbeUnavailable(RuntimeError):
    """探测本身跑不起来（环境不对），**不是**场景退化。

    ★ 这两件事必须分开。第一版把它们混为一谈，结果在没激活
      holodeck-mac 的 shell 里跑了一次，ai2thor import 不到 → 探测全崩 →
      **84 栋健康房子被全部判成退化并移走**。
      判据必须只在"探测确实成功、且可达点不足"时才判退化。
    """


def probe_health(house, commit_id, asset_root, code_dir="."):
    """调 thor_render_poses --health-only。返回 (ok, n_reachable)。

    起一个子进程而不是内联，是因为 THOR 的 Controller 有已知内存泄漏
    （卡 36/37 实测每 1–2 栋就挂），一栋一进程最稳。

    探测跑不起来时抛 `ProbeUnavailable` —— **绝不静默返回 False**。
    """
    cmd = [sys.executable, "-m", "tools.stage_a.thor_render_poses",
           "--health-only", "--house", house]
    if commit_id:
        cmd += ["--commit-id", commit_id]
    if asset_root:
        cmd += ["--objaverse-dir", asset_root]
    try:
        r = subprocess.run(cmd, cwd=code_dir, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise ProbeUnavailable("探测超时（600 s）：%s" % os.path.basename(house))
    except OSError as exc:
        raise ProbeUnavailable("探测无法启动：%s" % exc)
    for ln in (r.stdout or "").splitlines():
        if "健康闸门" in ln:
            m = re.search(r"可达点\s+(\d+)", ln)
            return ("PASS" in ln), (int(m.group(1)) if m else 0)
    # 没有"健康闸门"这一行 = 探测没跑到判定那步（多半是环境不对）
    tail = ((r.stderr or "") + (r.stdout or ""))[-300:]
    raise ProbeUnavailable(
        "探测未产出健康闸门行（退出码 %s）。多半是没在 holodeck-mac 环境里跑，"
        "或缺 ai2thor / 资产路径不对。\n    尾部输出：%s" % (r.returncode, tail))


def filter_and_match(work, seed=47, commit_id="", asset_root="", code_dir=".",
                     arms=("D", "R"), health=None):
    """健康筛 → 精确裁齐。`health` 传入 {(arm,name):(ok,n)} 可跳过实际探测（自测用）。"""
    report = {"schema": SCHEMA, "derived": True, "seed": seed,
              "order": "先健康筛（GetReachablePositions ≥ %d），再随机裁齐" % MIN_REACHABLE,
              "min_reachable": MIN_REACHABLE, "generated": {}, "degenerate": {},
              "reachable": {}, "trimmed_to_match": {}, "final": {}}

    # ★ 先拿一栋当哨兵探一次：环境不对就立刻停，**一个文件都不许动**
    if health is None:
        sentinel = None
        for arm in arms:
            fs = sorted(glob.glob(os.path.join(work, "scenes_%s" % arm, "*.json")))
            if fs:
                sentinel = fs[0]
                break
        if sentinel is None:
            raise ProbeUnavailable("scenes_* 里一个场景都没有")
        probe_health(sentinel, commit_id, asset_root, code_dir)   # 抛异常就停在这

    kept = {}
    for arm in arms:
        sdir = os.path.join(work, "scenes_%s" % arm)
        files = sorted(glob.glob(os.path.join(sdir, "*.json")))
        report["generated"][arm] = len(files)
        deg_dir = os.path.join(work, "degenerate_%s" % arm)
        good, deg, reach = [], [], {}
        for f in files:
            name = os.path.basename(f)[:-5]
            if health is not None:
                ok, n = health.get((arm, name), (False, 0))
            else:
                ok, n = probe_health(f, commit_id, asset_root, code_dir)  # 失败会抛，不吞
            reach[name] = n
            if ok:
                good.append(f)
            else:
                os.makedirs(deg_dir, exist_ok=True)
                shutil.move(f, os.path.join(deg_dir, os.path.basename(f)))
                deg.append(name)
        kept[arm] = good
        report["degenerate"][arm] = deg
        report["reachable"][arm] = reach
        print("  %s: 健康 %d ｜ ★ 退化剔除 %d %s"
              % (arm, len(good), len(deg), (" " + ",".join(deg[:4])) if deg else ""))

    n = min(len(v) for v in kept.values()) if kept else 0
    rng = random.Random(seed)
    for arm in arms:
        extra = len(kept[arm]) - n
        if extra <= 0:
            continue
        drop = sorted(rng.sample(kept[arm], extra))
        tdir = os.path.join(work, "trimmed_%s" % arm)
        os.makedirs(tdir, exist_ok=True)
        for f in drop:
            shutil.move(f, os.path.join(tdir, os.path.basename(f)))
        report["trimmed_to_match"][arm] = [os.path.basename(f)[:-5] for f in drop]
        print("  %s: 裁齐移出 %d 栋" % (arm, extra))

    for arm in arms:
        report["final"][arm] = len(glob.glob(os.path.join(work, "scenes_%s" % arm, "*.json")))
    report["matched"] = len(set(report["final"].values())) == 1
    report["n_matched"] = n
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--work", help="轮次目录，内含 scenes_D / scenes_R")
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--commit-id", default="")
    ap.add_argument("--asset-root", default="")
    ap.add_argument("--code-dir", default=".")
    a = ap.parse_args()

    if a.selftest:
        return _selftest()
    if not a.work:
        ap.print_help()
        return 1

    try:
        rep = filter_and_match(a.work, a.seed, a.commit_id, a.asset_root, a.code_dir)
    except ProbeUnavailable as exc:
        print("\n!! 健康探测跑不起来，**没有移动任何文件**：\n    %s" % exc)
        print("    先确认在 holodeck-mac 环境里：conda activate holodeck-mac")
        return 3
    out = os.path.join(a.work, "arm_filter.json")
    json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("  ★ 最终 %s   %s" % (
        " ｜ ".join("%s %d" % (k, v) for k, v in rep["final"].items()),
        "exactly matched" if rep["matched"] else "★ 未对齐"))
    print("  → %s" % out)
    return 0 if rep["matched"] and rep["n_matched"] > 0 else 2


def _selftest():
    import tempfile

    ok = fail = 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s" % name)

    with tempfile.TemporaryDirectory() as w:
        # D 5 栋（2 退化）｜ R 7 栋（1 退化）⇒ 健康 3 vs 6 ⇒ 裁到 3 vs 3
        health = {}
        for arm, n_all, bad in (("D", 5, {1, 3}), ("R", 7, {4})):
            os.makedirs(os.path.join(w, "scenes_%s" % arm))
            for i in range(n_all):
                name = "%s_%02d" % (arm.lower(), i)
                open(os.path.join(w, "scenes_%s" % arm, name + ".json"), "w").write("{}")
                health[(arm, name)] = (i not in bad, 3 if i in bad else 500)

        rep = filter_and_match(w, seed=1, health=health)
        check("D 剔除 2 栋退化", len(rep["degenerate"]["D"]) == 2)
        check("R 剔除 1 栋退化", len(rep["degenerate"]["R"]) == 1)
        check("裁到相等", rep["final"]["D"] == rep["final"]["R"] == 3)
        check("matched=True", rep["matched"] is True)
        check("★ 退化的没被删，进了 degenerate_",
              len(glob.glob(os.path.join(w, "degenerate_D", "*.json"))) == 2)
        check("★ 裁齐的没被删，进了 trimmed_",
              len(glob.glob(os.path.join(w, "trimmed_R", "*.json"))) == 3)
        check("退化 + 裁齐 + 保留 = 原总数",
              5 + 7 == sum(len(glob.glob(os.path.join(w, d, "*.json")))
                           for d in ("scenes_D", "scenes_R", "degenerate_D",
                                     "degenerate_R", "trimmed_R")))
        check("记录了每栋可达点", rep["reachable"]["D"]["d_00"] == 500)

        # ★ 顺序验证：先裁后筛会留下退化的 —— 本模块必须不出现这种结果
        left = {os.path.basename(f)[:-5]
                for f in glob.glob(os.path.join(w, "scenes_D", "*.json"))}
        check("★ 保留集里没有任何退化场景",
              not (left & set(rep["degenerate"]["D"])))

    with tempfile.TemporaryDirectory() as w:
        # 全退化：不许假装成功
        os.makedirs(os.path.join(w, "scenes_D")); os.makedirs(os.path.join(w, "scenes_R"))
        for arm in ("D", "R"):
            open(os.path.join(w, "scenes_%s" % arm, "x.json"), "w").write("{}")
        rep = filter_and_match(w, health={("D", "x"): (False, 1), ("R", "x"): (False, 1)})
        check("全退化时 n_matched=0", rep["n_matched"] == 0)

    # ★★ 探测跑不起来 ≠ 场景退化：必须抛异常、且一个文件都不许动
    with tempfile.TemporaryDirectory() as w:
        for arm in ("D", "R"):
            os.makedirs(os.path.join(w, "scenes_%s" % arm))
            for i in range(3):
                open(os.path.join(w, "scenes_%s" % arm, "h%d.json" % i), "w").write("{}")
        before = {a: len(glob.glob(os.path.join(w, "scenes_%s" % a, "*.json")))
                  for a in ("D", "R")}
        raised = False
        try:
            # code_dir 指向空目录 ⇒ import 不到 tools.stage_a ⇒ 探测必然跑不起来
            filter_and_match(w, commit_id="x", asset_root="/nonexistent",
                             code_dir=os.path.join(w, "nope"))
        except ProbeUnavailable:
            raised = True
        after = {a: len(glob.glob(os.path.join(w, "scenes_%s" % a, "*.json")))
                 for a in ("D", "R")}
        check("★ 探测不可用时抛 ProbeUnavailable", raised)
        check("★ 探测不可用时一个文件都没动", before == after)
        check("★ 没有误建 degenerate_ 目录",
              not glob.glob(os.path.join(w, "degenerate_*")))

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
