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
import collections
import glob
import json
import os
import random
import re
import shutil
import subprocess
import time
import sys

SCHEMA = "navforge.arm_filter.v2"
MIN_REACHABLE = 60          # 与 thor_render_poses 的 --min-reachable 默认一致

# ★ W26-005d：navmesh 建在家具台面而非主地板上。
#   THOR 里智能体原点恒在所站表面上方 0.901 m，所以正常房子的可达点 y ≈ 0.901
#   （Holodeck 的 floorPolygon 一律在 y=0）。实测有房子整片 739 个可达点都在
#   y=1.532 —— 即可行走面在地板上方 0.631 m，正是 armchair(0.527)/bed(0.535)/
#   refrigerator(0.503)/floor_lamp(0.687) 那个高度带。
#   **这种场景什么都不报错、图也渲得出来，只是机器人在床和冰箱上走路。**
#   `--health-only` 只看可达点数与连通块，完全挡不住（那栋 739 点、main_frac 1.0）。
AGENT_ORIGIN_ABOVE_SURFACE = 0.901
MAX_FLOOR_OFFSET = 0.05     # 可行走面允许偏离主地板多少米
# 单栋探测崩溃算退化；但崩溃比例超过这个数 ⇒ 判定环境半路死了，抛异常停住。
# 0.30 的依据：第 1 轮实测退化率 D 3/45、R 5/49（约 8–11%），
# 30% 留出三倍余量，又远低于"环境挂了"时会出现的接近 100%。
MAX_CRASH_FRAC = 0.30


class ProbeUnavailable(RuntimeError):
    """探测本身跑不起来（环境不对），**不是**场景退化。

    ★ 这两件事必须分开。第一版把它们混为一谈，结果在没激活
      holodeck-mac 的 shell 里跑了一次，ai2thor import 不到 → 探测全崩 →
      **84 栋健康房子被全部判成退化并移走**。
      判据必须只在"探测确实成功、且可达点不足"时才判退化。
    """


def floor_offset(house_path, reachable_y):
    """可行走面相对房子主地板的高度差（米）。正值 = navmesh 在家具上。"""
    try:
        h = json.load(open(house_path, encoding="utf-8"))
        ys = [v.get("y", 0.0) for r in (h.get("rooms") or [])
              for v in (r.get("floorPolygon") or [])]
        floor = min(ys) if ys else 0.0
        return (reachable_y - AGENT_ORIGIN_ABOVE_SURFACE) - floor
    except Exception:
        return 0.0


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
    # ★ 2026-08-23：THOR 的 Controller 启动是**已知不稳**的（同一栋房子、同一条
    #   命令，实测有时退出码 0 有时 2）。本函数注释开头那句「每 1–2 栋就挂」
    #   说的就是它。所以失败重试一次；两次都失败才判环境不可用。
    #   ⚠ 重试只针对「起不来」，不针对「探测结果不健康」—— 后者是有效判定，照收。
    last = None
    for attempt in (1, 2):
        try:
            r = subprocess.run(cmd, cwd=code_dir, capture_output=True,
                               text=True, timeout=600)
        except subprocess.TimeoutExpired:
            last = "探测超时（600 s）"
            continue
        except OSError as exc:
            raise ProbeUnavailable("探测无法启动：%s（%s）"
                                   % (exc, os.path.basename(house)))
        for ln in (r.stdout or "").splitlines():
            if "健康闸门" in ln:
                m = re.search(r"可达点\s+(\d+)", ln)
                my = re.search(r"可行走面 y=([-0-9.]+)", ln)
                return ("PASS" in ln), (int(m.group(1)) if m else 0), \
                       (float(my.group(1)) if my else None)
        last = "退出码 %s" % r.returncode
        if attempt == 1:
            sys.stderr.write("    ⟳ %s 探测失败（%s），重试一次\n"
                             % (os.path.basename(house), last))
            time.sleep(20)          # 给 Unity 释放资源的时间

    # 两次都没产出「健康闸门」这一行 ⇒ 才算环境不可用
    tail = ((r.stderr or "") + (r.stdout or ""))[-300:]
    raise ProbeUnavailable(
        "★ 房子 %s 连试两次都没产出健康闸门行（%s）。\n"
        "    多半是没在 holodeck-mac 环境里跑，或缺 ai2thor / 资产路径不对。\n"
        "    尾部输出：%s" % (os.path.basename(house), last, tail))


def filter_and_match(work, seed=47, commit_id="", asset_root="", code_dir=".",
                     arms=("D", "R"), health=None, match_rooms=False):
    """健康筛 → 精确裁齐。`health` 传入 {(arm,name):(ok,n)} 可跳过实际探测（自测用）。"""
    report = {"schema": SCHEMA, "derived": True, "seed": seed,
              "order": "先健康筛（GetReachablePositions ≥ %d），再随机裁齐" % MIN_REACHABLE,
              "min_reachable": MIN_REACHABLE,
              "max_floor_offset": MAX_FLOOR_OFFSET,
              "generated": {}, "degenerate": {}, "probe_crashed": {}, "reachable": {},
              "floor_offset": {}, "trimmed_to_match": {}, "final": {}}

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
        # ★ 2026-08-23：`generated` 必须是**本轮总共生成了多少栋**，
        #   不能只数 scenes_ 里还剩的。上一次跑到一半崩掉时已经移走了 4 栋，
        #   续跑就只看见 39 栋，账本把 D 的生成数少报了 4 —— 而这个数要进论文溯源。
        #   改成把三个目录一起数：还在的 + 已判退化的 + 已裁齐移出的。
        report["generated"][arm] = len(files) + sum(
            len(glob.glob(os.path.join(work, "%s_%s" % (d, arm), "*.json")))
            for d in ("degenerate", "trimmed"))
        deg_dir = os.path.join(work, "degenerate_%s" % arm)
        good, deg, reach, offsets, crashed = [], [], {}, {}, []
        for f in files:
            name = os.path.basename(f)[:-5]
            if health is not None:
                rec = health.get((arm, name), (False, 0))
                ok, n = rec[0], rec[1]
                wy = rec[2] if len(rec) > 2 else None
            else:
                # ★ 2026-08-23：哨兵已经证明环境可用（见上面那次 probe_health）。
                #   在那之后，单栋探测失败是**这栋房子的性质**，不是环境的性质。
                #   实测 farm_28f9f9f2_05：`GetReachablePositions 返回空` +
                #   `CreateHouse 失败`，资产一个不缺 —— THOR 根本实例化不了它。
                #   而「可达点为空」正是 MIN_REACHABLE 要判的退化条件本身，
                #   所以把它算作退化、剔掉，语义上完全正确，不是绕过闸门。
                #   ⚠ 但仍要防「环境跑到一半死了」：崩溃率超过 MAX_CRASH_FRAC 就抛，
                #   免得静默把两臂全判退化、清空场景包。
                try:
                    ok, n, wy = probe_health(f, commit_id, asset_root, code_dir)
                except ProbeUnavailable as exc:
                    crashed.append(name)
                    sys.stderr.write("    ✗ %s 探测崩溃 ⇒ 判为退化（%s）\n"
                                     % (name, str(exc).splitlines()[0][:70]))
                    ok, n, wy = False, 0, None
            # ★ W26-005d：可行走面离主地板太远 ⇒ navmesh 在家具上，判退化
            off = None
            if wy is not None:
                off = floor_offset(f, wy)
                if abs(off) > MAX_FLOOR_OFFSET:
                    ok = False
            reach[name] = n
            offsets[name] = None if off is None else round(off, 3)
            if ok:
                good.append(f)
            else:
                os.makedirs(deg_dir, exist_ok=True)
                shutil.move(f, os.path.join(deg_dir, os.path.basename(f)))
                deg.append(name)
        # ★ 崩溃率闸门：单栋崩溃算退化是可以的，但**整片崩溃**说明环境在半路死了。
        #   那种情况下继续走会把两臂全判退化、清空场景包 —— 必须抛出来停住。
        if files and len(crashed) > MAX_CRASH_FRAC * len(files):
            raise ProbeUnavailable(
                "%s 臂 %d/%d 栋探测崩溃（超过 %.0f%%）—— 这不像单栋房子的问题，"
                "像是环境在半路死了。**没有继续裁齐。**\n    崩溃的：%s"
                % (arm, len(crashed), len(files), MAX_CRASH_FRAC * 100,
                   ", ".join(crashed[:5])))
        kept[arm] = good
        report["degenerate"][arm] = deg
        report["probe_crashed"][arm] = crashed
        report["reachable"][arm] = reach
        report["floor_offset"][arm] = offsets
        print("  %s: 健康 %d ｜ ★ 退化剔除 %d%s%s"
              % (arm, len(good), len(deg),
                 ("（其中探测崩溃 %d）" % len(crashed)) if crashed else "",
                 (" " + ",".join(deg[:4])) if deg else ""))

    rng = random.Random(seed)

    # ★ 2026-08-23：按房间数**配对**裁齐（--match-rooms）。
    #   起因：D 只造 4–5 房、R 只造 3–4 房，n_rooms 的 Cohen d=1.78，
    #   尺度闸门 FAIL。两条修法各有代价：
    #     · 给 R 规定房型种数 ⇒ 把 D 的信息注进对照臂，R 就不再是「没看失败时
    #       自然产出什么」——PI 明确否掉了这条。
    #     · R 臂加倍生成再配对 ⇒ 保持随机，但再花 5–6 小时。
    #   本模式是第三条：**生成端一个字不改、保持随机**，只在抽样端按房间数配对
    #   （每个房间数桶取两臂的较小值）。配对之后两臂的房间数分布**逐桶相同**，
    #   Cohen d 恒等于 0 —— 尺度闸门是被**满足**的，不是被放宽的。
    #   ⚠ 代价是样本量：本轮 D 31 / R 29 的健康集，配对后只剩每臂 14 栋。
    #     MIN_HOUSES 因此要从 20 降到 14，那是**在看到数据之后改判据**，
    #     必须按 EXCLUSION_RULES 显式记录（见 run_round.sh 配置区）。
    if match_rooms:
        def _nrooms(f):
            try:
                return len(json.load(open(f, encoding="utf-8")).get("rooms", []))
            except Exception:
                return -1
        buckets = {arm: collections.defaultdict(list) for arm in arms}
        for arm in arms:
            for f in kept[arm]:
                buckets[arm][_nrooms(f)].append(f)
        keys = set()
        for arm in arms:
            keys |= set(buckets[arm])
        matched = {arm: [] for arm in arms}
        detail = {}
        for k in sorted(keys):
            m = min(len(buckets[arm].get(k, [])) for arm in arms)
            detail[k] = m
            for arm in arms:
                pool = sorted(buckets[arm].get(k, []))
                matched[arm] += sorted(rng.sample(pool, m)) if m else []
        report["room_matched"] = {"per_bucket": detail,
                                  "n_per_arm": len(matched[arms[0]])}
        print("  ★ 按房间数配对: " + " ｜ ".join("%d房×%d" % (k, v)
              for k, v in sorted(detail.items()) if v) +
              "  ⇒ 每臂 %d 栋（配对后 n_rooms 的 Cohen d 恒为 0）"
              % len(matched[arms[0]]))
        for arm in arms:
            drop = sorted(set(kept[arm]) - set(matched[arm]))
            if drop:
                tdir = os.path.join(work, "trimmed_%s" % arm)
                os.makedirs(tdir, exist_ok=True)
                for f in drop:
                    shutil.move(f, os.path.join(tdir, os.path.basename(f)))
                report["trimmed_to_match"][arm] = [os.path.basename(f)[:-5] for f in drop]
                print("  %s: 配对移出 %d 栋" % (arm, len(drop)))
            kept[arm] = matched[arm]

    n = min(len(v) for v in kept.values()) if kept else 0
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
    ap.add_argument("--match-rooms", action="store_true",

                   help="★ 按房间数配对裁齐：每个房间数桶取两臂较小值。"

                        "配对后两臂房间数分布逐桶相同，n_rooms 的 Cohen d 恒为 0。")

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
        rep = filter_and_match(a.work, a.seed, a.commit_id, a.asset_root, a.code_dir,
                               match_rooms=a.match_rooms)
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
                health[(arm, name)] = (i not in bad, 3 if i in bad else 500, None)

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
        rep = filter_and_match(w, health={("D","x"): (False,1,None), ("R","x"): (False,1,None)})
        check("全退化时 n_matched=0", rep["n_matched"] == 0)

    # ★★ W26-005d：可达点数正常、连通块正常，但 navmesh 在家具台面上
    with tempfile.TemporaryDirectory() as w:
        house = {"rooms": [{"roomType": "living room",
                            "floorPolygon": [{"x": 0, "y": 0, "z": 0}]}]}
        health = {}
        for arm in ("D", "R"):
            os.makedirs(os.path.join(w, "scenes_%s" % arm))
            for i, wy in enumerate((0.901, 1.532, 0.901)):     # 中间那栋在家具上
                name = "%s_%02d" % (arm.lower(), i)
                json.dump(house, open(os.path.join(w, "scenes_%s" % arm,
                                                   name + ".json"), "w"))
                health[(arm, name)] = (True, 739, wy)          # ★ 三项都"健康"
        rep = filter_and_match(w, seed=1, health=health)
        check("★ navmesh 在家具上的被判退化（尽管可达点 739、PASS）",
              rep["degenerate"]["D"] == ["d_01"] and rep["degenerate"]["R"] == ["r_01"])
        check("★ 记录了 floor_offset", abs(rep["floor_offset"]["D"]["d_01"] - 0.631) < 0.01)
        check("正常地面的没被误伤", rep["final"]["D"] == 2 and rep["final"]["R"] == 2)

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
