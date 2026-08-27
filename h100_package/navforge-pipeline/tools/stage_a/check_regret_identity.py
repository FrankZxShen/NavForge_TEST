#!/usr/bin/env python3
"""量化 `decision_regrets` 两处提速的**加速比**与**数值扰动**，给出可/不可采纳的判据。

背景（卡 14B PART 0 的性能剖析）：

  `decision_regrets` 对**每一个候选 frontier** 都算两次测地：

      d1 = geodesic(agent, f)      源 = agent  ⇒ 一个决策点内 n 个候选共享缓存 ✅
      d2 = geodesic(f,  goal)      源 = f      ⇒ **每个候选一次全图 Dijkstra** ❌

  `GridPathfinder._dij_cache` 是**按源缓存**的（`pathfinder_api.py:168`），
  而 d2 每次换源 ⇒ 全部 miss，256 条的缓存上限还被反复冲垮。
  实测一条 episode 有 84 个 frontier 决策、平均 8.8 个候选 ⇒ 736 次冷 Dijkstra。

两处改法，**风险等级不同，必须分开判**：

  **② 免折线（安全）**  `decision_regrets` 把折线丢掉（`d1, _ = ...`），
     但 `geodesic` 每次都用纯 Python `while` 回溯前驱、逐点建 world 坐标
     （实测 `_world` 被调 169,576 次/episode）。跳过它**不改变任何数值**。

  **① 换参数顺序（有 1e-13 量级扰动）** `geodesic(f, goal)` → `geodesic(goal, f)`。
     栅格图是无向的（`_build_csr` 显式对称化，`pathfinder_api.py:241`），
     所以 d(a,b) 与 d(b,a) **数学上相等**；但 Dijkstra 的浮点累加顺序随源不同，
     **末位会差 ~1e-14 m**。这不是 bug，是浮点不可结合性。
     ⇒ 判据不能写"逐位相同"，只能写"离散字段全等 + 连续字段 |Δ| ≤ 1e-9 m"。

**本脚本不修改任何文件**，只把源码读进来做字符串替换后 exec，
在**你们自己的房子**上逐项对比。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.check_regret_identity \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 3 --n-per-house 3 --min-area-m2 100

退出码 0 = 两个变体都过判据；2 = 有变体不过（**该变体不许采纳，停下报告**）。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from . import reference_body as RB
from .holodeck_export import export_house, is_fully_connected, to_pathfinder
from .holodeck_rollout import build_episodes
from .pathfinder_api import GridPathfinder
from .semantic_task import make_detector

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_body.py")
OLD_CALL = "d2, _ = pf.geodesic(p3, goal)"
NEW_CALL = "d2, _ = pf.geodesic(goal, p3)"

TOL_M = 1e-9                 # 连续量容差（米）。实测扰动约 7e-14，留 5 个数量级余量。
DISCRETE = ("chosen_index", "was_optimal", "n_candidates", "n_candidates_recorded")


def load_patched():
    """把 reference_body.py 读进来、只替换那一行、exec 成一个独立命名空间。"""
    with open(SRC, "r", encoding="utf-8") as fh:
        src = fh.read()
    if OLD_CALL not in src:
        if NEW_CALL in src:
            raise SystemExit("[SKIP] reference_body.py 已经是换过顺序的版本，无需再验")
        raise SystemExit("[FAIL] 在 reference_body.py 里找不到 %r —— 源码已变，先人工核对"
                         % OLD_CALL)
    ns = {}
    exec(compile(src.replace(OLD_CALL, NEW_CALL), "reference_body(patched)", "exec"), ns)
    return ns["decision_regrets"]


def dist_only(self, a, b):
    """等价于 GridPathfinder.geodesic，但不回溯折线（改法 ② 的行为）。"""
    sa, sb = self._cell(self.snap_point(a)), self._cell(self.snap_point(b))
    if not (self._ok(*sa) and self._ok(*sb)):
        return float("inf"), []
    if sa == sb:
        return 0.0, []
    dist, _pred = self._dijkstra(sa)
    d = float(dist[int(self._node_id[sb])])
    return (d, []) if np.isfinite(d) else (float("inf"), [])


def flatten(regrets):
    """把所有会进统计的量摊平成 (字段名, 值) 序列。"""
    out = []
    for r in regrets:
        for k in ("chosen_cost_m", "best_cost_m", "regret_m", "regret_ratio",
                  "regret_fraction", "spread_m") + DISCRETE:
            if k in r:
                out.append((k, float(r[k])))
        for c in r.get("candidates", []):
            out.append(("oracle_cost_m", float(c.get("oracle_cost_m", float("nan")))))
    return out


def compare(a, b):
    """返回 (离散字段是否全等, 连续字段 max|Δ|, 不等项数, 首个差异说明)。"""
    if len(a) != len(b):
        return False, float("inf"), -1, "条目数不同 %d vs %d" % (len(a), len(b))
    disc_ok, worst, n_ne, why = True, 0.0, 0, ""
    for i, ((ka, va), (kb, vb)) in enumerate(zip(a, b)):
        if ka != kb:
            return False, float("inf"), -1, "第 %d 项字段错位 %s vs %s" % (i, ka, kb)
        if np.isnan(va) and np.isnan(vb):
            continue
        if va == vb:
            continue
        n_ne += 1
        if ka in DISCRETE:
            disc_ok = False
            if not why:
                why = "离散字段 %s 在第 %d 项不同：%r vs %r" % (ka, i, va, vb)
        else:
            d = abs(va - vb)
            if d > worst:
                worst = d
                if d > TOL_M and not why:
                    why = "%s 第 %d 项 |Δ|=%.3e 超容差 %.0e" % (ka, i, d, TOL_M)
    return disc_ok, worst, n_ne, why


def summary_diff(dr_a, dr_b):
    """比 `summarize_regrets` 的聚合标量 —— 这才是真正进统计的东西。"""
    sa, sb = RB.summarize_regrets(dr_a), RB.summarize_regrets(dr_b)
    worst, key = 0.0, ""
    for k in sorted(set(sa) | set(sb)):
        va, vb = sa.get(k), sb.get(k)
        if not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
            continue
        if np.isnan(float(va)) and np.isnan(float(vb)):
            continue
        d = abs(float(va) - float(vb))
        if d > worst:
            worst, key = d, k
    return worst, key


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=3)
    ap.add_argument("--n-per-house", type=int, default=3)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--house-offset", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-scan", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dr_patched = load_patched()
    files = [f for f in sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
             if os.path.basename(f) != "manifest.json"]
    files = files[a.house_offset:a.house_offset + a.max_scan]

    n_house = n_ep = 0
    t = {"base": 0.0, "2": 0.0, "1": 0.0, "12": 0.0}
    agg = {"2": [True, 0.0, 0, ""], "1": [True, 0.0, 0, ""], "12": [True, 0.0, 0, ""]}
    sum_worst = {"2": 0.0, "1": 0.0, "12": 0.0}
    worst_sym = 0.0

    def timed(fn, patch):
        orig = GridPathfinder.geodesic
        if patch:
            GridPathfinder.geodesic = dist_only
        try:
            pf._dij_cache.clear()
            t0 = time.time()
            r = fn(res, pf, goal)
            return r, time.time() - t0
        finally:
            GridPathfinder.geodesic = orig

    for f in files:
        if n_house >= a.n_houses:
            break
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue
        ex = export_house(house, cell=a.cell, furniture_blocks=True)
        if float(ex["free"].sum()) * a.cell ** 2 < a.min_area_m2:
            continue
        pf = to_pathfinder(ex, seed=a.seed)
        eps = build_episodes(ex, pf, n_per_house=a.n_per_house, seed=a.seed)
        if not eps:
            continue
        n_house += 1
        print("[%d] %-20s free=%d cells  episodes=%d"
              % (n_house, os.path.basename(f), int(ex["free"].sum()), len(eps)))

        for ep in eps:
            start = np.asarray(ep["start"], dtype=np.float32)
            goal = np.asarray(ep["nearest_target"], dtype=np.float32)
            d_ab, _ = pf.geodesic(start, goal)
            d_ba, _ = pf.geodesic(goal, start)
            if np.isfinite(d_ab) and np.isfinite(d_ba):
                worst_sym = max(worst_sym, abs(d_ab - d_ba))

            body = RB.FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
            RB.assert_executor_contract(body)
            det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
            res = body.rollout(start, goal, detector=det)
            n_ep += 1

            r_base, dt = timed(RB.decision_regrets, False); t["base"] += dt
            variants = {}
            variants["2"], dt = timed(RB.decision_regrets, True); t["2"] += dt
            variants["1"], dt = timed(dr_patched, False); t["1"] += dt
            variants["12"], dt = timed(dr_patched, True); t["12"] += dt

            fb = flatten(r_base)
            for k, r in variants.items():
                ok, worst, n_ne, why = compare(fb, flatten(r))
                agg[k][0] &= ok
                agg[k][1] = max(agg[k][1], worst)
                agg[k][2] += max(n_ne, 0)
                if why and not agg[k][3]:
                    agg[k][3] = why
                sum_worst[k] = max(sum_worst[k], summary_diff(r_base, r)[0])

    if n_ep == 0:
        print("[FAIL] 一条 episode 都没跑到 —— 检查 --houses-dir / --min-area-m2")
        return 2

    print("=" * 82)
    print("房子 %d 栋 / episode %d 条 ｜ 每条比对 %d 个量"
          % (n_house, n_ep, len(flatten(r_base))))
    print("geodesic 对称性抽查：max |d(a,b) − d(b,a)| = %.3e m" % worst_sym)
    print("-" * 82)
    print("%-16s %9s %8s %10s %14s %14s"
          % ("变体", "耗时", "加速", "不等项", "max|Δ| 明细", "max|Δ| 聚合"))
    rows = [("原版", "base", None), ("② 免折线", "2", "逐位相同"),
            ("① 换顺序", "1", "容差 %.0e" % TOL_M),
            ("①+② 全上", "12", "容差 %.0e" % TOL_M)]
    verdict = {}
    for lab, k, gate in rows:
        if k == "base":
            print("%-16s %8.2fs %8s %10s %14s %14s" % (lab, t["base"], "1.00x", "-", "-", "-"))
            continue
        disc_ok, worst, n_ne, why = agg[k]
        if gate == "逐位相同":
            ok = disc_ok and worst == 0.0 and n_ne == 0
        else:
            ok = disc_ok and worst <= TOL_M
        verdict[k] = ok
        print("%-16s %8.2fs %7.2fx %10d %14.3e %14.3e  %s"
              % (lab, t[k], t["base"] / max(t[k], 1e-9), n_ne, worst, sum_worst[k],
                 "✅" if ok else "❌ " + why))
    print("=" * 82)

    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"n_houses": n_house, "n_episodes": n_ep, "tol_m": TOL_M,
                       "symmetry_max_abs_diff": worst_sym,
                       "seconds": t, "verdict": verdict,
                       "detail_max_abs_diff": {k: agg[k][1] for k in agg},
                       "summary_max_abs_diff": sum_worst},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)

    if not verdict.get("2"):
        print("[FAIL] 改法 ② 本应逐位相同却不同 —— 这是真 bug，**停下报告**")
        return 2
    if not verdict.get("1"):
        print("[FAIL] 改法 ① 超出容差 —— 只采纳 ②，并把这个结果发回来")
        return 2
    print("[PASS] 两处改法都可采纳。记得在 research log 里记下这是**跑前**打的补丁。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
