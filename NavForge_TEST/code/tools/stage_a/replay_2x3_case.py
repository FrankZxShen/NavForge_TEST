#!/usr/bin/env python3
"""定向重放 2×3 的某一条配对，保留**每个决策点的完整候选记录**（a3'' 的证据来源）。

# 为什么需要它

`exp_knob_policy_2x3` 为了体积只留标量（`KEYS`），决策记录被丢掉。于是
"语义在这条 decoy 上到底把机器人带去了哪个 frontier、当时的乘子是多少"查不到。
而 idea §8.1 已经判定过：**给 Agent 标量特征表是"表示错位"**，诊断必须看到
决策点级的候选、乘子与 oracle 代价。本脚本把这些留下来，**只对指定的几条跑**。

# 怎么保证重放的是"同一条"

`study_house` 里 `rng = RandomState(seed)` 是**每栋一次**、被 `try_placebo` 逐条消费。
所以要复现第 i 条配对，必须**按原顺序把前面每一条的 try_targeted/try_placebo 都走一遍**
（消耗掉同样的随机数），只对目标那一条跑 6 个臂。本脚本就是这么做的。

# 自带的正确性证明（**必用**）

`--verify-against <g3_g4_2x3_merged.json>`：把重放出来的 6 个臂的全部 `KEYS`
与产物里存的值比对 —— **离散量（reached / 各种计数）精确相等，连续量 |Δ| ≤ 1e-9 m**。
不满足就是重放不忠实，退出码 2。没有这一条，重放出来的"证据"不可信。

⚠ 卡 16 T5 的教训：初版用 `!=` 精确比浮点，80 条**全部**被 ~1e-13 的噪声拒掉。
根因有两条，都在本脚本：① `run_arm` 漏了 `**FAST_GEO`，走的代码路径与正式跑不同；
② 判据该按卡 14B T2 的口径写成容差。两条都已修。
**注意那次失败其实证明了重放是对的**：`KEYS` 是顺序比对的，80 条全卡在第 6 个
`total_regret_m` 上 ⇒ 前 5 个（含 `path_len`、`n_frontier_decisions`）全部逐位相等。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.replay_2x3_case \\
      --houses-dir "$PROCTHOR_HOUSES" --house train_04342.json --pair-index 18 \\
      --verify-against "$NAVFORGE_WORK/g3v2_2x3/g3_g4_2x3_merged.json" \\
      --out-dir "$NAVFORGE_WORK/a3_cases"

    # 批量（从 stale_cases.json 读两端的 case）
    ... --cases "$NAVFORGE_WORK/stale_cases.json" --max-cases 80

退出码 0 = 正常且逐位一致；1 = 找不到；2 = **重放不忠实**。
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .exp_knob_policy_2x3 import FAST_GEO, FROZEN, KEYS, load_affinity
from .holodeck_export import export_house, is_fully_connected, to_pathfinder
from .holodeck_rollout import build_episodes, make_generated_world_sensor
from .knob_wall_targeted import try_placebo, try_targeted
from .pathfinder_api import GridPathfinder            # noqa: F401  (与实验同依赖)
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import make_detector

FULL_KEYS = KEYS + ("n_semantic_decisions", "n_semantic_changed_decisions")

# 卡 17 修②：卡 16 T5 用 `!=` 精确比浮点，80 条全被 1e-13 的噪声拒掉。
# 判据改成与卡 14B T2 一致：**离散量精确相等 + 连续量 |Δ| ≤ 1e-9 m**。
TOL = 1e-9
DISCRETE_KEYS = ("reached", "n_decisions", "n_frontier_decisions",
                 "n_stuck_events")


def run_arm(pf, ex, ep, oracle_geo, policy, affinity):
    """与 `exp_knob_policy_2x3.run_policy` 同构，但**保留轨迹与决策记录**。"""
    kw = {"task": "objectnav", "keep_trajectory": True}
    roll = {}
    if policy == "sem":
        from .semantic_policy import SemanticScorerV3
        kw["selection"] = FROZEN["selection"]
        kw["semantic_scorer"] = SemanticScorerV3(
            affinity, ep["category"], alpha=FROZEN["semantic_alpha"],
            aggregation=FROZEN["semantic_aggregation"])
        kw["semantic_gate_m"] = FROZEN["semantic_gate_m"]
        roll["semantic_sensor"] = make_generated_world_sensor(
            pf, ex["objects"], ep["category"])
    else:
        kw["selection"] = "nearest_to_agent"
    body = FrontierBody(pf, **kw)
    assert_executor_contract(body)
    det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal,
                       detector=det, **roll)
    # 卡 17 修①：正式跑用的是 fast_geodesic=True，重放必须走**同一条代码路径**，
    # 否则 Dijkstra 的浮点累加顺序不同，total_regret_m 会差 ~1e-13（卡 16 T5 就栽在这）。
    dr = decision_regrets(res, pf, goal, **FAST_GEO)
    out = score_episode(res, float(oracle_geo))
    out.update(summarize_regrets(dr))
    scalars = {k: out.get(k) for k in FULL_KEYS}
    return scalars, dr, res


def slim_decisions(dr):
    """只留 Agent 诊断真正要看的字段（体积可控、语义完整）。"""
    rows = []
    for d in dr:
        rows.append({
            "step": d.get("step"),
            "agent_xz": d.get("agent_xz"),
            "chosen_index": d.get("chosen_index"),
            "regret_m": d.get("regret_m"),
            "regret_fraction": d.get("regret_fraction"),
            "spread_m": d.get("spread_m"),
            "n_candidates": d.get("n_candidates"),
            "semantic_changed_vs_fbe": d.get("semantic_changed_vs_fbe"),
            "n_seen_semantic_objects": d.get("n_seen_semantic_objects"),
            "candidates": [{
                "xz": c.get("xz"),
                "oracle_cost_m": c.get("oracle_cost_m"),
                "partial_cost_m": c.get("partial_cost_m"),
                "selection_score": c.get("selection_score"),
                "semantic_multiplier": c.get("semantic_multiplier"),
                "semantic_lift": c.get("semantic_lift"),
                "semantic_n_near": c.get("semantic_n_near"),
            } for c in (d.get("candidates") or [])],
        })
    return rows


def replay_one(house_path, pair_index, a, affinity):
    """返回 (record, ok) —— record 含 6 臂标量 + 决策记录；ok=False 表示没找到。"""
    with open(house_path, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    if not is_fully_connected(house):
        return None, False
    ex = export_house(house, cell=a.cell, furniture_blocks=True)
    if float(ex["free"].sum()) * a.cell ** 2 < a.min_area_m2:
        return None, False
    pf0 = to_pathfinder(ex, seed=a.seed)
    rng = np.random.RandomState(a.seed)             # ⚠ 必须与 study_house 同源同序
    eps = build_episodes(ex, pf0, n_per_house=a.n_per_house, seed=a.seed)

    seen = -1
    for ei, ep in enumerate(eps):
        t = try_targeted(ex, pf0, ep, a.gap_m, a.min_ratio,
                         (2.0, 3.0, 4.0, 6.0), (0.5, 0.4, 0.6, 0.3, 0.7))
        if t is None:
            continue
        g_real, seg_real, ratio, nch, pf_real, d0, d1 = t
        pl = try_placebo(ex, pf0, ep, seg_real, nch, rng)   # ← 这一步消耗 rng
        if pl is None:
            continue
        g_pl, _seg, ratio_pl, _n, pf_pl = pl
        seen += 1
        if seen != pair_index:
            continue                                 # 只为对齐 rng，不跑 rollout

        rec = {"house": os.path.basename(house_path), "pair_index": pair_index,
               "episode_index": ei, "category": ep["category"],
               "ratio_real": float(ratio), "ratio_placebo": float(ratio_pl),
               "start_xz": [float(ep["start"][0]), float(ep["start"][2])],
               "target_xz": [float(ep["nearest_target"][0]),
                             float(ep["nearest_target"][2])],
               "wall_segment": [[float(seg_real[0][0]), float(seg_real[0][1])],
                                [float(seg_real[1][0]), float(seg_real[1][1])]],
               "arms": {}}
        for w, pf, oracle, freegrid in (("A", pf0, d0, ex["free"]),
                                        ("C", pf_pl, d0 * ratio_pl, g_pl),
                                        ("B", pf_real, d1, g_real)):
            ex_w = dict(ex, free=freegrid)
            for pol in ("fbe", "sem"):
                sc, dr, _res = run_arm(pf, ex_w, ep, oracle, pol, affinity)
                rec["arms"]["%s_%s" % (w, pol)] = {
                    "scalars": sc, "decisions": slim_decisions(dr)}
        return rec, True
    return None, False


def verify(rec, merged_path):
    """与产物逐位比对。返回 (ok, 说明)。"""
    with open(merged_path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    H = {h["house"]: h for h in d["houses"] if h.get("n_paired")}
    h = H.get(rec["house"])
    if h is None or rec["pair_index"] >= len(h["pairs"]):
        return False, "产物里没有 %s #%d" % (rec["house"], rec["pair_index"])
    ref = h["pairs"][rec["pair_index"]]
    if abs(float(ref["ratio_real"]) - rec["ratio_real"]) > 0:
        return False, "ratio_real 不一致：%r vs %r" % (ref["ratio_real"], rec["ratio_real"])
    worst = 0.0
    for arm, got in rec["arms"].items():
        want = ref.get(arm) or {}
        for k in KEYS:
            a_, b_ = want.get(k), got["scalars"].get(k)
            if a_ is None and b_ is None:
                continue
            if a_ is None or b_ is None:
                return False, "%s.%s 有一侧缺失：%r vs %r" % (arm, k, a_, b_)
            if k in DISCRETE_KEYS:
                if a_ != b_:                      # 离散量必须精确相等
                    return False, "%s.%s 离散量不一致：%r vs %r" % (arm, k, a_, b_)
                continue
            d = abs(float(a_) - float(b_))
            worst = max(worst, d)
            if d > TOL:                           # 连续量按容差（与卡 14B T2 同判据）
                return False, "%s.%s |Δ|=%.3e 超容差 %.0e（%r vs %r）" % (
                    arm, k, d, TOL, a_, b_)
    return True, "max|Δ| = %.3e" % worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--house", default="", help="单条：house 文件名")
    ap.add_argument("--pair-index", type=int, default=-1)
    ap.add_argument("--cases", default="", help="批量：stale_cases.json")
    ap.add_argument("--max-cases", type=int, default=80)
    ap.add_argument("--verify-against", default="",
                    help="g3_g4_2x3_merged.json —— **强烈建议必填**")
    ap.add_argument("--n-per-house", type=int, default=50)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--gap-m", type=float, default=0.9)
    ap.add_argument("--min-ratio", type=float, default=1.2)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    todo = []
    if a.cases:
        with open(a.cases, "r", encoding="utf-8") as fh:
            cj = json.load(fh)
        for side in ("worst", "best"):
            for c in cj.get(side, []):
                todo.append((c["house"], int(c["pair_index"]), side))
        todo = todo[:a.max_cases]
    elif a.house and a.pair_index >= 0:
        todo = [(a.house, a.pair_index, "single")]
    else:
        ap.error("要么给 --cases，要么给 --house + --pair-index")

    os.makedirs(a.out_dir, exist_ok=True)
    affinity, sha = load_affinity()
    print("冻结先验 sha256 %s ｜ 待重放 %d 条" % (sha[:8], len(todo)))

    ok_n = bad = miss = 0
    out_rows = []
    for name, pi, side in todo:
        p = os.path.join(a.houses_dir, name)
        if not os.path.exists(p):
            print("[MISS] %s 不存在" % name)
            miss += 1
            continue
        rec, found = replay_one(p, pi, a, affinity)
        if not found:
            print("[MISS] %s #%d 没复现出来" % (name, pi))
            miss += 1
            continue
        rec["side"] = side
        if a.verify_against:
            good, why = verify(rec, a.verify_against)
            rec["verified"] = bool(good)
            rec["verify_note"] = why
            if not good:
                print("[FAIL] %s #%d 重放不忠实：%s" % (name, pi, why))
                bad += 1
                continue
        ok_n += 1
        n_dec = sum(len(v["decisions"]) for v in rec["arms"].values())
        print("[ OK ] %-20s #%-3d %-14s 绕行 %.2f ｜ 决策记录 %d 条 ｜ %s"
              % (name, pi, rec["category"], rec["ratio_real"], n_dec,
                 rec.get("verify_note", "")))
        out_rows.append(rec)

    path = os.path.join(a.out_dir, "a3_cases.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"semantic_prior_sha256": sha, "frozen_policy": FROZEN,
                   "n_ok": ok_n, "n_verify_failed": bad, "n_missing": miss,
                   "cases": out_rows}, fh, ensure_ascii=False, indent=1)
    print("=" * 78)
    print("成功 %d ｜ **重放不忠实 %d** ｜ 没找到 %d" % (ok_n, bad, miss))
    print("saved: %s" % path)
    if bad:
        print("[FAIL] 有重放不忠实的 case —— 证据不可信，**停下报告**，不要交给 Agent")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
