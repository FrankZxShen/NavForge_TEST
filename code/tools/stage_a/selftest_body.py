#!/usr/bin/env python3
# stage_a/selftest_body.py — FrontierBody 的离线自测（mac 可跑，无需 habitat）
#
# 验的是**代码正确性**，不是科学结论。科学结论必须在 HM3D 上跑（a1'/a2'）。
#
#   T1 契约          E1/E2/E3 断言通过；BlindGreedyBody 被拒绝
#   T2 E2 运行期强制  伪造一次越界查询 → ObservationGate 必须抛异常
#   T3 部分图 ≠ 全图  跑完一条 episode 后，已知自由面积必须 < 全图可导航面积
#   T4 会规划         开放世界里绕过障碍到达；path_ratio ≈ 1；stuck 必须为 0
#   T5 decoy 效应     decoy 的 path_ratio 显著高于其阳性对照（同欧氏距离，共墙开门）
#   T6 决策可诊断     每次 frontier 决策都留下候选集 + 选中项 + 理由（E3）
#   T7 对照臂复现     同一批起止点上 BlindGreedyBody 卡停率 >> 0 而 FrontierBody = 0
#                     （EXP-023 的合成世界版复现）
#   T8 D8 语义通道    缺 scorer/sensor 必须报错；alpha=0 精确退化为 FBE；
#                     非平凡语义可改变选择且留下处理强度记录
#
# 运行：cd code/tools && python -m stage_a.selftest_body

from __future__ import print_function

import numpy as np

from .pathfinder_api import GridPathfinder
from .reference_body import (FrontierBody, BlindGreedyBody, ObservationGate,
                             assert_executor_contract, score_episode)
from . import synth_worlds as SW

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print("  %-34s %s  %s" % (name, "PASS" if ok else "FAIL", detail))
    return ok


def _p3(pf, xz):
    """(x,z) → habitat 风格 3D 点，并吸附到可导航处。"""
    return pf.snap_point(np.array([xz[0], 0.0, xz[1]], dtype=np.float32))


def run_pair(pf, start_xz, goal_xz, **kw):
    start, goal = _p3(pf, start_xz), _p3(pf, goal_xz)
    body = FrontierBody(pf, **kw)
    res = body.rollout(start, goal)
    gd, _ = pf.geodesic(start, goal)        # ← 评分器侧（执行体拿不到）
    return score_episode(res, gd), body


# ---------------------------------------------------------------------------
def t1_contract():
    print("\n[T1] 执行体契约 E1/E2/E3")
    pf, _ = SW.world_open()
    ok = True
    try:
        assert_executor_contract(FrontierBody(pf))
        ok &= check("FrontierBody 通过契约", True)
    except AssertionError as e:
        ok &= check("FrontierBody 通过契约", False, str(e)[:80])
    try:
        assert_executor_contract(BlindGreedyBody(pf))
        ok &= check("BlindGreedyBody 被拒绝", False, "竟然通过了契约")
    except AssertionError as e:
        ok &= check("BlindGreedyBody 被拒绝", "E1 VIOLATION" in str(e))
    return ok


def t2_gate_enforced():
    print("\n[T2] E2 运行期强制（越界查询必须抛异常）")
    pf, _ = SW.world_open()
    gate = ObservationGate(pf, sensor_range=5.0)
    gate.set_pose(np.array([8.0, 0.0, 8.0]))
    ok = check("半径内查询正常", gate.is_navigable((9.0, 0.0, 8.0)) in (True, False))
    try:
        gate.is_navigable((8.0 + 30.0, 0.0, 8.0))
        ok &= check("半径外查询被拦", False, "未抛异常")
    except AssertionError as e:
        ok &= check("半径外查询被拦", "E2 VIOLATION" in str(e))
    for bad in ("geodesic", "find_path", "snap_point", "random_point"):
        try:
            getattr(gate, bad)
            ok &= check("oracle `%s` 被封" % bad, False, "可访问")
        except AssertionError:
            ok &= check("oracle `%s` 被封" % bad, True)
    return ok


def t3_partial_not_full():
    print("\n[T3] 部分图 ≠ 全图（E2 的实质检验）")
    pf, _ = SW.world_linear()
    sc, _ = run_pair(pf, (2.5, 2.5), (14.5, 5.7))
    known = sc["map"]["known_free_m2"]
    total = pf.navigable_area
    frac = known / total
    ok = check("已知自由面积 < 全图", known < total * 0.98,
               "known=%.1fm2 total=%.1fm2 (%.0f%%)" % (known, total, 100 * frac))
    ok &= check("已知面积非零", known > 1.0)
    return ok


def t4_can_plan():
    print("\n[T4] E1 会规划：绕过障碍到达，且不卡停")
    results = []
    for name, fn in (("open", SW.world_open), ("linear", SW.world_linear),
                     ("star", SW.world_star), ("cycle", SW.world_cycle)):
        pf, _ = fn()
        pts = [pf.random_point() for _ in range(24)]
        n_reach = n_stuck = 0
        ratios = []
        for i in range(0, len(pts) - 1, 2):
            s, g = pts[i], pts[i + 1]
            gd, _ = pf.geodesic(s, g)
            if not np.isfinite(gd) or gd < 2.0:
                continue
            body = FrontierBody(pf)
            r = score_episode(body.rollout(s, g), gd)
            results.append(r)
            n_reach += int(r["reached"])
            n_stuck += int(r["stuck"])
            if r["reached"]:
                ratios.append(r["path_ratio"])
        print("    [%s] episodes=%d reached=%d stuck=%d median_path_ratio=%.2f"
              % (name, len(ratios) + (0 if not results else 0), n_reach, n_stuck,
                 np.median(ratios) if ratios else float("nan")))
    n_stuck_all = sum(int(r["stuck"]) for r in results)
    n_reach_all = sum(int(r["reached"]) for r in results)
    rr = [r["path_ratio"] for r in results if r["reached"]]
    ok = check("卡停率 = 0（v7 sanity）", n_stuck_all == 0, "stuck=%d" % n_stuck_all)
    ok &= check("到达率 ≥ 0.85", n_reach_all >= 0.85 * len(results),
                "%d/%d" % (n_reach_all, len(results)))
    ok &= check("到达者 path_ratio 中位数 ≤ 2.5",
                bool(rr) and np.median(rr) <= 2.5,
                "median=%.2f" % (np.median(rr) if rr else float("nan")))
    return ok


def t5_decoy_effect():
    print("\n[T5] decoy 效应：欧氏近但测地远 → path_ratio 抬升")
    out = {}
    for name, fn in SW.DECOY_PAIR:
        pf, meta = fn()
        s_xz = meta["decoy"]["start_xz"]
        g_xz = meta["decoy"]["goal_xz"]
        sc, _ = run_pair(pf, s_xz, g_xz)
        s3, g3 = _p3(pf, s_xz), _p3(pf, g_xz)
        eu = float(np.hypot(s3[0] - g3[0], s3[2] - g3[2]))
        out[name] = sc
        print("    [%-20s] euclid=%.1fm geodesic=%.1fm path_len=%.1fm "
              "path_ratio=%.2f reached=%s wasted=%d backtrack=%.2f"
              % (name, eu, sc["geodesic_d0"], sc["path_len"], sc["path_ratio"],
                 sc["reached"], sc["wasted_steps"], sc["backtrack_rate"]))
    d, c = out["synth_decoy"], out["synth_decoy_control"]
    ok = check("decoy 测地/欧氏比 > 3（结构造对了）",
               d["geodesic_d0"] / max(d["euclid_d0"], 1e-6) > 3.0,
               "%.2f" % (d["geodesic_d0"] / max(d["euclid_d0"], 1e-6)))
    ok &= check("对照组 测地≈欧氏", c["geodesic_d0"] / max(c["euclid_d0"], 1e-6) < 1.6,
                "%.2f" % (c["geodesic_d0"] / max(c["euclid_d0"], 1e-6)))
    ok &= check("decoy path_ratio > 对照 path_ratio",
                d["path_ratio"] > c["path_ratio"],
                "%.2f vs %.2f" % (d["path_ratio"], c["path_ratio"]))
    ok &= check("两者都到达（失败是效率退化，不是卡停）",
                d["reached"] and c["reached"],
                "decoy=%s ctrl=%s" % (d["reached"], c["reached"]))
    return ok


def t6_decisions_logged():
    print("\n[T6] E3 决策可诊断")
    pf, meta = SW.world_decoy()
    sc, _ = run_pair(pf, meta["decoy"]["start_xz"], meta["decoy"]["goal_xz"])
    dec = [x for x in sc["decisions"] if x["kind"] == "frontier"]
    ok = check("有 frontier 决策记录", len(dec) > 0, "n=%d" % len(dec))
    if dec:
        d0 = dec[0]
        ok &= check("记录候选集", "candidates" in d0 and len(d0["candidates"]) >= 1,
                    "n_cand=%d" % len(d0.get("candidates", [])))
        ok &= check("记录选中项与理由",
                    all(k in d0 for k in ("chosen_xz", "chosen_score", "rule")))
        ok &= check("每次决策有 outcome",
                    all("outcome" in x for x in dec))
        kinds = sorted(set(x["outcome"] for x in dec))
        print("    decision outcomes: %s" % kinds)
    return ok


def t7_exp023_replication():
    print("\n[T7] EXP-023 合成世界复现（同起止点，只换策略）")
    rows_b, rows_f = [], []
    for name, fn in (("linear", SW.world_linear), ("star", SW.world_star),
                     ("cycle", SW.world_cycle), ("decoy", SW.world_decoy)):
        pf, _ = fn()
        pts = [pf.random_point() for _ in range(30)]
        for i in range(0, len(pts) - 1, 2):
            s, g = pts[i], pts[i + 1]
            gd, _ = pf.geodesic(s, g)
            if not np.isfinite(gd) or gd < 2.0:
                continue
            rows_b.append(BlindGreedyBody(pf).rollout(s, g))
            rows_f.append(FrontierBody(pf).rollout(s, g))
    nb, nf = len(rows_b), len(rows_f)
    b_stall = sum(int(r["stalled"]) for r in rows_b) / max(nb, 1)
    f_stall = sum(int(r["stuck"]) for r in rows_f) / max(nf, 1)
    b_reach = sum(int(r["reached"]) for r in rows_b) / max(nb, 1)
    f_reach = sum(int(r["reached"]) for r in rows_f) / max(nf, 1)
    print("    n=%d  直线体: 卡停 %.0f%% / 到达 %.0f%%   FrontierBody: 卡停 %.0f%% / 到达 %.0f%%"
          % (nb, 100 * b_stall, 100 * b_reach, 100 * f_stall, 100 * f_reach))
    ok = check("直线体卡停率 >> 0（稻草人确实会卡）", b_stall > 0.2, "%.0f%%" % (100 * b_stall))
    ok &= check("FrontierBody 卡停率 = 0", f_stall == 0.0, "%.0f%%" % (100 * f_stall))
    ok &= check("FrontierBody 到达率 > 直线体", f_reach > b_reach,
                "%.0f%% vs %.0f%%" % (100 * f_reach, 100 * b_reach))
    return ok


def t8_semantic_channel():
    print("\n[T8] D8 语义通道（防静默退化与通道饿死）")
    pf, _ = SW.world_open()

    class Scorer(object):
        def __init__(self, active=True):
            self.active = active

        def frontier_multiplier(self, xz, seen):
            # 第二个候选得到强语义提示；alpha=0 对照则全部为 1。
            lift = 4.0 if self.active and float(xz[0]) > 5.0 else 1.0
            return 1.0 / lift, {"lift": lift, "n_near": len(seen)}

    ok = True
    try:
        FrontierBody(pf, selection="semantic")
        ok &= check("缺 semantic_scorer 被拒绝", False, "未抛异常")
    except ValueError:
        ok &= check("缺 semantic_scorer 被拒绝", True)

    body = FrontierBody(pf, task="objectnav", selection="semantic",
                        semantic_scorer=Scorer())
    s, g = pf.random_point(), pf.random_point()
    try:
        body.rollout(s, g, detector=lambda _: {"found": False, "seen_xz": None})
        ok &= check("缺 semantic_sensor 被拒绝", False, "未抛异常")
    except ValueError:
        ok &= check("缺 semantic_sensor 被拒绝", True)

    cands = [{"xz": (4.0, 4.0), "n_cells": 5},
             {"xz": (8.0, 4.0), "n_cells": 5}]
    costs = [1.0, 2.0]
    fbe = FrontierBody(pf, selection="nearest_to_agent")
    j_fbe, score_fbe = fbe._choose(cands, (3.0, 4.0), None, costs)
    sem0 = FrontierBody(pf, selection="semantic",
                        semantic_scorer=Scorer(active=False))
    j0, score0 = sem0._choose(cands, (3.0, 4.0), None, costs)
    ok &= check("alpha=0 精确退化为 FBE",
                j0 == j_fbe and np.allclose(score0, score_fbe),
                "choice=%d scores=%s" % (j0, score0))

    sem = FrontierBody(pf, selection="semantic",
                       semantic_scorer=Scorer(active=True))
    sem.seen_objects = [("sleeping", (8.0, 4.0))]
    js, _ = sem._choose(cands, (3.0, 4.0), None, costs)
    ok &= check("非平凡语义能改变 FBE 选择",
                j_fbe == 0 and js == 1, "FBE=%d semantic=%d" % (j_fbe, js))
    detail = sem._last_choice_details[1]
    ok &= check("处理强度 telemetry 已记录",
                detail["semantic_multiplier"] != 1.0
                and sem._last_fbe_index == j_fbe,
                "mult=%.2f fbe_index=%d"
                % (detail["semantic_multiplier"], sem._last_fbe_index))
    return ok


def main():
    print("=" * 74)
    print("FrontierBody 离线自测（合成世界；验代码正确性，非科学结论）")
    print("=" * 74)
    for fn in (t1_contract, t2_gate_enforced, t3_partial_not_full, t4_can_plan,
               t5_decoy_effect, t6_decisions_logged, t7_exp023_replication,
               t8_semantic_channel):
        fn()
    print("\n" + "=" * 74)
    print("SELFTEST: %d PASS / %d FAIL" % (len(PASS), len(FAIL)))
    if FAIL:
        print("FAILED: %s" % ", ".join(FAIL))
    print("=" * 74)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
