#!/usr/bin/env python3
# stage_a/run_stage_a.py — Stage A 唯一入口（idea.md §9.2 Stage A）
#
# Stage A 三步（严格顺序，前一步不过不许进下一步）：
#   a1  前置检查：HM3D 可加载 / navmesh 可用 / 建图非退化
#   a2  把 decoy 判据（v7 首个旋钮）走通 C3 的 A+B 反标定 → 通过则**冻结**
#   a3  ⚠ 历史实现：Agent 从真实失败证据里自生成 1 个新判据
#         a3-evidence : 产出证据包（给 Claude Code 读）
#         a3          : 校验 agent_criteria.py 里的候选判据
#
# 2026-07-30 D8 后的状态：
#   旧 a3 是 PointNav/纯几何 FBE 管线，证据包明写“策略没有语义知识”，不能作为现行 W5。
#   默认已封锁；只允许 `--allow-legacy-a3` 做历史复现。现行顺序见
#   WORKFLOW_STAGE_A_v9.md §6：先过 W4 三臂闸门，再另建语义 π 的 W5。
#
# 用法（Ubuntu, sagenav 环境）：
#   source env.sh && conda activate sagenav
#   python -m stage_a.run_stage_a --selftest                       # 先自测，无需 habitat
#   python -m stage_a.run_stage_a --stage a1 --n-scenes 12
#   python -m stage_a.run_stage_a --stage a2 --n-scenes 12
#   python -m stage_a.run_stage_a --stage a3-evidence --n-scenes 12
#   python -m stage_a.run_stage_a --stage a3 --criterion <agent 判据名> --n-scenes 12
#
# 运行目录：repo/code/tools （env.sh 已把它放进 PYTHONPATH）

from __future__ import print_function

import argparse
import json
import os
import sys

import numpy as np

if __package__ in (None, ""):                     # 支持 `python stage_a/run_stage_a.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from stage_a import calibrate as CAL
    from stage_a import criteria as C
    from stage_a import synth_worlds
else:
    from . import calibrate as CAL
    from . import criteria as C
    from . import synth_worlds

OUT_DEFAULT = os.path.join(os.environ.get("NAVFORGE_OUT",
                                          os.path.join(os.path.expanduser("~"), "navforge_out")),
                           "stage_a")


# ===========================================================================
# 自测（无 habitat，mac 可跑）
# ===========================================================================
def selftest(verbose=True):
    print("=" * 72)
    print("Stage A SELFTEST — 合成户型上验证 建图/判据/参考执行体/A+B统计 的数学正确性")
    print("=" * 72)
    ok = True

    # --- C0 建图与判据在已知 GT 上是否正确 ---
    print("\n[C0] 拓扑判据 vs 构造 GT")
    scenes = []
    for name, pf, gt in synth_worlds.build_all():
        sc = CAL.analyze_scene(pf, name, n_samples=2500, cell=0.08,
                               r_core=0.55, min_region_m2=1.0, verbose=False)
        hits = [rid for rid, f in sc["feats"].items()
                if C.evaluate("deadend_topo", f)["fires"]]
        got, exp = len(hits), gt["expected_deadends"]
        good = (got == exp)
        ok &= good
        print("  %-20s regions=%2d edges=%2d  deadend: got=%d expected=%d  %s"
              % (name, sc["G"].number_of_nodes(), sc["G"].number_of_edges(),
                 got, exp, "PASS" if good else "FAIL"))
        scenes.append(sc)

    # --- C1 A 段：漏斗独立确认 ---
    print("\n[C1] A 段 · 漏斗测试（pathfinder 独立源）")
    rates = []
    for sc in scenes:
        for rid, f in sc["feats"].items():
            if C.evaluate("deadend_topo", f)["fires"]:
                r = CAL.funnel_test(sc, rid)
                rates.append(r["pass_rate"])
    mf = float(np.mean(rates)) if rates else 0.0
    good = mf >= CAL.A_FUNNEL_MIN
    ok &= good
    print("  mean funnel pass = %.3f (>= %.2f)  %s" % (mf, CAL.A_FUNNEL_MIN, "PASS" if good else "FAIL"))

    # --- C2 参考执行体满足契约 E1/E2/E3 ---
    print("\n[C2] 执行体契约 E1/E2/E3（idea.md v7 §1.5）")
    from stage_a.reference_body import (FrontierBody, BlindGreedyBody,
                                        assert_executor_contract)
    good = True
    try:
        assert_executor_contract(FrontierBody(scenes[0]["pf"]))
    except AssertionError as e:
        good = False
        print("  FrontierBody 未过契约: %s" % str(e)[:100])
    try:
        assert_executor_contract(BlindGreedyBody(scenes[0]["pf"]))
        good = False
        print("  ⚠ BlindGreedyBody 竟通过了契约（E1 应当拒绝它）")
    except AssertionError:
        pass
    ok &= good
    print("  FrontierBody 过 / BlindGreedyBody 被拒: %s" % ("PASS" if good else "FAIL"))
    print("  （更完整的执行体自测见 `python -m stage_a.selftest_body`，29 项）")

    # --- C3 B 段统计：判据 vs **连续** grounded 失败信号 + 阴性对照 ---
    #
    # ⚠ 这里判的是**统计管线是否正确**，不是科学结论。合成世界样本量小、
    #   held-out 子集不具备检验功效；真门限（B_AUC_MIN/B_P_MAX/分层 AUC）
    #   只在 HM3D 上判（--stage a2/a3）。故自测在**合并样本**上判，并强制阴性对照。
    print("\n[C3] B 段 · 连续失败信号相关性 + 阴性对照（合并样本；真门限在 HM3D 上判）")
    decoy_scenes = []
    for name, pf, gt in synth_worlds.build_decoy_pair():
        decoy_scenes.append(CAL.analyze_scene(pf, name, n_samples=2500, cell=0.08,
                                              r_core=0.55, min_region_m2=1.0, verbose=False))
    pool = scenes + decoy_scenes
    pooled = CAL.segment_B(pool, "decoy_pair", n_goals=4, tag="pooled")
    ctrl = CAL.segment_B(pool, "random_control_pair", n_goals=4, tag="pooled/阴性对照")
    a_p, p_p = pooled.get("auc", float("nan")), pooled.get("mannwhitney_p_greater", float("nan"))
    a_c = ctrl.get("auc", float("nan"))
    ctrl_ok = CAL.CONTROL_AUC_BAND[0] <= a_c <= CAL.CONTROL_AUC_BAND[1]
    stuck_ok = pooled.get("stuck_rate", 1.0) <= 0.02
    good = (np.isfinite(a_p) and a_p >= CAL.B_AUC_MIN and np.isfinite(p_p)
            and p_p <= CAL.B_P_MAX and ctrl_ok and a_p > a_c and stuck_ok)
    ok &= good
    print("  decoy_pair AUC=%.3f p=%.3g | 阴性对照 AUC=%.3f (须落在 %s) | 卡停率=%.1f%% | %s"
          % (a_p, p_p, a_c, CAL.CONTROL_AUC_BAND, 100 * pooled.get("stuck_rate", float("nan")),
             "PASS" if good else "FAIL"))

    # --- C5 split 的确定性（换机器必须得到同一 held-out） ---
    print("\n[C5] held-out split 确定性")
    names = [s["name"] for s in scenes]
    s1 = CAL.split_scenes(names, 0.5)
    s2 = CAL.split_scenes(list(reversed(names)), 0.5)
    good = (s1 == s2)
    ok &= good
    print("  split(order A)=%s  split(order B)=%s  %s" % (s1[1], s2[1], "PASS" if good else "FAIL"))

    # --- C4 AUC 实现自检 ---
    print("\n[C4] AUC 实现自检")
    a1 = CAL.auc([0, 0, 1, 1], [0, 0, 1, 1])
    a2 = CAL.auc([1, 1, 0, 0], [0, 0, 1, 1])
    a3 = CAL.auc([0, 1, 0, 1], [0, 0, 1, 1])
    good = abs(a1 - 1.0) < 1e-9 and abs(a2 - 0.0) < 1e-9 and abs(a3 - 0.5) < 1e-9
    ok &= good
    print("  perfect=%.2f inverted=%.2f random=%.2f  %s" % (a1, a2, a3, "PASS" if good else "FAIL"))

    print("\n" + "=" * 72)
    print("SELFTEST: %s" % ("ALL PASS" if ok else "FAIL"))
    print("=" * 72)
    return ok


# ===========================================================================
# HM3D 阶段
# ===========================================================================
def _load_scenes(n_scenes, names=None, n_samples=1500, cell=0.08, r_core=0.55,
                 min_region_m2=1.0, min_floor_area=12.0, max_floors=4):
    """加载 HM3D 场景并做建图。返回 (scenes, sims) —— sims 需在最后关闭。"""
    from stage_a import hm3d_scenes as H
    inv = H.list_scenes()
    if names:
        want = set(names)
        inv = [x for x in inv if x[0] in want or x[0].split("-")[-1] in want]
    inv = inv[:n_scenes]
    if not inv:
        raise RuntimeError("no HM3D scenes found under HM3D_ROOT=%s" % H.HM3D_ROOT)
    print("dataset_config: %s" % H.find_dataset_config())
    scenes, sims = [], []
    for name, path, kind in inv:
        try:
            sim, pf = H.open_scene(path, kind)
        except Exception as e:
            print("  [%s] LOAD FAILED: %s" % (name, e))
            continue
        if sim is not None:          # navmesh-only 路线没有 Simulator，无需关闭
            sims.append(sim)
        # HM3D val **普遍是多层户型**；Stage A 的结构分析是 2D 的，故逐层展开成子场景。
        # 命名 `SCENE#f<k>`，held-out split 按 `#` 之前的 base scene 分组，防泄漏。
        try:
            floors = pf.floor_levels(min_area_m2=max(12.0, min_floor_area))
        except Exception as e:
            print("  [%s] FLOOR DETECT FAILED: %s" % (name, e))
            floors = []
        if not floors:
            print("  [%s] 无有效楼层（可导航面积过小），跳过" % name)
            continue
        for k, fl in enumerate(floors[:max_floors]):
            sub = "%s#f%d" % (name, k)
            try:
                scenes.append(CAL.analyze_scene(pf, sub, n_samples=n_samples, cell=cell,
                                                r_core=r_core, min_region_m2=min_region_m2,
                                                floor_height=fl["height"], base_scene=name))
            except Exception as e:
                print("  [%s] ANALYZE FAILED: %s" % (sub, e))
    return scenes, sims


def stage_a1(args):
    """前置检查：能加载、navmesh 有效、建图非退化。"""
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    rows = []
    for sc in scenes:
        G = sc["G"]
        degs = [G.degree(n) for n in G.nodes]
        rows.append({
            "scene": sc["name"], "base_scene": sc.get("base_scene"),
            "floor_height": sc.get("floor_height"),
            "n_regions": G.number_of_nodes(), "n_edges": G.number_of_edges(),
            "n_deg1": int(sum(1 for d in degs if d == 1)),
            "navigable_area_m2": float(sc["pf"].navigable_area),
            "grid_free_area_m2": float(sc["grid"].free_area_m2),
            "gate_widths_m": sorted(round(float(d["gate_width_m"]), 3)
                                    for _, _, d in G.edges(data=True))[:12],
        })
    degenerate = [r["scene"] for r in rows if r["n_regions"] < 2]
    print("\n=== a1 前置检查 ===")
    print("  楼层数=%d（来自 %d 栋）, 建图退化(<2 区域)=%d %s"
          % (len(rows), len(set(r["base_scene"] for r in rows)), len(degenerate), degenerate))
    print("  总 deg-1 区域=%d" % sum(r["n_deg1"] for r in rows))
    cover = [r["grid_free_area_m2"] for r in rows]
    print("  单层建图面积: min=%.1f med=%.1f max=%.1f m2"
          % (min(cover), float(np.median(cover)), max(cover)))
    ok = len(rows) >= 3 and len(degenerate) <= len(rows) // 3
    print("  → a1: %s" % ("PASS" if ok else "FAIL（先调 --cell/--r-core 或换场景，再进 a2）"))
    _save(args.out, "a1_inventory.json", {"scenes": rows, "passed": ok})
    for s in sims:
        if s is not None:
            s.close()
    return ok


def stage_a2(args):
    """v7: 把 **decoy 判据**（欧氏近但测地远）走通 C3 的 A+B 反标定 → 通过则冻结。

    ⚠ v6 时这里是 deadend_topo；PI 2026-07-28 拍板舍弃 deadend 旋钮，
      其失败结论依赖已作废的稻草人执行体。deadend_topo 现仅作管线自测用例。
    """
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    if len(scenes) < 3:
        print("场景不足 3 个，held-out 无意义，终止。")
        return False
    crit = args.criterion or "decoy_pair"
    rep = CAL.run_calibration(scenes, crit, n_goals=args.n_goals,
                              do_robustness=not args.no_robustness,
                              holdout_frac=args.holdout, n_samples=args.n_samples,
                              cell=args.cell)
    _save(args.out, "a2_%s_calibration.json" % crit, CAL.strip_rows(rep))
    _save_rows(args.out, "a2_%s_rollouts.json" % crit, rep)
    if rep["verdict"]["overall_passed"]:
        p = C.freeze(crit, rep["verdict"], os.path.join(args.out, "frozen"))
        print("  已冻结 → %s" % p)
    else:
        print("  未通过 → **不冻结**。请回写 logs/ 记录负结果，再决定调参还是改判据定义。")
    for s in sims:
        if s is not None:
            s.close()
    return rep["verdict"]["overall_passed"]


def stage_a3_evidence(args):
    """产出 grounded 失败证据包，供 Claude Code 诊断→编译新判据。"""
    if not args.allow_legacy_a3:
        print("⛔ a3-evidence 是 D8 前的历史通路（PointNav/纯几何 FBE），不能作为现行 W5。")
        print("   先跑 `bash code/tools/stage_a/workflow.sh w4`；W4 工程闸门与效果判读后，")
        print("   按 WORKFLOW_STAGE_A_v9.md §6 构建语义 π 的新证据链。")
        print("   仅为历史复现时显式加 --allow-legacy-a3。")
        return False
    from stage_a.reference_body import FrontierBody, assert_executor_contract
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    calib_names, held_names = CAL.split_scenes([s["name"] for s in scenes], args.holdout)
    evidence = []
    for sc in scenes:
        if sc["name"] not in calib_names:
            continue          # ⚠ 只暴露 calib 场景，held-out 绝不给 agent 看
        body = FrontierBody(sc["pf"])
        assert_executor_contract(body)
        rows = CAL.rollout_scene(sc, body, n_goals=args.n_goals)
        for r in rows:
            f = sc["feats"][r["region_id"]]
            evidence.append({
                "scene": sc["name"],
                "region_id": r["region_id"],
                "grounded": {k: r.get(k) for k in
                             ("reached", "budget_exhausted", "stuck", "n_steps",
                              "path_len", "path_ratio", "backtrack_rate",
                              "wasted_steps", "wasted_rate", "n_frontier_decisions",
                              "progress_ratio", "euclid_d0", "euclid_dT",
                              "geodesic_d0", "start", "goal", "end")},
                "geometry": {k: v for k, v in f.items() if not k.startswith("_")},
                "already_explained_by_decoy": C.evaluate("decoy_pair", r["_pair_features"])["fires"]
                if "_pair_features" in r else None,
            })
    hi = np.nanpercentile([e["grounded"]["path_ratio"] for e in evidence], 75) if evidence else 0.0
    n_stall = sum(1 for e in evidence if (e["grounded"]["path_ratio"] or 0) >= hi)
    n_unexpl = sum(1 for e in evidence
                   if (e["grounded"]["path_ratio"] or 0) >= hi and not e["already_explained_by_decoy"])
    pack = {
        "note": "失败标签均来自模拟器执行（FrontierBody rollout，连续效率退化）。"
                "agent 只能据此提出**新几何判据**，不得把自己的判断当标签。",
        "split": {"calib_exposed": calib_names, "heldout_hidden": held_names},
        "feature_keys": C.FEATURE_KEYS,
        "n_rollouts": len(evidence), "n_stalled": n_stall,
        "n_stalled_unexplained_by_deadend_topo": n_unexpl,
        "evidence": evidence,
    }
    _save(args.out, "a3_failure_evidence.json", pack)
    print("\n=== a3 证据包 ===")
    print("  rollouts=%d  高 path_ratio(上四分位)=%d  其中 decoy 未解释=%d (%.0f%%)"
          % (len(evidence), n_stall, n_unexpl, 100.0 * n_unexpl / max(n_stall, 1)))
    print("  → 交给 Claude Code：读 %s + stage_a/agent_protocol.md，写 stage_a/agent_criteria.py"
          % os.path.join(args.out, "a3_failure_evidence.json"))
    for s in sims:
        if s is not None:
            s.close()
    return True


def stage_a3(args):
    """校验 agent 自生成判据（同一套 A+B，同一条 held-out）。"""
    if not args.allow_legacy_a3:
        print("⛔ a3 是 D8 前的历史验证通路；它不检验语义 π，也不是现行 W5。")
        print("   仅为历史复现时显式加 --allow-legacy-a3。")
        return False
    C.load_agent_criteria()
    if not args.criterion:
        print("需要 --criterion <name>；已注册: %s" % C.available())
        return False
    try:
        meta = C.get(args.criterion)
    except KeyError:
        print("未注册的判据 %r。已注册: %s\n"
              "→ 先按 stage_a/agent_protocol.md §3 把判据写进 stage_a/agent_criteria.py"
              % (args.criterion, C.available()))
        return False
    if meta["origin"] != "agent":
        print("⚠ %s 的 origin=%s，不是 agent 自生成判据。a3 的科学主张是「自扩展」，"
              "请用 agent 写入 agent_criteria.py 的判据。" % (args.criterion, meta["origin"]))
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    rep = CAL.run_calibration(scenes, args.criterion, n_goals=args.n_goals,
                              do_robustness=not args.no_robustness,
                              holdout_frac=args.holdout, n_samples=args.n_samples,
                              cell=args.cell)
    _save(args.out, "a3_%s_calibration.json" % args.criterion, CAL.strip_rows(rep))
    _save_rows(args.out, "a3_%s_rollouts.json" % args.criterion, rep)
    if rep["verdict"]["overall_passed"]:
        p = C.freeze(args.criterion, rep["verdict"], os.path.join(args.out, "frozen"))
        print("  已冻结 → %s" % p)
        print("  ✅ Stage A 过关条件达成：判据自扩展(C1) + 真实数据反标定(C3) 均被证明可行。")
    else:
        print("  未通过 → 不冻结。**负结果同样是结论**，请如实回写 logs/。")
    for s in sims:
        if s is not None:
            s.close()
    return rep["verdict"]["overall_passed"]


# ===========================================================================
def _save(out_dir, fname, obj):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, fname)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    print("  saved: %s" % p)
    return p


def _save_rows(out_dir, fname, rep):
    rows = []
    for k in ("B_calib", "B_heldout", "B_control_heldout"):
        for r in rep.get(k, {}).get("rows", []):
            r = dict(r)
            r["_segment"] = k
            rows.append(r)
    return _save(out_dir, fname, {"n": len(rows), "rows": rows})


def main():
    ap = argparse.ArgumentParser(description="NavForge Stage A (idea.md v7 §9.2)")
    ap.add_argument("--selftest", action="store_true", help="无需 habitat 的离线自测")
    ap.add_argument("--stage", choices=["a1", "a2", "a3-evidence", "a3"])
    ap.add_argument("--criterion", default=None, help="a3 要校验的判据名")
    ap.add_argument("--n-scenes", type=int, default=12)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--n-samples", type=int, default=1500)
    ap.add_argument("--n-goals", type=int, default=6)
    ap.add_argument("--cell", type=float, default=0.08)
    ap.add_argument("--r-core", type=float, default=0.55)
    ap.add_argument("--min-region", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.4)
    ap.add_argument("--no-robustness", action="store_true", help="跳过阈值鲁棒带（快跑用）")
    ap.add_argument("--allow-legacy-a3", action="store_true",
                    help="仅历史复现：允许运行 D8 前的 PointNav/FBE a3 通路")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--list-criteria", action="store_true")
    args = ap.parse_args()

    if args.list_criteria:
        C.load_agent_criteria()
        for n in C.available():
            m = C.get(n)
            print("%-24s origin=%-6s v%d  %s" % (n, m["origin"], m["version"], m["doc"][:60]))
        return 0
    if args.selftest:
        return 0 if selftest() else 1
    if not args.stage:
        ap.error("需要 --stage {a1,a2,a3-evidence,a3} 或 --selftest")

    fn = {"a1": stage_a1, "a2": stage_a2, "a3-evidence": stage_a3_evidence, "a3": stage_a3}[args.stage]
    return 0 if fn(args) else 1


if __name__ == "__main__":
    sys.exit(main())
