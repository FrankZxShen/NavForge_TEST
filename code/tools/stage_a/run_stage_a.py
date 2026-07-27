#!/usr/bin/env python3
# stage_a/run_stage_a.py — Stage A 唯一入口（idea.md §9.2 Stage A）
#
# Stage A 三步（严格顺序，前一步不过不许进下一步）：
#   a1  前置检查：HM3D 可加载 / navmesh 可用 / 建图非退化
#   a2  复现既有 deadend 判据 → 走通 C3 的 A+B 新反标定 → 通过则**冻结**
#   a3  Agent 从真实失败证据里自生成 1 个新判据 → 同一套 A+B → 通过则冻结
#         a3-evidence : 产出证据包（给 Claude Code 读）
#         a3          : 校验 agent_criteria.py 里的候选判据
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

    # --- C2 参考执行体确实观测受限 ---
    print("\n[C2] 防线② · 参考执行体不得使用全局规划器")
    from stage_a.reference_body import BlindGreedyBody, assert_observation_limited
    body = BlindGreedyBody(scenes[0]["pf"])
    assert_observation_limited(body)
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_body.py")).read()
    body_fn = src.split("def rollout(")[1].split("\n    def ")[0]
    leaked = [k for k in ("find_path", "geodesic", "ShortestPath") if k in body_fn]
    good = not leaked
    ok &= good
    print("  rollout() 内出现的全局规划调用: %s  %s" % (leaked or "无", "PASS" if good else "FAIL"))

    # --- C3 B 段统计：判据能否与 grounded 卡停相关 + 阴性对照 ---
    #
    # ⚠ 这里判的是**统计管线是否正确**，不是科学结论。合成世界只有 4 个、样本量小，
    #   held-out 子集不具备检验功效；真正的 held-out 门限（B_AUC_MIN/B_P_MAX）
    #   只在 HM3D 上判（--stage a2/a3）。所以自测在**合并样本**上判，并强制阴性对照。
    print("\n[C3] B 段 · grounded 相关性 + 阴性对照（合并样本；真门限在 HM3D 上判）")
    pooled = CAL.segment_B(scenes, "deadend_topo", n_goals=12, tag="pooled")
    ctrl = CAL.segment_B(scenes, "random_control", n_goals=12, tag="pooled/阴性对照")
    a_p, p_p = pooled.get("auc", float("nan")), pooled.get("mannwhitney_p_greater", float("nan"))
    a_c = ctrl.get("auc", float("nan"))
    ctrl_ok = CAL.CONTROL_AUC_BAND[0] <= a_c <= CAL.CONTROL_AUC_BAND[1]
    good = (np.isfinite(a_p) and a_p >= CAL.B_AUC_MIN and np.isfinite(p_p)
            and p_p <= CAL.B_P_MAX and ctrl_ok and a_p > a_c)
    ok &= good
    print("  deadend AUC=%.3f p=%.3g | 阴性对照 AUC=%.3f (须落在 %s) | %s"
          % (a_p, p_p, a_c, CAL.CONTROL_AUC_BAND, "PASS" if good else "FAIL"))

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
                 min_region_m2=1.0):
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
    for name, glb in inv:
        try:
            sim, pf = H.load_pathfinder(glb)
        except Exception as e:
            print("  [%s] LOAD FAILED: %s" % (name, e))
            continue
        sims.append(sim)
        try:
            scenes.append(CAL.analyze_scene(pf, name, n_samples=n_samples, cell=cell,
                                            r_core=r_core, min_region_m2=min_region_m2))
        except Exception as e:
            print("  [%s] ANALYZE FAILED: %s" % (name, e))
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
            "scene": sc["name"], "n_regions": G.number_of_nodes(), "n_edges": G.number_of_edges(),
            "n_deg1": int(sum(1 for d in degs if d == 1)),
            "navigable_area_m2": float(sc["pf"].navigable_area),
            "grid_free_area_m2": float(sc["grid"].free_area_m2),
            "gate_widths_m": sorted(round(float(d["gate_width_m"]), 3)
                                    for _, _, d in G.edges(data=True))[:12],
        })
    degenerate = [r["scene"] for r in rows if r["n_regions"] < 2]
    print("\n=== a1 前置检查 ===")
    print("  场景数=%d, 建图退化(<2 区域)=%d %s" % (len(rows), len(degenerate), degenerate))
    print("  总 deg-1 区域=%d" % sum(r["n_deg1"] for r in rows))
    ok = len(rows) >= 3 and len(degenerate) <= len(rows) // 3
    print("  → a1: %s" % ("PASS" if ok else "FAIL（先调 --cell/--r-core 或换场景，再进 a2）"))
    _save(args.out, "a1_inventory.json", {"scenes": rows, "passed": ok})
    for s in sims:
        s.close()
    return ok


def stage_a2(args):
    """复现 deadend 判据 → A+B → 冻结。"""
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    if len(scenes) < 3:
        print("场景不足 3 个，held-out 无意义，终止。")
        return False
    rep = CAL.run_calibration(scenes, "deadend_topo", n_goals=args.n_goals,
                              do_robustness=not args.no_robustness,
                              holdout_frac=args.holdout, n_samples=args.n_samples,
                              cell=args.cell)
    _save(args.out, "a2_deadend_topo_calibration.json", CAL.strip_rows(rep))
    _save_rows(args.out, "a2_deadend_topo_rollouts.json", rep)
    if rep["verdict"]["overall_passed"]:
        p = C.freeze("deadend_topo", rep["verdict"], os.path.join(args.out, "frozen"))
        print("  已冻结 → %s" % p)
    else:
        print("  未通过 → **不冻结**。请回写 logs/ 记录负结果，再决定调参还是改判据定义。")
    for s in sims:
        s.close()
    return rep["verdict"]["overall_passed"]


def stage_a3_evidence(args):
    """产出 grounded 失败证据包，供 Claude Code 诊断→编译新判据。"""
    from stage_a.reference_body import BlindGreedyBody, assert_observation_limited
    scenes, sims = _load_scenes(args.n_scenes, args.scenes, args.n_samples,
                                args.cell, args.r_core, args.min_region)
    calib_names, held_names = CAL.split_scenes([s["name"] for s in scenes], args.holdout)
    evidence = []
    for sc in scenes:
        if sc["name"] not in calib_names:
            continue          # ⚠ 只暴露 calib 场景，held-out 绝不给 agent 看
        body = BlindGreedyBody(sc["pf"])
        assert_observation_limited(body)
        rows = CAL.rollout_scene(sc, body, n_goals=args.n_goals)
        for r in rows:
            f = sc["feats"][r["region_id"]]
            evidence.append({
                "scene": sc["name"],
                "region_id": r["region_id"],
                "grounded": {k: r[k] for k in
                             ("stalled", "reached", "n_steps", "progress_ratio",
                              "euclid_d0", "euclid_dT", "path_len", "detour_ratio",
                              "geodesic_d0", "start", "goal", "end")},
                "geometry": {k: v for k, v in f.items() if not k.startswith("_")},
                "already_explained_by_deadend_topo": C.evaluate("deadend_topo", f)["fires"],
            })
    n_stall = sum(1 for e in evidence if e["grounded"]["stalled"])
    n_unexpl = sum(1 for e in evidence
                   if e["grounded"]["stalled"] and not e["already_explained_by_deadend_topo"])
    pack = {
        "note": "失败标签均来自模拟器执行（BlindGreedyBody rollout）。"
                "agent 只能据此提出**新几何判据**，不得把自己的判断当标签。",
        "split": {"calib_exposed": calib_names, "heldout_hidden": held_names},
        "feature_keys": C.FEATURE_KEYS,
        "n_rollouts": len(evidence), "n_stalled": n_stall,
        "n_stalled_unexplained_by_deadend_topo": n_unexpl,
        "evidence": evidence,
    }
    _save(args.out, "a3_failure_evidence.json", pack)
    print("\n=== a3 证据包 ===")
    print("  rollouts=%d  stalled=%d  其中 deadend_topo 未解释=%d (%.0f%%)"
          % (len(evidence), n_stall, n_unexpl, 100.0 * n_unexpl / max(n_stall, 1)))
    print("  → 交给 Claude Code：读 %s + stage_a/agent_protocol.md，写 stage_a/agent_criteria.py"
          % os.path.join(args.out, "a3_failure_evidence.json"))
    for s in sims:
        s.close()
    return True


def stage_a3(args):
    """校验 agent 自生成判据（同一套 A+B，同一条 held-out）。"""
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
    ap = argparse.ArgumentParser(description="NavForge Stage A (idea.md v6 §9.2)")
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
