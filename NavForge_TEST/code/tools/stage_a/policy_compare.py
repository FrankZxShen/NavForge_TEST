#!/usr/bin/env python3
# stage_a/policy_compare.py — W4 语义 π vs FBE 的配对审计与统计
#
# 这不是普通的“打印两列均值”。W4 必须同时回答三件互相独立的事：
#   1) 数据是否真配对（分片齐、scene/category/start/goal 逐条相同）；
#   2) 语义臂是否真的改变过 frontier 排序（防 EXP-046 的通道饿死）；
#   3) 改变后任务指标向哪边移动（科学结果，不用工程阈值硬判“通过”）。
#
# 显著性以“建筑”为独立单位：同栋不同楼层/episode 不是独立样本，不能拿几千条
# episode 直接灌出一个很小的 p 值。

from __future__ import print_function

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from .census_merge import (episode_key, health, load_shards, validate_pairing,
                           validate_shards)


PRIMARY_FIELDS = (
    ("reached", True),
    ("spl", True),
    ("soft_spl", True),
    ("path_len", False),
    ("n_decisions", False),
    ("total_regret_m", False),
    ("mean_regret_m", False),
)


def _paired_rows(a, b):
    """按 episode 身份配对；重复 key 也按多重集合保留。"""
    ga, gb = defaultdict(list), defaultdict(list)
    for r in a:
        ga[episode_key(r)].append(r)
    for r in b:
        gb[episode_key(r)].append(r)
    pairs = []
    for k in sorted(ga, key=repr):
        for ra, rb in zip(ga[k], gb[k]):
            pairs.append((ra, rb))
    return pairs


def _building(row):
    return str(row.get("scene", "")).split("#")[0]


def _number(row, key):
    if key == "reached":
        return float(bool(row.get(key)))
    v = row.get(key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _cluster_ci(values, seed=0, n_boot=4000):
    """建筑均值的 cluster bootstrap 95% CI。"""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(int(n_boot), len(x)))
    boot = x[idx].mean(axis=1)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def paired_effect(pairs, key, higher_is_better=True):
    """正数统一表示 treatment 更好。"""
    by_building = defaultdict(list)
    raw = []
    for a, b in pairs:
        va, vb = _number(a, key), _number(b, key)
        if not (np.isfinite(va) and np.isfinite(vb)):
            continue
        improvement = (vb - va) if higher_is_better else (va - vb)
        raw.append(improvement)
        by_building[_building(a)].append(improvement)

    raw = np.asarray(raw, dtype=float)
    bm = np.asarray([np.mean(v) for _, v in sorted(by_building.items())], dtype=float)
    p = float("nan")
    if len(bm) and np.any(np.abs(bm) > 1e-12):
        try:
            from scipy.stats import wilcoxon
            p = float(wilcoxon(bm, alternative="two-sided").pvalue)
        except Exception:
            pass
    return {
        "metric": key,
        "positive_means_treatment_better": True,
        "n_episodes": int(len(raw)),
        "n_buildings": int(len(bm)),
        "episode_mean_improvement": float(np.mean(raw)) if len(raw) else float("nan"),
        "episode_median_improvement": float(np.median(raw)) if len(raw) else float("nan"),
        "building_mean_improvement": float(np.mean(bm)) if len(bm) else float("nan"),
        "building_bootstrap_95ci": _cluster_ci(bm),
        "building_wilcoxon_p_two_sided": p,
        "episode_win_rate": float(np.mean(raw > 1e-12)) if len(raw) else float("nan"),
        "episode_tie_rate": float(np.mean(np.abs(raw) <= 1e-12)) if len(raw) else float("nan"),
    }


def activation(rows):
    """处理强度：只汇总语义决策，不碰 oracle regret。"""
    n_dec = sum(int(r.get("n_semantic_decisions", 0)) for r in rows)
    n_cand = sum(int(r.get("n_semantic_candidates", 0)) for r in rows)
    n_nontriv_cand = sum(
        int(r.get("n_semantic_nontrivial_candidates", 0)) for r in rows)
    n_nontriv_dec = sum(
        int(r.get("n_semantic_nontrivial_decisions", 0)) for r in rows)
    n_changed = sum(int(r.get("n_semantic_changed_decisions", 0)) for r in rows)
    n_gated = sum(int(r.get("n_semantic_gated_decisions", 0)) for r in rows)
    n_attempted = n_changed + n_gated  # T3: 门控也是处理，scorer 想改变选择的都算
    seen = [int(d.get("n_seen_semantic_objects", 0))
            for r in rows for d in r.get("decision_regrets", [])
            if d.get("rule") == "semantic"]
    return {
        "n_semantic_decisions": int(n_dec),
        "n_semantic_candidates": int(n_cand),
        "nontrivial_candidate_rate": (
            float(n_nontriv_cand) / n_cand if n_cand else float("nan")),
        "nontrivial_decision_rate": (
            float(n_nontriv_dec) / n_dec if n_dec else float("nan")),
        "changed_vs_fbe_decision_rate": (
            float(n_changed) / n_dec if n_dec else float("nan")),
        "gating_applied_decision_rate": (
            float(n_gated) / n_dec if n_dec else float("nan")),
        "attempted_change_rate": (
            float(n_attempted) / n_dec if n_dec else float("nan")),
        "seen_objects_per_decision_median": (
            float(np.median(seen)) if seen else float("nan")),
    }


def null_equivalence(pairs, atol=1e-9):
    """alpha=0 语义臂应与 FBE 数值等价；否则有未声明的实现差异。"""
    fields = ("reached", "path_len", "n_decisions", "spl", "soft_spl",
              "total_regret_m", "mean_regret_m")
    bad = {}
    for key in fields:
        n = 0
        max_abs = 0.0
        for a, b in pairs:
            va, vb = _number(a, key), _number(b, key)
            if np.isnan(va) and np.isnan(vb):
                continue
            if not (np.isfinite(va) and np.isfinite(vb)):
                n += 1
                continue
            delta = abs(va - vb)
            max_abs = max(max_abs, delta)
            if delta > atol:
                n += 1
        if n:
            bad[key] = {"n_mismatch": n, "max_abs": max_abs}
    return {"ok": not bad, "atol": atol, "mismatches": bad}


def _load_checked(out_dir, tag):
    rows, metas, files = load_shards(out_dir, tag)
    errors = validate_shards(tag, metas, files)
    h = health(rows)
    if not h.get("ok", False):
        errors.append("执行体健康闸门未通过: %s" % h.get("checks", h.get("why")))
    return rows, metas, files, h, errors


def _cross_batch_errors(base_meta, treatment_meta, null_meta=None):
    """两臂除策略/alpha 外必须来自完全相同的实验契约。"""
    errors = []
    if not base_meta or not treatment_meta:
        return ["缺 meta，无法核对跨臂实验契约"]
    b, t = base_meta[0], treatment_meta[0]
    shared = ("semantics", "holdout_only", "policy_schema", "executor_name",
              "executor_version", "semantic_range_m", "semantic_prior_sha256",
              "n_per_scene", "seed", "n_shards", "hm3d_split")
    for k in shared:
        if b.get(k) != t.get(k):
            errors.append("跨臂 meta.%s 不同: baseline=%r treatment=%r"
                          % (k, b.get(k), t.get(k)))
    if b.get("selection") != "nearest_to_agent":
        errors.append("baseline selection 不是 nearest_to_agent: %r"
                      % b.get("selection"))
    if t.get("selection") not in ("semantic", "semantic_v3"):
        errors.append("treatment selection 不是 semantic/semantic_v3: %r" % t.get("selection"))
    if t.get("semantic_alpha") not in (None, 1, 1.0):
        errors.append("treatment alpha 不是冻结默认 1: %r"
                      % t.get("semantic_alpha"))
    if null_meta:
        n = null_meta[0]
        for k in shared:
            if b.get(k) != n.get(k):
                errors.append("alpha=0 跨臂 meta.%s 不同: baseline=%r null=%r"
                              % (k, b.get(k), n.get(k)))
        if n.get("selection") not in ("semantic", "semantic_v3") or float(n.get("semantic_alpha", -1)) != 0.0:
            errors.append("alpha=0 对照契约错误: selection=%r alpha=%r"
                          % (n.get("selection"), n.get("semantic_alpha")))
    return errors


def main():
    ap = argparse.ArgumentParser(description="W4 语义 π vs FBE：配对、处理强度、建筑级统计")
    default_out = os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")),
        "stage_a")
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--baseline", default="_d8v2_fbe")
    ap.add_argument("--treatment", default="_d8v2_sem")
    ap.add_argument("--null", default="_d8v2_sem_a0",
                    help="semantic alpha=0 阴性实现对照；空字符串可关闭")
    ap.add_argument("--min-nontrivial-decision-rate", type=float, default=0.10,
                    help="防通道饿死的工程闸门，不是科学效应门限")
    ap.add_argument("--min-changed-decision-rate", type=float, default=0.01,
                    help="attempted_change_rate 下限（changed + gated）；"
                         "T3 起改为判读'处理是否发生'而非'处理是否留下'")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    br, bm, _, bh, errors = _load_checked(a.out, a.baseline)
    tr, tm, _, th, te = _load_checked(a.out, a.treatment)
    errors += te
    errors += validate_pairing(br, tr)
    pairs = _paired_rows(br, tr) if not validate_pairing(br, tr) else []

    act = activation(tr)
    if not np.isfinite(act["nontrivial_decision_rate"]):
        errors.append("缺少语义处理强度 telemetry；须用新代码重跑，不能猜")
    elif act["nontrivial_decision_rate"] < a.min_nontrivial_decision_rate:
        errors.append("语义通道仍疑似饿死: nontrivial_decision_rate=%.3f < %.3f"
                      % (act["nontrivial_decision_rate"],
                         a.min_nontrivial_decision_rate))
    # T3: 门控型策略的 changed 会被门控压制，用 attempted_change_rate 判读
    # "处理是否发生，而不是处理是否留下"。attempted = changed + gated。
    if np.isfinite(act["attempted_change_rate"]) \
            and act["attempted_change_rate"] < a.min_changed_decision_rate:
        errors.append("语义几乎没改变选择: attempted_change_rate=%.3f < %.3f "
                      "(changed=%.3f + gated=%.3f)"
                      % (act["attempted_change_rate"],
                         a.min_changed_decision_rate,
                         act["changed_vs_fbe_decision_rate"],
                         act["gating_applied_decision_rate"]))

    null_report = None
    if a.null:
        nr, nm, _, _, ne = _load_checked(a.out, a.null)
        errors += ne
        errors += _cross_batch_errors(bm, tm, nm)
        errors += validate_pairing(br, nr)
        if not validate_pairing(br, nr):
            null_report = null_equivalence(_paired_rows(br, nr))
            if not null_report["ok"]:
                errors.append("alpha=0 未精确复现 FBE: %s"
                              % null_report["mismatches"])
    else:
        errors += _cross_batch_errors(bm, tm)

    effects = [paired_effect(pairs, k, high) for k, high in PRIMARY_FIELDS] \
        if pairs else []
    report = {
        "baseline": a.baseline, "treatment": a.treatment, "null": a.null,
        "n_pairs": len(pairs),
        "health": {"baseline": bh, "treatment": th},
        "activation": act,
        "null_equivalence": null_report,
        "effects": effects,
        "engineering_gates_ok": not errors,
        "gate_errors": errors,
        "note": ("工程闸门只判数据/处理是否有效；策略效果不在此硬设 pass 阈值。"
                 "效应以建筑为独立单位。"),
    }

    print("=" * 76)
    print("W4 · 语义 π vs FBE（正数 = 语义 π 更好）")
    print("=" * 76)
    print("pairs=%d | semantic decisions=%d | nontrivial=%.1f%% | attempted_change=%.1f%% (changed=%.1f%% + gated=%.1f%%)"
          % (len(pairs), act["n_semantic_decisions"],
             100 * act["nontrivial_decision_rate"],
             100 * act["attempted_change_rate"],
             100 * act["changed_vs_fbe_decision_rate"],
             100 * act["gating_applied_decision_rate"]))
    if null_report is not None:
        print("alpha=0 对照: %s" % ("PASS（精确复现 FBE）"
                                     if null_report["ok"] else "FAIL"))
    print("-" * 76)
    for e in effects:
        lo, hi = e["building_bootstrap_95ci"]
        val = e["building_mean_improvement"]
        if e["metric"] == "reached":
            val, lo, hi = 100 * val, 100 * lo, 100 * hi
            unit = " pt"
        else:
            unit = ""
        print("%-16s building Δ=%+.4f%s  95%%CI [%+.4f, %+.4f]  p=%s"
              % (e["metric"], val, unit, lo, hi,
                 ("%.3g" % e["building_wilcoxon_p_two_sided"])
                 if np.isfinite(e["building_wilcoxon_p_two_sided"]) else "n/a"))
    print("-" * 76)
    if errors:
        for e in errors:
            print("[FAIL] %s" % e)
    else:
        print("[PASS] 数据配对、分片、执行体健康、处理强度与 alpha=0 对照均通过")
        print("       上面的效应方向是科学结果，不由本脚本替 PI 设结论门限。")

    p = a.json_out or os.path.join(a.out, "w4_policy_compare.json")
    with open(p, "w") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    print("saved: %s" % p)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
