#!/usr/bin/env python3
"""W4 追加诊断：语义每改变一次选择，付出多少几何代价、买回多少 oracle 收益。

**只读**：不重跑实验、不改任何模块。全部数字从 `census_semantic_regret_d8v2_sem_*`
的 `decision_regrets[].candidates[]` 算出来。

为什么要这个脚本（2026-07-31 交付审查结论）:

  `w4_diagnosis.md` 写"约 80% 的情况下 semantic 选的 geometric cost 更低"。
  这在定义上不可能 —— FBE 就是 `argmin(partial_cost)`（`reference_body.py:626-628`），
  语义臂改变选择时几何成本**必然 ≥** FBE。`w4_diagnosis.json` 自己的
  `first_divergence.cost_penalty_rate = 1.0` 才是对的；那 80% 来自把
  **FBE 轨迹的第 k 次决策**和**语义轨迹的第 k 次决策**对齐比较 —— 两条轨迹一旦分叉，
  第 k 次决策发生在不同位置、面对不同候选集，比较无意义。

  正确的比较**只在语义臂自己的候选表内部**做：同一次决策、同一个候选集，
  FBE 反事实 = `argmin(partial_cost_m)`。本脚本就做这件事，并额外回答
  v3 真正需要的问题：**付这个代价换回了什么？**

三个产出:

  1. penalty 分布      —— 改变一次要多走多少米（几何门控阈值的实测依据，不是拍脑袋的 2 m）
  2. oracle 净收益曲线 —— 若把门控设在 τ，净 oracle 代价是降还是升
  3. 修正版 first_divergence —— 每条 episode 第一次分歧的正确还原

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \
      python -m tools.stage_a.w4_cost_penalty \
      --stage-a-dir "$STAGE_A_DIR" \
      --out-dir "$NAVFORGE_WORK/w4_penalty_2026-07-31"

退出码 0 = 正常；1 = 找不到语义臂分片；
2 = **发现 penalty < 0**（那意味着 telemetry 或 FBE 反事实有 bug，必须先查）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from .census_merge import load_shards


# 语义决策的 rule 取值（v2 = "semantic"，v3 = "semantic_v3"）
SEMANTIC_RULES = ("semantic", "semantic_v3")

# 几何门控候选阈值（米）。inf = 不门控 = 当前 v2 行为。
TAU_M = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
# 相对阈值（chosen_cost / fbe_cost）。1.0 = 只允许平局改写。
TAU_RATIO = [1.02, 1.05, 1.10, 1.25, 1.50, 2.00, float("inf")]


def _f(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _building(row):
    return str(row.get("scene", "")).split("#")[0]


def iter_changed_decisions(rows):
    """遍历语义臂里**每一次改变了 FBE 选择**的决策，在同一候选集内做反事实。

    只用 `n_candidates_recorded == n_candidates` 的决策做主结论：
    `decision_regrets` 把候选截断在 64 个（`reference_body.py` 的 max_candidates），
    截断后重算的 argmin 可能不是执行体当时看到的 argmin。截断过的决策单独计数。
    """
    stats = {"n_semantic_decisions": 0, "n_changed_recorded": 0,
             "n_truncated_skipped": 0, "n_flag_mismatch": 0,
             "n_usable": 0, "n_negative_penalty": 0}
    for ei, r in enumerate(rows):
        for di, d in enumerate(r.get("decision_regrets", [])):
            # v3 起 rule 变为 "semantic_v3"；两者都要收，否则在 v3 产物上静默返回空
            if d.get("rule") not in SEMANTIC_RULES:
                continue
            stats["n_semantic_decisions"] += 1
            flag = bool(d.get("semantic_changed_vs_fbe", False))
            if flag:
                stats["n_changed_recorded"] += 1
            cands = d.get("candidates") or []
            if len(cands) < 2:
                continue
            if int(d.get("n_candidates_recorded", len(cands))) != int(
                    d.get("n_candidates", len(cands))):
                if flag:
                    stats["n_truncated_skipped"] += 1
                continue

            pc = np.array([_f(c.get("partial_cost_m")) for c in cands], dtype=float)
            oc = np.array([_f(c.get("oracle_cost_m")) for c in cands], dtype=float)
            ok = np.isfinite(pc)
            if ok.sum() < 2:
                continue
            j = int(d.get("chosen_index", -1))
            if not (0 <= j < len(cands)) or not np.isfinite(pc[j]):
                continue
            fbe = int(np.flatnonzero(ok)[np.argmin(pc[ok])])

            recomputed_changed = (j != fbe) and (pc[j] > pc[fbe] + 1e-9)
            if recomputed_changed != flag:
                stats["n_flag_mismatch"] += 1
            if not recomputed_changed:
                continue

            stats["n_usable"] += 1
            penalty = float(pc[j] - pc[fbe])
            if penalty < -1e-9:
                stats["n_negative_penalty"] += 1
            # oracle 侧：正数 = 语义这次绕路**确实更划算**（全图后见之明）
            gain = (float(oc[fbe] - oc[j])
                    if (np.isfinite(oc[j]) and np.isfinite(oc[fbe]))
                    else float("nan"))
            yield {
                "episode_idx": ei,
                "scene": r.get("scene", ""), "building": _building(r),
                "category": r.get("category", ""),
                "episode_reached": int(bool(r.get("reached"))),
                "episode_n_stuck_events": _f(r.get("n_stuck_events"), 0.0),
                "decision_ordinal": di, "step": d.get("step"),
                "n_candidates": len(cands),
                "chosen_index": j, "fbe_index": fbe,
                "chosen_partial_cost_m": float(pc[j]),
                "fbe_partial_cost_m": float(pc[fbe]),
                "penalty_m": penalty,
                "penalty_ratio": (float(pc[j] / pc[fbe])
                                  if pc[fbe] > 1e-9 else float("nan")),
                "chosen_oracle_cost_m": float(oc[j]) if np.isfinite(oc[j]) else "",
                "fbe_oracle_cost_m": float(oc[fbe]) if np.isfinite(oc[fbe]) else "",
                "oracle_gain_m": gain,
                "chosen_multiplier": _f(cands[j].get("semantic_multiplier"), 1.0),
                "fbe_multiplier": _f(cands[fbe].get("semantic_multiplier"), 1.0),
                "chosen_lift": _f(cands[j].get("semantic_lift"), 1.0),
                "chosen_n_near": _f(cands[j].get("semantic_n_near"), 0.0),
                "n_seen_semantic_objects": _f(
                    d.get("n_seen_semantic_objects"), 0.0),
                "regret_m_of_this_decision": _f(d.get("regret_m")),
            }, stats


def q(a, ps=(5, 25, 50, 75, 90, 95, 99)):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    out = {("p%g" % p): float(np.percentile(a, p)) for p in ps}
    out.update({"n": int(a.size), "mean": float(a.mean()),
                "min": float(a.min()), "max": float(a.max())})
    return out


def gate_curve(recs, key, taus, label):
    """若把门控设在 τ：被保留的改变有多少、它们的净 oracle 收益是多少。

    读法：`net_oracle_gain_m_sum` 为正 = 这一档的改变**总体是赚的**；
    为负 = 这一档的改变总体在亏，应当被门控掉。
    """
    pen = np.array([r[key] for r in recs], dtype=float)
    gain = np.array([_f(r["oracle_gain_m"]) for r in recs], dtype=float)
    rows = []
    for t in taus:
        m = np.isfinite(pen) & (pen <= t)
        g = gain[m & np.isfinite(gain)]
        rows.append({
            "tau": (None if np.isinf(t) else float(t)),
            "label": label,
            "n_changes_kept": int(m.sum()),
            "frac_changes_kept": float(m.mean()) if pen.size else float("nan"),
            "mean_oracle_gain_m": float(g.mean()) if g.size else float("nan"),
            "median_oracle_gain_m": float(np.median(g)) if g.size else float("nan"),
            "net_oracle_gain_m_sum": float(g.sum()) if g.size else float("nan"),
            "frac_gain_positive": float((g > 0).mean()) if g.size else float("nan"),
        })
    return rows


def bucket_curve(recs, edges):
    """按 penalty 分箱，看每一档改变的 oracle 收益 —— 门控阈值直接从这里读。"""
    pen = np.array([r["penalty_m"] for r in recs], dtype=float)
    gain = np.array([_f(r["oracle_gain_m"]) for r in recs], dtype=float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.isfinite(pen) & (pen >= lo) & (pen < hi)
        g = gain[m & np.isfinite(gain)]
        out.append({
            "penalty_range_m": [lo, (None if np.isinf(hi) else hi)],
            "n": int(m.sum()),
            "mean_oracle_gain_m": float(g.mean()) if g.size else float("nan"),
            "frac_gain_positive": float((g > 0).mean()) if g.size else float("nan"),
            "sum_oracle_gain_m": float(g.sum()) if g.size else float("nan"),
        })
    return out


def first_divergence(recs):
    """每条 episode 的**第一次**分歧（修正版：同一决策内比较）。"""
    first = {}
    for r in recs:
        ek = r["episode_idx"]
        if ek not in first or r["decision_ordinal"] < first[ek]["decision_ordinal"]:
            first[ek] = r
    v = list(first.values())
    pen = np.array([x["penalty_m"] for x in v], dtype=float)
    gain = np.array([_f(x["oracle_gain_m"]) for x in v], dtype=float)
    seen = np.array([x["n_seen_semantic_objects"] for x in v], dtype=float)
    return {
        "n_episodes_with_divergence": len(v),
        "cost_penalty_rate": float((pen > 1e-9).mean()) if pen.size else float("nan"),
        "note": ("cost_penalty_rate 必须是 1.0 —— FBE 就是 argmin(partial_cost)，"
                 "语义改变选择时不可能更便宜。若不是 1.0，说明 telemetry 有问题。"),
        "penalty_m": q(pen),
        "oracle_gain_m": q(gain),
        "frac_first_divergence_pays_off": (float((gain[np.isfinite(gain)] > 0).mean())
                                           if np.isfinite(gain).any() else float("nan")),
        "n_seen_semantic_objects_at_divergence": q(seen, ps=(25, 50, 75, 90)),
        "samples": v[:10],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_out = os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")),
        "stage_a")
    ap.add_argument("--stage-a-dir", default=default_out)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--treatment", default="_d8v2_sem")
    ap.add_argument("--dump-csv", action="store_true", default=True,
                    help="导出全部 changed 决策明细（约几千行，几百 KB）")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rows, metas, files = load_shards(a.stage_a_dir, a.treatment)
    if not rows:
        print("[FAIL] 找不到 census_semantic_regret%s*.json（目录 %s）"
              % (a.treatment, a.stage_a_dir))
        return 1
    print("[载入] tag=%s  episodes=%d  分片=%d" % (a.treatment, len(rows), len(files)))

    recs, stats = [], None
    for rec, st in iter_changed_decisions(rows):
        recs.append(rec)
        stats = st
    stats = stats or {}
    if not recs:
        print("[FAIL] 没有可用的 changed 决策")
        return 1

    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
    report = {
        "treatment_tag": a.treatment,
        "meta": metas[0] if metas else None,
        "counters": stats,
        "penalty_m": q([r["penalty_m"] for r in recs]),
        "penalty_ratio": q([r["penalty_ratio"] for r in recs]),
        "oracle_gain_m": q([_f(r["oracle_gain_m"]) for r in recs]),
        "frac_changes_that_pay_off": float(np.mean(
            [_f(r["oracle_gain_m"]) > 0 for r in recs
             if np.isfinite(_f(r["oracle_gain_m"]))])),
        "penalty_buckets": bucket_curve(recs, edges),
        "gate_curve_absolute_m": gate_curve(recs, "penalty_m", TAU_M, "penalty_m<=tau"),
        "gate_curve_ratio": gate_curve(recs, "penalty_ratio", TAU_RATIO,
                                       "chosen/fbe<=tau"),
        "first_divergence_corrected": first_divergence(recs),
    }

    # 与 episode 结局的关联：灾难 episode 的分歧长什么样
    bad = [r for r in recs if r["episode_n_stuck_events"] > 10]
    report["changes_inside_stuck_gt10_episodes"] = {
        "n_changes": len(bad),
        "penalty_m": q([r["penalty_m"] for r in bad]),
        "n_seen_semantic_objects": q([r["n_seen_semantic_objects"] for r in bad],
                                     ps=(25, 50, 75)),
    }

    p = os.path.join(a.out_dir, "w4_cost_penalty.json")
    with open(p, "w") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)

    if a.dump_csv:
        cp = os.path.join(a.out_dir, "w4_changed_decisions.csv")
        cols = list(recs[0].keys())
        with open(cp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in recs:
                w.writerow(r)
        print("saved: %s (%d 行)" % (cp, len(recs)))

    # ---------------- 人读版 ----------------
    print("=" * 76)
    print("W4 · 语义改变选择的几何代价与 oracle 收益")
    print("=" * 76)
    print("语义决策 %d | telemetry 标记 changed %d | 截断跳过 %d | 标记不一致 %d | 可用 %d"
          % (stats.get("n_semantic_decisions", 0), stats.get("n_changed_recorded", 0),
             stats.get("n_truncated_skipped", 0), stats.get("n_flag_mismatch", 0),
             stats.get("n_usable", 0)))
    pm = report["penalty_m"]
    print("-" * 76)
    print("几何代价 penalty_m（chosen − FBE 的部分图路径代价）：")
    print("  p25=%.2f  p50=%.2f  p75=%.2f  p90=%.2f  p99=%.2f  max=%.2f  mean=%.2f"
          % (pm["p25"], pm["p50"], pm["p75"], pm["p90"], pm["p99"], pm["max"],
             pm["mean"]))
    print("  负 penalty 计数 = %d（必须为 0）" % stats.get("n_negative_penalty", 0))
    og = report["oracle_gain_m"]
    print("oracle 收益 oracle_gain_m（正数 = 这次绕路后见之明确实更划算）：")
    print("  p25=%.2f  p50=%.2f  p75=%.2f  mean=%.2f  | 赚的比例=%.1f%%"
          % (og["p25"], og["p50"], og["p75"], og["mean"],
             100 * report["frac_changes_that_pay_off"]))
    print("-" * 76)
    print("按 penalty 分箱（v3 几何门控的阈值直接从这里读）：")
    print("  %-16s %8s %14s %12s %14s" % ("penalty 区间(m)", "n", "平均oracle收益",
                                          "赚的比例", "净收益合计(m)"))
    for b in report["penalty_buckets"]:
        lo, hi = b["penalty_range_m"]
        rng = "[%.2f, %s)" % (lo, "inf" if hi is None else "%.2f" % hi)
        print("  %-16s %8d %+14.3f %11.1f%% %+14.1f"
              % (rng, b["n"], b["mean_oracle_gain_m"],
                 100 * b["frac_gain_positive"], b["sum_oracle_gain_m"]))
    print("-" * 76)
    print("门控曲线（保留 penalty<=τ 的改变）：")
    print("  %6s %10s %10s %14s %14s" % ("τ(m)", "保留数", "保留占比",
                                         "平均oracle收益", "净收益合计"))
    for g in report["gate_curve_absolute_m"]:
        t = "inf" if g["tau"] is None else "%.2f" % g["tau"]
        print("  %6s %10d %9.1f%% %+14.3f %+14.1f"
              % (t, g["n_changes_kept"], 100 * g["frac_changes_kept"],
                 g["mean_oracle_gain_m"], g["net_oracle_gain_m_sum"]))
    fd = report["first_divergence_corrected"]
    print("-" * 76)
    print("修正版 first_divergence：episode 数=%d  cost_penalty_rate=%.3f（应为 1.000）"
          % (fd["n_episodes_with_divergence"], fd["cost_penalty_rate"]))
    print("  首次分歧 penalty 中位=%.2f m；后见之明赚的比例=%.1f%%；"
          "分歧时已见物体中位=%.0f"
          % (fd["penalty_m"].get("p50", float("nan")),
             100 * fd["frac_first_divergence_pays_off"],
             fd["n_seen_semantic_objects_at_divergence"].get("p50", float("nan"))))
    print("=" * 76)
    print("saved: %s" % p)

    if stats.get("n_negative_penalty", 0):
        print("[FAIL] 出现 penalty < 0 —— FBE 反事实或 telemetry 有 bug，先查再用。")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
