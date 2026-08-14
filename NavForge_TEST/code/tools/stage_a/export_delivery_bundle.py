#!/usr/bin/env python3
"""把 W4 / W3 的大产物压成一个可传输的小 bundle（交付卡第 3、6 项 + 附加诊断）。

**只读**：不重跑实验、不改任何模块、不写回 `$NAVFORGE_OUT`（除非你显式指定）。
所有数字都从落盘产物里算，算法与 `policy_compare.py` 同源（直接 import 它的
`PRIMARY_FIELDS` 与 `census_merge.load_shards`），所以不会和闸门口径漂移。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \
      python -m tools.stage_a.export_delivery_bundle \
      --out-dir "$NAVFORGE_WORK/delivery_2026-07-31"

产物（全部小文件，合计通常 < 15 MB）:

    w4_episodes.csv                每条 episode × 每个臂一行（交付卡第 6 项）
    w4_building_effects.csv        建筑 × 指标 的配对改善量（可自行重做 bootstrap）
    w4_semantic_heterogeneity.json 语义乘数在**候选之间**是否异质（解释 1.78%）
    w4_worst20.csv                 卡停最多的 20 条 episode + 完整身份（供定向重跑）
    w3_rollout_summary.json        W3-a/W3-b rollout 的汇总数字（交付卡第 3 项）
    BUNDLE_MANIFEST.json           来源、行数、meta、分片清单

退出码 0 = 全部导出成功；1 = 有输入缺失（已导出的部分仍然有效，看 manifest）。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .census_merge import episode_key, health, load_shards, validate_pairing
from .policy_compare import PRIMARY_FIELDS


# 语义决策的 rule 取值（v2 = "semantic"，v3 = "semantic_v3"）
SEMANTIC_RULES = ("semantic", "semantic_v3")

# 交付卡第 6 项要求的列。分成几组只是为了可读，落盘时是一张平表。
ID_COLS = ["tag", "arm", "scene", "building", "floor", "category",
           "n_instances_of_cat", "start_x", "start_z", "goal_x", "goal_z"]
OUTCOME_COLS = ["reached", "spl", "soft_spl", "path_ratio", "path_len",
                "geodesic_d0", "progress_ratio"]
# ⚠ `n_decisions` 是 len(decision_regrets)（候选>=2 且>=2 个候选有有限 oracle 代价
#   的**筛后**决策数）；`n_frontier_decisions` 才是真实总数。两个都要，别只看前者。
DECISION_COLS = ["n_decisions", "n_frontier_decisions", "n_replans",
                 "goal_ever_seen", "goal_seen_step", "n_steps"]
HEALTH_COLS = ["n_stuck_events", "stuck", "wasted_steps", "wasted_rate",
               "backtrack_steps", "backtrack_rate",
               "budget_exhausted", "exhausted_frontiers", "known_free_m2"]
REGRET_COLS = ["total_regret_m", "mean_regret_m", "max_regret_m",
               "frac_suboptimal", "frac_suboptimal_consequential",
               "n_consequential", "mean_spread_m"]
SEMANTIC_COLS = ["n_semantic_decisions", "n_semantic_candidates",
                 "n_semantic_nontrivial_candidates",
                 "n_semantic_nontrivial_decisions",
                 "n_semantic_changed_decisions",
                 "semantic_nontrivial_candidate_rate",
                 "semantic_nontrivial_decision_rate",
                 "semantic_changed_decision_rate"]
EPISODE_COLS = (ID_COLS + OUTCOME_COLS + DECISION_COLS
                + HEALTH_COLS + REGRET_COLS + SEMANTIC_COLS)

# 建筑级改善量要导的指标 = policy_compare 的主指标 + 两个尾部量。
# 后两个不在 PRIMARY_FIELDS 里，但正是 max stuck=108 这类问题的落点。
EXTRA_FIELDS = (("n_frontier_decisions", False), ("n_stuck_events", False))


def _f(v, default=float("nan")):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x


def _vec2(row, name):
    v = row.get(name) or []
    try:
        return float(v[0]), float(v[2] if len(v) > 2 else v[1])
    except (IndexError, TypeError, ValueError):
        return float("nan"), float("nan")


def _building(row):
    return str(row.get("scene", "")).split("#")[0]


def _floor(row):
    s = str(row.get("scene", ""))
    return s.split("#", 1)[1] if "#" in s else ""


def episode_row(row, tag, arm):
    sx, sz = _vec2(row, "start")
    gx, gz = _vec2(row, "goal")
    out = {
        "tag": tag, "arm": arm,
        "scene": row.get("scene", ""), "building": _building(row),
        "floor": _floor(row), "category": row.get("category", ""),
        "n_instances_of_cat": row.get("n_instances_of_cat", ""),
        "start_x": sx, "start_z": sz, "goal_x": gx, "goal_z": gz,
        "known_free_m2": (row.get("map") or {}).get("known_free_m2", ""),
    }
    for k in (OUTCOME_COLS + DECISION_COLS + HEALTH_COLS
              + REGRET_COLS + SEMANTIC_COLS):
        if k in out:
            continue
        v = row.get(k)
        if isinstance(v, bool):
            v = int(v)
        out[k] = "" if v is None else v
    return out


# ---------------------------------------------------------------------------
# 第 6 项：per-episode 表
# ---------------------------------------------------------------------------
def export_episodes(out_dir, arms, manifest):
    path = os.path.join(out_dir, "w4_episodes.csv")
    n = 0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EPISODE_COLS, extrasaction="ignore")
        w.writeheader()
        for arm, (tag, rows, _metas, _files) in arms.items():
            for r in rows:
                w.writerow(episode_row(r, tag, arm))
                n += 1
    manifest["w4_episodes.csv"] = {"n_rows": n, "columns": EPISODE_COLS}
    print("[OK] w4_episodes.csv  rows=%d  cols=%d" % (n, len(EPISODE_COLS)))
    return path


# ---------------------------------------------------------------------------
# 建筑级配对改善量（正数 = treatment 更好，与 policy_compare 同一符号约定）
# ---------------------------------------------------------------------------
def export_building_effects(out_dir, base_rows, treat_rows, manifest):
    pair_err = validate_pairing(base_rows, treat_rows)
    ga, gb = defaultdict(list), defaultdict(list)
    for r in base_rows:
        ga[episode_key(r)].append(r)
    for r in treat_rows:
        gb[episode_key(r)].append(r)

    per_building = defaultdict(lambda: defaultdict(list))
    n_pairs = 0
    for k in sorted(ga, key=repr):
        for ra, rb in zip(ga[k], gb.get(k, [])):
            n_pairs += 1
            b = _building(ra)
            for key, higher_better in tuple(PRIMARY_FIELDS) + EXTRA_FIELDS:
                va = float(bool(ra.get(key))) if key == "reached" else _f(ra.get(key))
                vb = float(bool(rb.get(key))) if key == "reached" else _f(rb.get(key))
                if not (np.isfinite(va) and np.isfinite(vb)):
                    continue
                per_building[b][key].append(
                    (vb - va) if higher_better else (va - vb))

    metrics = [k for k, _ in tuple(PRIMARY_FIELDS) + EXTRA_FIELDS]
    path = os.path.join(out_dir, "w4_building_effects.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["building", "n_pairs"]
                   + ["mean_improvement__" + m for m in metrics])
        for b in sorted(per_building):
            d = per_building[b]
            n_b = max((len(v) for v in d.values()), default=0)
            w.writerow([b, n_b]
                       + [("%.10g" % float(np.mean(d[m]))) if d.get(m) else ""
                          for m in metrics])
    manifest["w4_building_effects.csv"] = {
        "n_buildings": len(per_building), "n_pairs": n_pairs,
        "metrics": metrics,
        "sign_convention": "正数 = treatment 更好（与 policy_compare 一致）",
        "pairing_errors": pair_err,
    }
    if pair_err:
        print("[WARN] 配对不完全一致：%s" % pair_err[:2])
    print("[OK] w4_building_effects.csv  buildings=%d  pairs=%d"
          % (len(per_building), n_pairs))
    return path


# ---------------------------------------------------------------------------
# 解释 1.78%：语义乘数在**同一次决策的候选之间**是否异质
#   activation 量的是"multiplier != 1 的候选占比"，但能否翻转 argmin 取决于
#   候选**之间**是否不同。齐次缩放不改变排序 —— 这两件事必须分开量。
# ---------------------------------------------------------------------------
def export_heterogeneity(out_dir, sem_rows, manifest):
    spreads, n_distinct, n_cands, changed, nontrivial = [], [], [], [], []
    lifts, n_near, seen_objs = [], [], []
    cross = Counter()
    n_dec = 0
    for r in sem_rows:
        for d in r.get("decision_regrets", []):
            # v3 起 rule 变为 "semantic_v3"；两者都要收
            if d.get("rule") not in SEMANTIC_RULES:
                continue
            cands = d.get("candidates") or []
            if len(cands) < 2:
                continue
            m = np.array([_f(c.get("semantic_multiplier"), 1.0) for c in cands],
                         dtype=float)
            m = m[np.isfinite(m) & (m > 0)]
            if m.size < 2:
                continue
            n_dec += 1
            spreads.append(float(m.max() / m.min()))
            n_distinct.append(int(len(np.unique(np.round(m, 9)))))
            n_cands.append(int(len(cands)))
            ch = bool(d.get("semantic_changed_vs_fbe", False))
            nt = int(d.get("semantic_nontrivial_candidates", 0)) > 0
            changed.append(ch)
            nontrivial.append(nt)
            cross[("homogeneous" if len(np.unique(np.round(m, 9))) == 1
                   else "heterogeneous",
                   "changed" if ch else "unchanged")] += 1
            for c in cands:
                lifts.append(_f(c.get("semantic_lift"), 1.0))
                n_near.append(_f(c.get("semantic_n_near"), 0.0))
            seen_objs.append(_f(d.get("n_seen_semantic_objects"), 0.0))

    def q(a, ps=(50, 90, 99)):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {}
        return {("p%d" % p): float(np.percentile(a, p)) for p in ps} | {
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}

    hom = sum(1 for x in n_distinct if x == 1)
    report = {
        "n_scored_semantic_decisions": n_dec,
        "homogeneous_decision_rate": (float(hom) / n_dec) if n_dec else float("nan"),
        "note": ("homogeneous = 该次决策所有候选拿到同一个 multiplier ⇒ 齐次缩放 ⇒ "
                 "排序不可能改变。这是 activation 的 nontrivial_rate 量不到的东西。"),
        "multiplier_spread_max_over_min": q(spreads),
        "n_distinct_multipliers_per_decision": q(n_distinct, ps=(50, 90, 99)),
        "n_candidates_per_decision": q(n_cands, ps=(50, 90, 99)),
        "semantic_lift_per_candidate": q(lifts),
        "n_near_per_candidate": q(n_near),
        "n_seen_semantic_objects_per_decision": q(seen_objs),
        "changed_rate_overall": (float(sum(changed)) / n_dec) if n_dec else float("nan"),
        "changed_rate_given_heterogeneous": (
            float(sum(1 for c, x in zip(changed, n_distinct) if c and x > 1))
            / max(sum(1 for x in n_distinct if x > 1), 1)),
        "crosstab_homogeneity_x_changed": {"%s|%s" % k: v for k, v in
                                           sorted(cross.items())},
    }
    path = os.path.join(out_dir, "w4_semantic_heterogeneity.json")
    with open(path, "w") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    manifest["w4_semantic_heterogeneity.json"] = {
        "n_scored_semantic_decisions": n_dec}
    print("[OK] w4_semantic_heterogeneity.json  decisions=%d  齐次占比=%.1f%%"
          % (n_dec, 100 * report["homogeneous_decision_rate"])
          if n_dec else "[OK] w4_semantic_heterogeneity.json  (无语义决策)")
    return path


# ---------------------------------------------------------------------------
# worst-20：卡停最多的 episode + 完整身份（定向重跑用，不含轨迹）
# ---------------------------------------------------------------------------
def export_worst20(out_dir, arms, manifest, n_worst=20):
    sem = arms.get("treatment")
    if not sem:
        return None
    tag, rows, _, _ = sem
    base = {episode_key(r): r for r in (arms["baseline"][1] if "baseline" in arms else [])}
    ranked = sorted(rows, key=lambda r: (-_f(r.get("n_stuck_events"), 0),
                                         -_f(r.get("n_frontier_decisions"), 0)))
    cols = ["rank", "scene", "category", "start_x", "start_z", "goal_x", "goal_z",
            "sem_n_stuck_events", "sem_n_frontier_decisions", "sem_n_decisions",
            "sem_reached", "sem_spl", "sem_path_len", "sem_total_regret_m",
            "sem_n_semantic_changed_decisions",
            "fbe_n_stuck_events", "fbe_reached", "fbe_spl", "fbe_path_len"]
    path = os.path.join(out_dir, "w4_worst20.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(ranked[:n_worst], 1):
            b = base.get(episode_key(r), {})
            sx, sz = _vec2(r, "start")
            gx, gz = _vec2(r, "goal")
            w.writerow([i, r.get("scene", ""), r.get("category", ""),
                        sx, sz, gx, gz,
                        r.get("n_stuck_events"), r.get("n_frontier_decisions"),
                        r.get("n_decisions"), int(bool(r.get("reached"))),
                        r.get("spl"), r.get("path_len"), r.get("total_regret_m"),
                        r.get("n_semantic_changed_decisions"),
                        b.get("n_stuck_events", ""),
                        int(bool(b.get("reached"))) if b else "",
                        b.get("spl", ""), b.get("path_len", "")])
    manifest["w4_worst20.csv"] = {"tag": tag, "n": min(n_worst, len(ranked)),
                                  "ranked_by": "n_stuck_events desc"}
    print("[OK] w4_worst20.csv  n=%d" % min(n_worst, len(ranked)))
    return path


# ---------------------------------------------------------------------------
# 第 3 项：W3 rollout 汇总数字（不搬 192 MB 原文件）
# ---------------------------------------------------------------------------
def summarize_rollout(path):
    with open(path, "r") as fh:
        d = json.load(fh)
    rows = d.get("rows") or []
    if not rows:
        return {"file": os.path.basename(path), "error": "no rows"}

    def col(k):
        return np.array([_f(r.get(k)) for r in rows], dtype=float)

    nd = col("n_decisions")
    if not np.nansum(nd):
        nd = col("n_frontier_decisions")
    adv = col("path_len") / np.maximum(nd, 1.0)
    st = col("n_stuck_events")
    reached = np.array([float(bool(r.get("reached"))) for r in rows])
    h = health(rows)
    # 池化的**决策级** regret —— 周志 §30.6 / §28.4 用来跨世界对照的就是这个量，
    # 与下面 episode 级的 `mean_regret_m` 中位数不是一回事，别混用。
    pooled = np.array([_f(x.get("regret_m"))
                       for r in rows for x in (r.get("decision_regrets") or [])],
                      dtype=float)
    pooled = pooled[np.isfinite(pooled)]
    return {
        "file": os.path.basename(path),
        "size_bytes": os.path.getsize(path),
        "meta": d.get("meta"),
        "n_episodes": len(rows), "n_houses": d.get("n_houses"),
        "found_rate": float(reached.mean()),
        "n_decisions_total": float(np.nansum(nd)),
        "n_decisions_median": float(np.nanmedian(nd)),
        "n_decisions_p99": float(np.nanpercentile(nd, 99)),
        "advance_m_per_decision_median": float(np.nanmedian(adv)),
        "stuck_p99": float(np.nanpercentile(st, 99)),
        "stuck_max": float(np.nanmax(st)),
        "path_ratio_median": float(np.nanmedian(col("path_ratio"))),
        "spl_median": float(np.nanmedian(col("spl"))),
        # ↓ 决策级（池化所有决策）—— 跨世界对照请用这两个
        "decision_regret_m_median": (float(np.median(pooled))
                                     if pooled.size else float("nan")),
        "decision_frac_suboptimal": (float(np.mean(pooled > 1e-6))
                                     if pooled.size else float("nan")),
        "n_scored_decisions_pooled": int(pooled.size),
        # ↓ episode 级（先按 episode 求均值再取中位）—— 与上面两个不可互换
        "episode_mean_regret_m_median": float(np.nanmedian(col("mean_regret_m"))),
        "episode_frac_suboptimal_median": float(np.nanmedian(col("frac_suboptimal"))),
        "episode_mean_spread_m_median": float(np.nanmedian(col("mean_spread_m"))),
        "health_gate_ok": h.get("ok"),
        "health_checks": h.get("checks"),
    }


def export_w3(out_dir, stage_a_dir, extra_files, manifest):
    cands = [os.path.join(stage_a_dir, n) for n in
             ("w3a_procthor_furniture.json", "w3a_procthor_rollout.json",
              "w3a_procthor_smoke.json", "w3b_holodeck_one_scene.json")]
    cands += list(extra_files or [])
    out, missing = [], []
    for p in cands:
        if os.path.isfile(p):
            out.append(summarize_rollout(p))
        else:
            missing.append(p)
    path = os.path.join(out_dir, "w3_rollout_summary.json")
    with open(path, "w") as fh:
        json.dump({"summaries": out, "missing": missing}, fh,
                  ensure_ascii=False, indent=2)
    manifest["w3_rollout_summary.json"] = {
        "n_summarized": len(out), "missing": missing}
    print("[OK] w3_rollout_summary.json  summarized=%d  missing=%d"
          % (len(out), len(missing)))
    for m in missing:
        print("     [缺] %s" % m)
    return path


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_out = os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")),
        "stage_a")
    ap.add_argument("--stage-a-dir", default=default_out,
                    help="产物目录（默认 $NAVFORGE_OUT/stage_a）")
    ap.add_argument("--out-dir", required=True, help="bundle 输出目录")
    ap.add_argument("--baseline", default="_d8v2_fbe")
    ap.add_argument("--treatment", default="_d8v2_sem")
    ap.add_argument("--null", default="_d8v2_sem_a0")
    ap.add_argument("--extra-rollout", nargs="*", default=None,
                    help="额外要汇总的 rollout json 路径")
    ap.add_argument("--n-worst", type=int, default=20)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    manifest = {"stage_a_dir": a.stage_a_dir,
                "tags": {"baseline": a.baseline, "treatment": a.treatment,
                         "null": a.null},
                "arms": {}}
    missing = []

    arms = {}
    for arm, tag in (("baseline", a.baseline), ("treatment", a.treatment),
                     ("null", a.null)):
        if not tag:
            continue
        rows, metas, files = load_shards(a.stage_a_dir, tag)
        if not rows:
            missing.append("tag=%s 在 %s 下没有分片" % (tag, a.stage_a_dir))
            print("[缺] %s：没找到 census_semantic_regret%s*.json"
                  % (arm, tag))
            continue
        arms[arm] = (tag, rows, metas, files)
        manifest["arms"][arm] = {
            "tag": tag, "n_episodes": len(rows), "n_shards_found": len(files),
            "shard_files": [os.path.basename(f) for f in files],
            "meta": metas[0] if metas else None,
            "health": health(rows),
        }
        print("[载入] %-9s tag=%-14s episodes=%d  分片=%d"
              % (arm, tag, len(rows), len(files)))

    if arms:
        export_episodes(a.out_dir, arms, manifest)
    if "baseline" in arms and "treatment" in arms:
        export_building_effects(a.out_dir, arms["baseline"][1],
                                arms["treatment"][1], manifest)
        export_worst20(a.out_dir, arms, manifest, n_worst=a.n_worst)
    if "treatment" in arms:
        export_heterogeneity(a.out_dir, arms["treatment"][1], manifest)

    export_w3(a.out_dir, a.stage_a_dir, a.extra_rollout, manifest)

    manifest["missing"] = missing
    mp = os.path.join(a.out_dir, "BUNDLE_MANIFEST.json")
    with open(mp, "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, default=str)
    print("-" * 72)
    print("bundle: %s" % a.out_dir)
    total = sum(os.path.getsize(os.path.join(a.out_dir, n))
                for n in os.listdir(a.out_dir)
                if os.path.isfile(os.path.join(a.out_dir, n)))
    print("总大小: %.1f MB" % (total / 1024.0 / 1024.0))
    if missing:
        for m in missing:
            print("[缺] %s" % m)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
