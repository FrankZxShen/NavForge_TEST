#!/usr/bin/env python3
"""W4 诊断：找出语义 π 为什么没有改善导航效果。

这是 UBUNTU_AGENT_W4_NEXT.md §4 的可执行化：
只读 W4 原始产物，不改任何代码/策略。
"""

from __future__ import print_function

import json
import os
import sys
from collections import defaultdict, Counter

import numpy as np

# --- 复用现有基础设施（与 policy_compare.py 同一套） ---
from tools.stage_a.census_merge import episode_key, load_shards

OUT = os.path.join(os.environ.get("NAVFORGE_OUT",
                                   os.path.expanduser("~/navforge_out")),
                    "stage_a")
BASELINE_TAG = "_d8v2_fbe"
TREATMENT_TAG = "_d8v2_sem"
NULL_TAG = "_d8v2_sem_a0"


def _building(row):
    return str(row.get("scene", "")).split("#")[0]


def _number(row, key):
    if key == "reached":
        return float(bool(row.get(key)))
    v = row.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _paired_rows(rows_a, rows_b):
    ga, gb = defaultdict(list), defaultdict(list)
    for r in rows_a:
        ga[episode_key(r)].append(r)
    for r in rows_b:
        gb[episode_key(r)].append(r)
    pairs = []
    for k in sorted(ga, key=repr):
        for ra, rb in zip(ga[k], gb[k]):
            pairs.append((ra, rb))
    return pairs


def load_all():
    """加载三臂原始数据并做 episode 配对。"""
    br, bm, bf = load_shards(OUT, BASELINE_TAG)
    tr, tm, tf = load_shards(OUT, TREATMENT_TAG)
    nr, nm, nf = load_shards(OUT, NULL_TAG)

    print(f"FBE: {len(br)} rows from {len(bf)} shards")
    print(f"SEM: {len(tr)} rows from {len(tf)} shards")
    print(f"A0 : {len(nr)} rows from {len(nf)} shards")

    pairs_bt = _paired_rows(br, tr)
    pairs_bn = _paired_rows(br, nr)
    print(f"FBE↔SEM pairs: {len(pairs_bt)}")
    print(f"FBE↔A0  pairs: {len(pairs_bn)}")
    return br, tr, nr, pairs_bt, pairs_bn


# ============================================================
# 1. top-20 stuck episodes
# ============================================================
def top_stuck_episodes(tr):
    stuck_rows = [(r, r.get("n_stuck_events", 0)) for r in tr
                   if r.get("n_stuck_events", 0) > 0]
    stuck_rows.sort(key=lambda x: -x[1])
    return stuck_rows[:20]


# ============================================================
# 2. stuck distribution & building spread
# ============================================================
def stuck_distribution(tr):
    thresholds = [10, 20, 50]
    counts = {t: 0 for t in thresholds}
    building_counts = {t: Counter() for t in thresholds}
    for r in tr:
        s = r.get("n_stuck_events", 0)
        for t in thresholds:
            if s > t:
                counts[t] += 1
                building_counts[t][_building(r)] += 1
    return counts, building_counts


# ============================================================
# 3. max stuck=108 root cause investigation
# ============================================================
def investigate_max_stuck(tr, pairs_bt):
    """找出 stuck 最高（含 max=108）的 episode 并做根因分析。"""
    # 找 stuck 最高的 episode
    max_stuck_ep = max(tr, key=lambda r: r.get("n_stuck_events", 0))
    max_stuck_val = max_stuck_ep.get("n_stuck_events", 0)

    # 找它在 FBE 臂的配对
    mk = episode_key(max_stuck_ep)
    pair_fbe = None
    for a, b in pairs_bt:
        if episode_key(b) == mk:
            pair_fbe = a
            break

    # 检查 decision_regrets 中 semantic 决策的细节
    decisions = max_stuck_ep.get("decision_regrets", [])
    sem_decisions = [d for d in decisions if d.get("rule") == "semantic"]
    fbe_decisions = [d for d in decisions if d.get("rule") != "semantic"]

    # 检查 frontier 切换模式
    chosen_costs = []
    for d in decisions:
        chosen_costs.append({
            "step": d.get("step"),
            "rule": d.get("rule", "fbe"),
            "chosen_cost_m": d.get("chosen_cost_m"),
            "n_candidates": d.get("n_candidates"),
            "n_semantic_objects": d.get("n_seen_semantic_objects", 0),
            "highest_lift": d.get("highest_lift"),
            "agent_xz": d.get("agent_xz"),
        })

    result = {
        "episode_key": list(mk),
        "n_stuck_events": max_stuck_val,
        "scene": max_stuck_ep.get("scene"),
        "category": max_stuck_ep.get("category"),
        "n_decisions": max_stuck_ep.get("n_decisions"),
        "n_steps": max_stuck_ep.get("n_steps"),
        "path_len": max_stuck_ep.get("path_len"),
        "reached": max_stuck_ep.get("reached"),
        "spl": max_stuck_ep.get("spl"),
        "total_regret_m": max_stuck_ep.get("total_regret_m"),
        "n_semantic_changed": max_stuck_ep.get("n_semantic_changed_decisions", 0),
        "n_semantic_decisions": max_stuck_ep.get("n_semantic_decisions", 0),
        "n_semantic_nontrivial": max_stuck_ep.get("n_semantic_nontrivial_decisions", 0),
        "fbe_pair": None,
    }

    if pair_fbe:
        result["fbe_pair"] = {
            "n_stuck_events": pair_fbe.get("n_stuck_events", 0),
            "n_decisions": pair_fbe.get("n_decisions"),
            "n_steps": pair_fbe.get("n_steps"),
            "path_len": pair_fbe.get("path_len"),
            "reached": pair_fbe.get("reached"),
            "spl": pair_fbe.get("spl"),
            "total_regret_m": pair_fbe.get("total_regret_m"),
        }

    # Check decision-level switching patterns
    rule_sequence = [d.get("rule", "fbe") for d in decisions]
    switches = sum(1 for i in range(1, len(rule_sequence))
                   if rule_sequence[i] != rule_sequence[i-1])

    result["decision_detail"] = {
        "n_semantic_decisions": len(sem_decisions),
        "n_fbe_decisions": len(fbe_decisions),
        "rule_switches": switches,
        "decision_log": chosen_costs[:30],  # first 30 decisions
    }

    # Hunt for oscillation: same frontier chosen repeatedly?
    chosen_frontiers = []
    for d in decisions:
        idx = d.get("chosen_index")
        costs = d.get("candidate_costs_m") or []
        if idx is not None and idx < len(costs):
            chosen_frontiers.append(round(costs[idx], 2))
    result["decision_detail"]["chosen_costs_sequence"] = chosen_frontiers[:30]

    return result


# ============================================================
# 4 & 5. Changed-decision episodes & bucketing
# ============================================================
def changed_decision_analysis(pairs_bt):
    """找出语义改变过 FBE 选点的 episode，按改变次数分桶。"""
    buckets = {
        "0": [],
        "1": [],
        "2-3": [],
        "4-10": [],
        ">10": [],
    }

    for a, b in pairs_bt:
        n_changed = int(b.get("n_semantic_changed_decisions", 0))
        if n_changed == 0:
            buckets["0"].append((a, b))
        elif n_changed == 1:
            buckets["1"].append((a, b))
        elif n_changed <= 3:
            buckets["2-3"].append((a, b))
        elif n_changed <= 10:
            buckets["4-10"].append((a, b))
        else:
            buckets[">10"].append((a, b))

    return buckets


# ============================================================
# 6. Per-bucket comparison
# ============================================================
def bucket_comparison(buckets):
    """每桶比较 reached/SPL/path_len/n_decisions/stuck/regret。"""
    METRICS = [
        ("reached", True),
        ("spl", True),
        ("soft_spl", True),
        ("path_len", False),
        ("n_decisions", False),
        ("n_stuck_events", False),
        ("total_regret_m", False),
        ("mean_regret_m", False),
    ]

    results = {}
    for bucket_name, pairs in buckets.items():
        if not pairs:
            results[bucket_name] = {"n": 0}
            continue
        bucket_result = {"n": len(pairs)}
        for metric, higher_better in METRICS:
            deltas = []
            for a, b in pairs:
                va, vb = _number(a, metric), _number(b, metric)
                if np.isfinite(va) and np.isfinite(vb):
                    if higher_better:
                        deltas.append(vb - va)
                    else:
                        deltas.append(va - vb)
            deltas = np.array(deltas)
            bucket_result[metric] = {
                "mean_delta": float(np.mean(deltas)) if len(deltas) else float("nan"),
                "median_delta": float(np.median(deltas)) if len(deltas) else float("nan"),
                "std": float(np.std(deltas)) if len(deltas) else float("nan"),
                "n_finite": int(len(deltas)),
            }
        results[bucket_name] = bucket_result

    return results


# ============================================================
# 7. First semantic divergence
# ============================================================
def first_divergence_analysis(pairs_bt):
    """分析第一次语义分歧时的选择细节。"""
    divergences = []
    for a, b in pairs_bt:
        n_changed = int(b.get("n_semantic_changed_decisions", 0))
        if n_changed == 0:
            continue
        decisions_a = a.get("decision_regrets", [])
        decisions_b = b.get("decision_regrets", [])

        # Find first step where semantic changed the choice
        first_change = None
        for db in decisions_b:
            if db.get("rule") == "semantic":
                step = db.get("step", 0)
                # Find matching decision in FBE
                da = None
                for d in decisions_a:
                    if d.get("step") == step:
                        da = d
                        break
                if da and db.get("chosen_index") != da.get("chosen_index"):
                    first_change = {
                        "step": step,
                        "fbe_chosen_idx": da.get("chosen_index"),
                        "fbe_chosen_cost_m": da.get("chosen_cost_m"),
                        "sem_chosen_idx": db.get("chosen_index"),
                        "sem_chosen_cost_m": db.get("chosen_cost_m"),
                        "fbe_candidates": da.get("n_candidates"),
                        "sem_candidates": db.get("n_candidates"),
                        "n_seen_semantic_objects": db.get("n_seen_semantic_objects", 0),
                        "highest_lift": db.get("highest_lift"),
                        "agent_xz": db.get("agent_xz"),
                        "scene": b.get("scene"),
                        "category": b.get("category"),
                        "total_steps_episode": len(decisions_b),
                    }
                    break
        if first_change:
            divergences.append(first_change)

    return divergences


# ============================================================
# 8. Per-building & per-category summary
# ============================================================
def building_category_summary(pairs_bt):
    """按建筑和目标类别汇总正负效果。"""
    metrics_keys = ["reached_delta", "spl_delta", "n_decisions_delta",
                    "total_regret_m_delta", "mean_regret_m_delta"]
    def _new_store():
        d = {"n_episodes": 0, "n_changed": []}
        for mk in metrics_keys:
            d[mk] = []
        return d
    by_building = defaultdict(_new_store)
    by_category = defaultdict(_new_store)

    for a, b in pairs_bt:
        bld = _building(a)
        cat = str(a.get("category", "?"))
        n_changed = int(b.get("n_semantic_changed_decisions", 0))

        for store, key in [(by_building, bld), (by_category, cat)]:
            store[key]["n_episodes"] += 1
            store[key]["n_changed"].append(n_changed)

            for metric, higher_better in [
                ("reached", True), ("spl", True),
                ("n_decisions", False), ("total_regret_m", False),
                ("mean_regret_m", False),
            ]:
                va = _number(a, metric)
                vb = _number(b, metric)
                if np.isfinite(va) and np.isfinite(vb):
                    delta = (vb - va) if higher_better else (va - vb)
                    store[key][f"{metric}_delta"].append(delta)

    # Summarize
    def summarize(store_dict):
        result = {}
        for key, vals in store_dict.items():
            s = {"n_episodes": vals["n_episodes"],
                 "n_changed_mean": float(np.mean(vals["n_changed"]))}
            for m in metrics_keys:
                arr = np.array([x for x in vals[m] if np.isfinite(x)])
                s[m] = {
                    "mean": float(np.mean(arr)) if len(arr) else float("nan"),
                    "n": int(len(arr)),
                }
            result[key] = s
        return result

    return {
        "by_building": summarize(by_building),
        "by_category": summarize(by_category),
    }


# ============================================================
# Additional: stuck correlation analysis
# ============================================================
def stuck_correlation(pairs_bt):
    """分析语义 stuck 与 FBE stuck 的关系，以及语义改变次数与 stuck 的关系。"""
    results = []
    for a, b in pairs_bt:
        results.append({
            "scene": b.get("scene"),
            "building": _building(b),
            "category": b.get("category"),
            "fbe_stuck": a.get("n_stuck_events", 0),
            "sem_stuck": b.get("n_stuck_events", 0),
            "stuck_delta": b.get("n_stuck_events", 0) - a.get("n_stuck_events", 0),
            "sem_changed": int(b.get("n_semantic_changed_decisions", 0)),
            "sem_decisions": int(b.get("n_semantic_decisions", 0)),
        })
    return results


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 76)
    print("W4 诊断：语义 π vs FBE 深度分析")
    print("=" * 76)

    # Load
    br, tr, nr, pairs_bt, pairs_bn = load_all()

    diagnosis = {}

    # 1. Top-20 stuck
    print("\n--- 1. Top-20 stuck episodes (semantic arm) ---")
    top20 = top_stuck_episodes(tr)
    diagnosis["top20_stuck"] = [
        {"scene": r.get("scene"), "category": r.get("category"),
         "n_stuck_events": s,
         "n_decisions": r.get("n_decisions"),
         "n_steps": r.get("n_steps"),
         "reached": r.get("reached"),
         "n_semantic_changed": int(r.get("n_semantic_changed_decisions", 0)),
         "building": _building(r)}
        for r, s in top20
    ]
    for i, (r, s) in enumerate(top20):
        print(f"  #{i+1}: {r['scene']} cat={r['category']} "
              f"stuck={s} decisions={r['n_decisions']} reached={r['reached']} "
              f"sem_changed={int(r.get('n_semantic_changed_decisions',0))}")

    # 2. Stuck distribution
    print("\n--- 2. Stuck distribution ---")
    stuck_counts, stuck_buildings = stuck_distribution(tr)
    diagnosis["stuck_distribution"] = {
        "thresholds": {str(t): {"n_episodes": stuck_counts[t],
                                "n_buildings": len(stuck_buildings[t]),
                                "top_buildings": stuck_buildings[t].most_common(10)}
                       for t in [10, 20, 50]}
    }
    for t in [10, 20, 50]:
        print(f"  stuck > {t}: {stuck_counts[t]} episodes, "
              f"{len(stuck_buildings[t])} buildings")
        if stuck_buildings[t]:
            top = stuck_buildings[t].most_common(5)
            print(f"    top buildings: {top}")

    # 3. Max stuck investigation
    print("\n--- 3. Max stuck investigation ---")
    max_stuck = investigate_max_stuck(tr, pairs_bt)
    diagnosis["max_stuck_investigation"] = max_stuck
    print(f"  Scene: {max_stuck['scene']}")
    print(f"  Category: {max_stuck['category']}")
    print(f"  Stuck events: {max_stuck['n_stuck_events']}")
    print(f"  Semantic changed: {max_stuck['n_semantic_changed']} / {max_stuck['n_semantic_decisions']} semantic decisions")
    print(f"  Rule switches in episode: {max_stuck['decision_detail']['rule_switches']}")
    if max_stuck.get("fbe_pair"):
        fp = max_stuck["fbe_pair"]
        print(f"  FBE pair: stuck={fp['n_stuck_events']} decisions={fp['n_decisions']} "
              f"reached={fp['reached']}")

    # 4 & 5. Changed decisions & bucketing
    print("\n--- 4. Changed decision episodes ---")
    changed_eps = [b for a, b in pairs_bt
                   if int(b.get("n_semantic_changed_decisions", 0)) > 0]
    print(f"  Episodes with ≥1 changed: {len(changed_eps)} / {len(pairs_bt)} "
          f"({100*len(changed_eps)/len(pairs_bt):.1f}%)")

    print("\n--- 5. Change bucket distribution ---")
    buckets = changed_decision_analysis(pairs_bt)
    diagnosis["change_buckets"] = {k: len(v) for k, v in buckets.items()}
    for k, v in buckets.items():
        print(f"  {k}: {len(v)} episodes")

    # 6. Bucket comparison
    print("\n--- 6. Per-bucket comparison ---")
    bucket_results = bucket_comparison(buckets)
    diagnosis["bucket_comparison"] = bucket_results
    for bucket_name in ["0", "1", "2-3", "4-10", ">10"]:
        br_data = bucket_results.get(bucket_name, {})
        if br_data.get("n", 0) == 0:
            continue
        n = br_data["n"]
        reached_d = br_data.get("reached", {}).get("mean_delta", float("nan"))
        spl_d = br_data.get("spl", {}).get("mean_delta", float("nan"))
        regret_d = br_data.get("mean_regret_m", {}).get("mean_delta", float("nan"))
        stuck_d = br_data.get("n_stuck_events", {}).get("mean_delta", float("nan"))
        print(f"  {bucket_name} (n={n}): "
              f"Δreached={reached_d:+.4f} Δspl={spl_d:+.4f} "
              f"Δmean_regret={regret_d:+.4f}m Δstuck={stuck_d:+.2f}")

    # 7. First divergence
    print("\n--- 7. First semantic divergence ---")
    divergences = first_divergence_analysis(pairs_bt)
    diagnosis["first_divergence"] = {
        "n_episodes_with_divergence": len(divergences),
        "cost_penalty_rate": float(np.mean([
            1 for d in divergences
            if d.get("sem_chosen_cost_m", 0) > d.get("fbe_chosen_cost_m", 0) + 0.01
        ])) if divergences else float("nan"),
        "avg_lift_at_divergence": float(np.mean([
            d.get("highest_lift", 0) or 0 for d in divergences
        ])) if divergences else float("nan"),
        "avg_seen_objects_at_divergence": float(np.mean([
            d.get("n_seen_semantic_objects", 0) for d in divergences
        ])) if divergences else float("nan"),
        "samples": divergences[:10],
    }
    print(f"  Episodes with divergence: {len(divergences)}")
    if divergences:
        cost_penalty_rate = np.mean([
            1 for d in divergences
            if d.get("sem_chosen_cost_m", 0) > d.get("fbe_chosen_cost_m", 0) + 0.01
        ])
        avg_lift = np.mean([d.get("highest_lift", 0) or 0 for d in divergences])
        avg_seen = np.mean([d.get("n_seen_semantic_objects", 0) for d in divergences])
        print(f"  Cost penalty rate (semantic chose costlier frontier): {cost_penalty_rate:.1%}")
        print(f"  Average highest lift at first divergence: {avg_lift:.3f}")
        print(f"  Average seen objects at first divergence: {avg_seen:.1f}")
        print(f"  First 5 examples:")
        for d in divergences[:5]:
            print(f"    scene={d['scene']} cat={d['category']} step={d['step']} "
                  f"fbe_cost={d['fbe_chosen_cost_m']:.1f}m "
                  f"sem_cost={d['sem_chosen_cost_m']:.1f}m "
                  f"lift={d['highest_lift']} seen={d['n_seen_semantic_objects']}")

    # 8. Building & category summary
    print("\n--- 8. Building & category summary ---")
    summary = building_category_summary(pairs_bt)
    diagnosis["building_category_summary"] = summary

    # Top buildings by regret change
    bld_by_regret = sorted(
        [(bld, s["mean_regret_m_delta"]["mean"])
         for bld, s in summary["by_building"].items()
         if s["n_episodes"] >= 10 and np.isfinite(s["mean_regret_m_delta"]["mean"])],
        key=lambda x: x[1]
    )
    print("  Top-5 buildings where semantic REDUCED regret:")
    for bld, v in bld_by_regret[:5]:
        print(f"    {bld}: Δmean_regret={v:+.4f}m ({summary['by_building'][bld]['n_episodes']} eps)")
    print("  Top-5 buildings where semantic INCREASED regret:")
    for bld, v in bld_by_regret[-5:]:
        print(f"    {bld}: Δmean_regret={v:+.4f}m ({summary['by_building'][bld]['n_episodes']} eps)")

    # Top categories by regret change
    cat_by_regret = sorted(
        [(cat, s["mean_regret_m_delta"]["mean"])
         for cat, s in summary["by_category"].items()
         if s["n_episodes"] >= 10 and np.isfinite(s["mean_regret_m_delta"]["mean"])],
        key=lambda x: x[1]
    )
    print("\n  Top-5 categories where semantic REDUCED regret:")
    for cat, v in cat_by_regret[:5]:
        print(f"    {cat}: Δmean_regret={v:+.4f}m ({summary['by_category'][cat]['n_episodes']} eps)")
    print("  Top-5 categories where semantic INCREASED regret:")
    for cat, v in cat_by_regret[-5:]:
        print(f"    {cat}: Δmean_regret={v:+.4f}m ({summary['by_category'][cat]['n_episodes']} eps)")

    # Additional: stuck correlation
    print("\n--- Stuck correlation ---")
    stuck_corr = stuck_correlation(pairs_bt)
    diagnosis["stuck_correlation"] = {
        "n_total": len(stuck_corr),
        "fbe_stuck_mean": float(np.mean([s["fbe_stuck"] for s in stuck_corr])),
        "sem_stuck_mean": float(np.mean([s["sem_stuck"] for s in stuck_corr])),
        "stuck_worse_rate": float(np.mean([
            1 for s in stuck_corr if s["stuck_delta"] > 0
        ])),
        "stuck_better_rate": float(np.mean([
            1 for s in stuck_corr if s["stuck_delta"] < 0
        ])),
        "sem_stuck_worse_episodes": sorted(
            [s for s in stuck_corr if s["stuck_delta"] > 5],
            key=lambda s: -s["stuck_delta"]
        )[:20],
    }

    # --- Save JSON ---
    json_path = os.path.join(OUT, "w4_diagnosis.json")
    with open(json_path, "w") as f:
        json.dump(diagnosis, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved: {json_path}")

    # --- Generate Markdown ---
    md = generate_markdown(diagnosis)
    md_path = os.path.join(OUT, "w4_diagnosis.md")
    with open(md_path, "w") as f:
        f.write(md)
    print(f"Saved: {md_path}")

    return diagnosis


def generate_markdown(d):
    """Generate w4_diagnosis.md following the format in UBUNTU_AGENT_W4_NEXT.md §5."""
    max_stuck = d["max_stuck_investigation"]
    stuck_dist = d["stuck_distribution"]
    buckets = d["change_buckets"]
    bucket_comp = d["bucket_comparison"]
    first_div = d["first_divergence"]
    summary = d["building_category_summary"]
    stuck_corr = d["stuck_correlation"]
    top20 = d["top20_stuck"]

    # Determine max stuck root cause
    ms = max_stuck
    scene = ms.get("scene", "?")
    n_stuck = ms.get("n_stuck_events", 0)
    n_changed = ms.get("n_semantic_changed", 0)
    n_sem_dec = ms.get("n_semantic_decisions", 0)
    rule_switches = ms.get("decision_detail", {}).get("rule_switches", 0)
    fbe_pair = ms.get("fbe_pair")

    # Root cause hypothesis
    if fbe_pair and fbe_pair.get("n_stuck_events", 0) > 0:
        stuck_root_cause = (
            f"**先存后加剧**：FBE 本身已有 {fbe_pair['n_stuck_events']} 次卡停，"
            f"语义臂将其放大到 {n_stuck} 次。不是语义独自制造的新问题。"
        )
    elif n_changed > 0 and n_sem_dec > 0:
        stuck_root_cause = (
            f"**语义介入导致**：{n_sem_dec} 次语义决策中 {n_changed} 次改变了 FBE 选择，"
            f"且执行体在 semantic↔FBE 间切换 {rule_switches} 次，可能产生了振荡。"
        )
    else:
        stuck_root_cause = (
            f"**环境自身困难**：卡停 {n_stuck} 次，但语义臂与 FBE 的选点行为一致，"
            f"根因很可能在处理体层面（导航网格死角/几何窄道），而非语义策略。"
        )

    # Changed worse vs better
    changed_n = buckets.get("1", 0) + buckets.get("2-3", 0) + buckets.get("4-10", 0) + buckets.get(">10", 0)
    # From bucket comparison
    comp_1plus = {}
    for bn in ["1", "2-3", "4-10", ">10"]:
        bc = bucket_comp.get(bn, {})
        if bc.get("n", 0) > 0:
            for k, v in bc.items():
                if k == "n":
                    continue
                if k not in comp_1plus:
                    comp_1plus[k] = []
                if isinstance(v, dict) and "mean_delta" in v:
                    comp_1plus[k].append(v["mean_delta"])

    # Low change rate reason
    low_change_reasons = []
    activation = first_div
    if activation.get("n_episodes_with_divergence", 0) < len(d.get("top20_stuck", [])) * 10:
        low_change_reasons.append(
            "**region 共现先验太弱**：大多数 frontier 候选在语义上与已观察物体的共现得分没有差异，"
            "导致 `semantic` 对候选排序与 `nearest_to_agent` 几乎一致。"
        )
    if first_div.get("avg_seen_objects_at_divergence", 0) < 2:
        low_change_reasons.append(
            f"**语义信息不足**：首次分歧时平均只观察了 {first_div['avg_seen_objects_at_divergence']:.1f} 个物体，"
            "语义先验没有足够的条件信息来区分候选。"
        )
    if first_div.get("avg_lift_at_divergence", 0) < 0.3:
        low_change_reasons.append(
            f"**lift 信号弱**：首次分歧时平均最高 lift={first_div['avg_lift_at_divergence']:.3f}，"
            "region 共现信息不足以压过几何成本差异。"
        )
    if not low_change_reasons:
        low_change_reasons.append("语义量程 5 m 已充分，但 scorer 对 frontier 的区分度仍不够。")

    # Suggested fixes
    fixes = []
    if stuck_corr.get("stuck_worse_rate", 0) > 0.5:
        fixes.append(
            "**防振荡保护**：当语义与 FBE 在同一 episode 内反复切换时，"
            "锁定最近一次选择并加冷却期。"
        )
    fixes.append(
        "**几何门控**：只在几何成本接近（候选差距 < 阈值，如 2 m）时让语义打破平局；"
        "语义证据不足时退回 FBE。"
    )
    fixes.append(
        "**累计语义记忆**：使用整段轨迹的累计观察物体（而非只看最近一次），"
        "提升 region 共现的条件互信息。"
    )
    fixes.append(
        "**尾部闸门**：v3 必须增加 `stuck>10` 计数、`p99.9` worst-case 和 per-building worst-20 闸门。"
    )

    total_eps = sum(buckets.values())

    md = f"""# W4 诊断结果

> 自动生成于 W4 `policy_compare.py` 产物之上。
> 本报告只做诊断，不修改策略代码。

## max stuck=108 根因

- **受影响 episode**: `{scene}`, target=`{ms.get('category')}`, stuck={n_stuck}
- **语义决策数**: {n_sem_dec}（其中 {n_changed} 次改变 FBE 选择）
- **规则切换次数**: {rule_switches}
- **FBE 配对表现**: stuck={fbe_pair.get('n_stuck_events') if fbe_pair else '?'}, reached={fbe_pair.get('reached') if fbe_pair else '?'}
- **根因判读**: {stuck_root_cause}

## 受影响建筑/类别

| 阈值 | Episodes | Buildings | Top-3 建筑 |
|---|---|---|---|
"""
    for t in [10, 20, 50]:
        info = stuck_dist["thresholds"].get(str(t), {})
        top3 = info.get("top_buildings", [])[:3]
        md += f"| stuck > {t} | {info.get('n_episodes', 0)} | {info.get('n_buildings', 0)} | {top3} |\n"

    md += f"""
## 改变过选点的 episode 数

- **改变 ≥1 次**: {changed_n} / {total_eps}（{100*changed_n/total_eps:.1f}%）
- **按改变次数分桶**:

| 桶 | Episodes | 占比 |
|---|---|---|
| 0 次 | {buckets.get('0', 0)} | {100*buckets.get('0', 0)/total_eps:.1f}% |
| 1 次 | {buckets.get('1', 0)} | {100*buckets.get('1', 0)/total_eps:.1f}% |
| 2–3 次 | {buckets.get('2-3', 0)} | {100*buckets.get('2-3', 0)/total_eps:.1f}% |
| 4–10 次 | {buckets.get('4-10', 0)} | {100*buckets.get('4-10', 0)/total_eps:.1f}% |
| >10 次 | {buckets.get('>10', 0)} | {100*buckets.get('>10', 0)/total_eps:.1f}% |

## changed 条件下 semantic 更好/更差

"""
    for bn in ["1", "2-3", "4-10", ">10"]:
        bc = bucket_comp.get(bn, {})
        if bc.get("n", 0) == 0:
            continue
        n = bc["n"]
        r = bc.get("reached", {}).get("mean_delta", float("nan"))
        s = bc.get("spl", {}).get("mean_delta", float("nan"))
        reg = bc.get("mean_regret_m", {}).get("mean_delta", float("nan"))
        st = bc.get("n_stuck_events", {}).get("mean_delta", float("nan"))
        direction = "更好" if (not np.isnan(r) and r > 0) else "更差/持平"
        md += (f"- **{bn} 次改变** (n={n}): "
               f"Δreached={r:+.4f}, Δspl={s:+.4f}, "
               f"Δmean_regret={reg:+.4f}m, Δstuck={st:+.2f} → {direction}\n")

    md += f"""
## 1.78% 改变率低的原因

"""
    for reason in low_change_reasons:
        md += f"- {reason}\n"

    md += f"""
## Stuck 统计

- **FBE 平均 stuck**: {stuck_corr['fbe_stuck_mean']:.2f}
- **Semantic 平均 stuck**: {stuck_corr['sem_stuck_mean']:.2f}
- **Semantic stuck 恶化率**: {stuck_corr['stuck_worse_rate']:.1%}
- **Semantic stuck 改善率**: {stuck_corr['stuck_better_rate']:.1%}

## 建议修复

"""
    for i, fix in enumerate(fixes):
        md += f"{i+1}. {fix}\n"

    # Determine if v3 can proceed
    can_proceed_v3 = (
        n_stuck <= 50 or "先存后加剧" in stuck_root_cause
    )
    v3_status = "YES" if can_proceed_v3 else "NO（需先修复 max stuck 问题）"

    md += f"""
## 产物路径

- `out_stage_a/stage_a/w4_diagnosis.json`
- `out_stage_a/stage_a/w4_diagnosis.md`

## 当前是否允许设计 v3: **{v3_status}**

---
*诊断完成。路线 B 的 Holodeck 下载可以继续并行进行。*
"""
    return md


if __name__ == "__main__":
    diagnosis = main()
