#!/usr/bin/env python3
"""语义旋钮：**提示增强**（三臂，零几何副作用）。

为什么需要它（2026-08-04 的 2×3 实验结论）：

    插隔墙是**几何拓扑**旋钮。区域共现先验预测的是"目标在哪种房型"，
    而一堵墙不改变任何房间的语义 —— 先验照旧指向原方向，路却变长了。
    ★ 交互 ≈ 0（reached +0.0019 [−0.0098,+0.0135]），趋势还是"语义在 decoy 下更差"。
    **旋钮和策略瞄的不是同一个东西。**

本旋钮直接操纵**语义通道的输入**：在目标附近放几件"提示物"，
只改 `objects[]`，**不改任何一格栅格**。

    A · 原始
    C · 加 k 件**中性**提示物（lift ≈ 1.0）在位置 P
    B · 加 k 件**高 lift** 提示物（同一批位置 P，只换类别）

    C − A = "通道里多了几件东西但没信息" 的效应
    B − C = **语义内容本身的效应** ← 要测的就是它

## 两个内建的强对照

1. **几何完全不变**：提示物用一个不在 `procthor_asset_bbox.json` 里的 assetId
   ⇒ `export_house` 的家具占地那一步直接 `continue`（`holodeck_export.py:258-260`）
   ⇒ `free` 栅格**逐格相同**，`IoU = 1.000000` 是平凡成立的。
2. **FBE 三臂必须逐位相同**：FBE 看不见 `objects[]`（只有 detector 能看目标），
   而目标来自 episode 本身、不含新加的物体。
   ⇒ **FBE 的 A/C/B 差异必须精确为 0**。不为 0 就是有 bug，脚本会报出来。

这是比安慰剂更强的阴性对照 —— 安慰剂只保证"差不多"，这里保证"完全一样"。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.knob_semantic_cue \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 512 --n-per-house 50 \\
      --min-area-m2 100 --seed 0 --shard 0 --n-shards 32 \\
      --out-dir "$NAVFORGE_WORK/g3b_cue"

退出码 0 = 跑完；1 = 没有配对；2 = **FBE 三臂不一致**（必须先查）。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import numpy as np

from .holodeck_export import export_house, is_fully_connected, to_pathfinder
from .holodeck_rollout import build_episodes, make_generated_world_sensor
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from . import cue_field_contrast as CFC
from .semantic_prior import FUNCTIONAL_GROUPS, group_of
from .semantic_task import make_detector

# 冻结口径（卡 9 T1）
FROZEN = {"selection": "semantic_v3", "semantic_aggregation": "max",
          "semantic_alpha": 1.0, "semantic_gate_m": 1e9}
GHOST_ASSET = "knob_cue_ghost"          # 不在 bbox 表里 ⇒ 不产生家具占地
KEYS = ("reached", "spl", "path_len", "n_decisions", "n_frontier_decisions",
        "total_regret_m", "n_stuck_events", "n_semantic_decisions",
        "n_semantic_changed_decisions")

# 卡 14B T2：见 exp_knob_policy_2x3 的同款说明（未打补丁的版本自动退回原路径）。
import inspect as _inspect                                            # noqa: E402
FAST_GEO = ({"fast_geodesic": True}
            if "fast_geodesic" in _inspect.signature(decision_regrets).parameters
            else {})


def group_member(g, exclude=None):
    """取该功能组里一个**能被 group_of 正确反解**的类别名（确定性）。

    ⚠ `exclude` 必须传目标类别：`make_generated_world_sensor` 会排除
    **与目标同类别**的物体（纪律 ①，防目标位置旁路）。而高 lift 组恰好总是
    目标自己那一组（先验对角 1.39–4.00），若提示物取到与目标同名的类别，
    它们会被传感器整批丢掉 —— 干预看着做了、其实没做。
    """
    for m in sorted(FUNCTIONAL_GROUPS[g]):
        if m == exclude:
            continue
        if group_of(m) == g:
            return m
    return None


def pick_groups(aff, target_group, target_category):
    """高 lift 组（最强提示）与中性组（lift 最接近 1）。"""
    gs = [g for g in sorted(FUNCTIONAL_GROUPS)
          if group_member(g, exclude=target_category)]
    lifts = {g: float(aff.lift_of(target_group, g)) for g in gs}
    hi = max(gs, key=lambda g: lifts[g])
    neu = min(gs, key=lambda g: abs(lifts[g] - 1.0))
    if hi == neu:
        return None
    return (hi, lifts[hi]), (neu, lifts[neu])


def cue_positions(ex, target_xz, k, lo_m, hi_m, rng):
    """在目标周围 [lo, hi] m 的可走格里挑 k 个尽量分散的位置。"""
    free, o, c = ex["free"], ex["origin"], ex["cell"]
    idx = np.argwhere(free)
    if len(idx) == 0:
        return []
    w = np.stack([o[0] + idx[:, 0] * c, o[1] + idx[:, 1] * c], axis=1)
    d = np.hypot(w[:, 0] - target_xz[0], w[:, 1] - target_xz[1])
    cand = w[(d >= lo_m) & (d <= hi_m)]
    if len(cand) == 0:
        return []
    picks = [cand[rng.randint(len(cand))]]
    for _ in range(k - 1):                       # 贪心最远点，尽量铺开
        dd = np.min([np.hypot(cand[:, 0] - p[0], cand[:, 1] - p[1])
                     for p in picks], axis=0)
        picks.append(cand[int(np.argmax(dd))])
    return [(float(p[0]), float(p[1])) for p in picks]


def with_cues(ex, positions, category):
    """返回 objects 加了提示物的**浅拷贝**导出结果。栅格对象原样复用（不变）。"""
    objs = list(ex["objects"]) + [
        {"category": category, "center_xz": p, "y": 0.0,
         "id": "%s|%d" % (GHOST_ASSET, i)} for i, p in enumerate(positions)]
    return dict(ex, objects=objs)


def run_policy(pf, ex, ep, oracle_geo, policy, affinity):
    kw = {"task": "objectnav"}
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
    dr = decision_regrets(res, pf, goal, **FAST_GEO)
    out = score_episode(res, float(oracle_geo))
    out.update(summarize_regrets(dr))
    return {k: out.get(k) for k in KEYS}


def study_house(house, name, a, affinity):
    ex = export_house(house, cell=a.cell, furniture_blocks=not a.no_furniture)
    pf = to_pathfinder(ex, seed=a.seed)
    rng = np.random.RandomState(a.seed)
    eps = build_episodes(ex, pf, n_per_house=a.n_per_house, seed=a.seed)
    rows, skips = [], {"no_group": 0, "no_pair_group": 0, "no_pos": 0,
                       "weak_cue": 0}

    for ep in eps:
        tg = group_of(ep["category"])
        if tg is None:
            skips["no_group"] += 1
            continue
        gp = pick_groups(affinity, tg, ep["category"])
        if gp is None:
            skips["no_pair_group"] += 1
            continue
        (g_hi, lift_hi), (g_neu, lift_neu) = gp
        tgt = np.asarray(ep["nearest_target"], dtype=float)
        # v2（卡 16）：只挑**该组尚未出现**的位置。v1 按距离挑，于是提示常落在
        # 同组物体已在场的地方 ⇒ max 聚合下 max 不变 ⇒ 干预空转（T3b 的根因）。
        if a.min_cue_contrast > 0:
            pos = CFC.pick_unsaturated_positions(
                ex, (tgt[0], tgt[2]), g_hi, a.k_cues, a.cue_lo_m, a.cue_hi_m, rng,
                radius_m=a.contrast_radius_m, exclude_category=ep["category"])
        else:
            pos = cue_positions(ex, (tgt[0], tgt[2]), a.k_cues,
                                a.cue_lo_m, a.cue_hi_m, rng)
        if len(pos) < a.k_cues:
            skips["no_pos"] += 1
            continue

        cat_neu = group_member(g_neu, exclude=ep["category"])
        cat_hi = group_member(g_hi, exclude=ep["category"])
        worlds = {"A": ex,
                  "C": with_cues(ex, pos, cat_neu),
                  "B": with_cues(ex, pos, cat_hi)}

        # 处理强度闸门：**处理前、策略无关、两臂对称**。低于门槛就丢弃这条 episode
        # （与插墙旋钮的 min_ratio 同构）。⚠ 绝不许用任何臂的 rollout 产出做筛选。
        cont = CFC.contrast(
            affinity, tg, worlds["C"]["objects"], worlds["B"]["objects"],
            CFC.sample_positions(ex["free"], ex["origin"], ex["cell"],
                                 a.contrast_samples, rng),
            a.contrast_radius_m, exclude_category=ep["category"])
        if cont["frac_improved"] < a.min_cue_contrast:
            skips["weak_cue"] += 1
            continue

        cell = {"category": ep["category"], "target_group": tg,
                "cue_cat_hi": cat_hi, "cue_cat_neutral": cat_neu,
                "cue_group_hi": g_hi, "lift_hi": lift_hi,
                "cue_group_neutral": g_neu, "lift_neutral": lift_neu,
                "n_cues": len(pos),
                "cue_frac_improved": cont["frac_improved"],
                "cue_mean_delta": cont["mean_delta"],
                "cue_max_delta": cont["max_delta"]}
        for w, exw in worlds.items():
            for pol in ("fbe", "sem"):
                cell["%s_%s" % (w, pol)] = run_policy(
                    pf, exw, ep, ep["oracle_geodesic_m"], pol, affinity)
        rows.append(cell)
    return {"house": name, "n_episodes": len(eps), "n_paired": len(rows),
            "skips": skips, "pairs": rows}


def _boot(v, seed=0, n=8000):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.RandomState(seed)
    b = v[r.randint(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyse(results, metrics=("reached", "n_frontier_decisions", "path_len")):
    H = [h for h in results if "skip" not in h and h.get("n_paired")]
    if not H:
        return {}
    P = [p for h in H for p in h["pairs"]]
    out = {"n_houses": len(H), "n_pairs": len(P)}

    # 阴性对照：FBE 三臂必须逐位相同
    worst = 0.0
    for p in P:
        for k in ("reached", "n_frontier_decisions", "path_len"):
            v = [p["%s_fbe" % w][k] for w in ("A", "C", "B")]
            worst = max(worst, float(max(v) - min(v)))
    out["fbe_arms_max_abs_diff"] = worst

    # 处理强度：高 lift 提示是否真的改变了选择
    def rate(w):
        nd = sum(p["%s_sem" % w]["n_semantic_decisions"] or 0 for p in P)
        ch = sum(p["%s_sem" % w]["n_semantic_changed_decisions"] or 0 for p in P)
        return float(ch) / max(nd, 1)
    out["changed_rate"] = {w: rate(w) for w in ("A", "C", "B")}
    fi = [p.get("cue_frac_improved") for p in P if p.get("cue_frac_improved") is not None]
    out["cue_frac_improved_p50"] = float(np.percentile(fi, 50)) if fi else float("nan")
    out["cue_frac_improved_p10"] = float(np.percentile(fi, 10)) if fi else float("nan")
    out["cue_mean_delta_p50"] = float(np.percentile(
        [p["cue_mean_delta"] for p in P if "cue_mean_delta" in p], 50)) if fi else float("nan")
    out["skips"] = {}
    for h in H:
        for k, v in (h.get("skips") or {}).items():
            out["skips"][k] = out["skips"].get(k, 0) + int(v)
    out["lift_hi_p50"] = float(np.percentile([p["lift_hi"] for p in P], 50))
    out["lift_neutral_p50"] = float(np.percentile([p["lift_neutral"] for p in P], 50))

    def per_house(fn):
        return [np.mean([fn(p) for p in h["pairs"]]) for h in H]

    for m in metrics:
        sign = 1.0 if m == "reached" else -1.0     # 正数统一表示"更好"
        blk = {"%s_%s" % (w, pol): float(np.mean([p["%s_%s" % (w, pol)][m]
                                                  for p in P]))
               for w in ("A", "C", "B") for pol in ("fbe", "sem")}
        blk["cue_effect_B_minus_C"] = _boot(
            per_house(lambda p: sign * (p["B_sem"][m] - p["C_sem"][m])), 1)
        blk["object_count_effect_C_minus_A"] = _boot(
            per_house(lambda p: sign * (p["C_sem"][m] - p["A_sem"][m])), 2)
        blk["total_B_minus_A"] = _boot(
            per_house(lambda p: sign * (p["B_sem"][m] - p["A_sem"][m])), 3)
        out[m] = blk
    return out


def _print(R, path):
    print("=" * 86)
    print("语义旋钮 · 提示增强（A 原始 / C 中性提示 / B 高lift提示）")
    print("=" * 86)
    if not R:
        print("[FAIL] 没有配对")
        return
    print("房子 %d 栋 / 配对 %d 条 ｜ 高lift 中位 %.2f ｜ 中性 中位 %.2f"
          % (R["n_houses"], R["n_pairs"], R["lift_hi_p50"], R["lift_neutral_p50"]))
    d = R["fbe_arms_max_abs_diff"]
    print("阴性对照：FBE 三臂最大差异 = %.10g   %s"
          % (d, "✅ 精确为 0" if d == 0 else "❌ **不为 0，先查 bug**"))
    cr = R["changed_rate"]
    print("处理强度：changed_rate  A=%.4f%%  C=%.4f%%  B=%.4f%%   （B 应明显高于 C）"
          % (100 * cr["A"], 100 * cr["C"], 100 * cr["B"]))
    print("闸门（处理前静态）：cue_frac_improved p10/p50 = %.3f / %.3f ｜ mean_delta p50 = %.3f"
          % (R.get("cue_frac_improved_p10", float("nan")),
             R.get("cue_frac_improved_p50", float("nan")),
             R.get("cue_mean_delta_p50", float("nan"))))
    sk = R.get("skips") or {}
    tot = R["n_pairs"] + sum(sk.values())
    print("弃用统计：%s ｜ 接受率 %.1f%%"
          % (sk, 100.0 * R["n_pairs"] / max(tot, 1)))
    for m in ("reached", "n_frontier_decisions", "path_len"):
        b = R[m]
        print("-" * 86)
        print("【%s】 A_sem=%.3f  C_sem=%.3f  B_sem=%.3f"
              % (m, b["A_sem"], b["C_sem"], b["B_sem"]))
        for lab, key in (("★ 提示效应 (B−C)  正数=语义更好", "cue_effect_B_minus_C"),
                         ("  物体数效应 (C−A)", "object_count_effect_C_minus_A"),
                         ("  合计 (B−A)", "total_B_minus_A")):
            mu, lo, hi = b[key]
            star = "  **CI不跨0**" if (lo > 0 or hi < 0) else ""
            print("    %-30s %+9.4f [%+9.4f, %+9.4f]%s" % (lab, mu, lo, hi, star))
    print("=" * 86)
    print("saved: %s" % path)


def do_merge(a):
    parts = sorted(glob.glob(os.path.join(a.out_dir, "g3b_cue_s*of*.json")))
    if not parts:
        print("[FAIL] %s 下没有分片产物" % a.out_dir)
        return 1
    houses, shas = [], set()
    for q in parts:
        with open(q, "r") as fh:
            d = json.load(fh)
        houses += d.get("houses", [])
        shas.add((d.get("report") or {}).get("semantic_prior_sha256"))
    if len(shas) > 1:
        print("[FAIL] 分片之间冻结先验 sha256 不一致：%s" % shas)
        return 1
    print("合并 %d 个分片 / %d 栋房子" % (len(parts), len(houses)))
    rep = analyse(houses)
    rep["frozen_policy"] = FROZEN
    rep["semantic_prior_sha256"] = shas.pop() if shas else None
    p = os.path.join(a.out_dir, "g3b_cue_merged.json")
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": houses}, fh,
                  ensure_ascii=False, indent=1, default=str)
    _print(rep, p)
    return 2 if rep.get("fbe_arms_max_abs_diff", 0) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=512)
    ap.add_argument("--n-per-house", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--k-cues", type=int, default=3)
    # 卡 16 · 处理强度闸门（v1 没有，这是 T3b 空转的结构性根因）
    ap.add_argument("--min-cue-contrast", type=float, default=0.05,
                    help="静态语义场被推高的采样位置占比下限；0 = 关闸门（退回 v1 行为）")
    ap.add_argument("--contrast-samples", type=int, default=256)
    ap.add_argument("--contrast-radius-m", type=float, default=CFC.NEIGHBORHOOD_M)
    ap.add_argument("--cue-lo-m", type=float, default=2.0)
    ap.add_argument("--cue-hi-m", type=float, default=8.0)
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--house-offset", type=int, default=0,
                    help="跳过前 N 个 house 文件（G3-v2 预注册要求换一批房子）")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    if a.merge:
        return do_merge(a)

    from .semantic_policy import Affinity, DEFAULT_TABLE
    affinity = Affinity.load()
    with open(DEFAULT_TABLE, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    print("冻结先验 sha256 %s ｜ 冻结策略 %s" % (sha[:8], FROZEN))

    per_shard = int(np.ceil(a.n_houses / max(a.n_shards, 1)))
    files = [f for f in sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
             if os.path.basename(f) != "manifest.json"]
    files = files[a.house_offset:]          # 预注册：与首次 G3 的房子不重叠
    files = [f for i, f in enumerate(files) if i % max(a.n_shards, 1) == a.shard]

    results, used = [], 0
    for f in files:
        if used >= per_shard:
            break
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue
        ex = export_house(house, cell=a.cell, furniture_blocks=not a.no_furniture)
        if float(ex["free"].sum()) * a.cell ** 2 < a.min_area_m2:
            continue
        try:
            r = study_house(house, os.path.basename(f), a, affinity)
        except Exception as exc:                        # noqa: BLE001
            r = {"house": os.path.basename(f), "skip": "error: %s" % exc}
        results.append(r)
        if "skip" not in r and r["n_paired"]:
            used += 1

    rep = analyse(results)
    rep["frozen_policy"] = FROZEN
    rep["semantic_prior_sha256"] = sha
    rep["params"] = vars(a)
    suffix = ("_s%02dof%02d" % (a.shard, a.n_shards)) if a.n_shards > 1 else ""
    p = os.path.join(a.out_dir, "g3b_cue%s.json" % suffix)
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": results}, fh,
                  ensure_ascii=False, indent=1, default=str)
    if a.n_shards > 1:
        print("分片 %d/%d 完成：%d 栋 / %d 配对 → %s"
              % (a.shard, a.n_shards, used,
                 sum(h.get("n_paired", 0) for h in results), p))
    else:
        _print(rep, p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
