#!/usr/bin/env python3
"""2×3 实验：{FBE, 冻结语义 π} × {原始 A, 安慰剂 C, 真 decoy B}。

一次实验同时回答三件事：

  **G3（final-test）**  在 A 臂上比 `_d13_v2safe` 与 FBE ——
                        这就是 D10 选项 C 要的一次性留出检验（生成世界是真·未见过）。
  **v7 的核心主张**     `(B−C)_semantic` vs `(B−C)_FBE` ——
                        人为制造的 decoy 上，语义 π 是缓解还是放大失败？
  **副作用对称性**      `(C−A)` 在两个策略上应当相近；墙本身不该偏向谁。

依赖卡 12 已验证的旋钮（框外 IoU=1.000000、命中率 88.6%、安慰剂 ratio_max=1.0000）
与卡 12 的建筑级结论（decoy 效应在 reached / 决策数上 CI 不跨 0）。

⚠ 语义传感器**必须**用 `holodeck_rollout.make_generated_world_sensor`（见卡 13 T1 的抽取），
不要在这里重写一份 —— A1 那次目标泄漏就是因为生成世界的传感器和 HM3D 的各写了一份。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.exp_knob_policy_2x3 \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 500 --n-per-house 10 \\
      --min-area-m2 100 --seed 0 \\
      --out-dir "$NAVFORGE_WORK/g3_g4_2x3"

退出码 0 = 跑完；1 = 没有配对。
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
from .knob_wall_targeted import (KEYS, iou_outside, try_placebo, try_targeted)
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import make_detector

# 冻结口径（卡 9 T1）：selection=semantic_v3, aggregation=max, alpha=1, 无几何门控
FROZEN = {"selection": "semantic_v3", "semantic_aggregation": "max",
          "semantic_alpha": 1.0, "semantic_gate_m": 1e9}

# 卡 14B T2：打了提速补丁的 reference_body 才有 fast_geodesic（无向图换源 + 免折线，
# 实测 3.4x，数值扰动 <1e-13 m）。没打补丁的旧版本自动退回原路径，结果口径不变。
import inspect as _inspect                                            # noqa: E402
FAST_GEO = ({"fast_geodesic": True}
            if "fast_geodesic" in _inspect.signature(decision_regrets).parameters
            else {})


def load_affinity():
    from .semantic_policy import Affinity, DEFAULT_TABLE
    aff = Affinity.load()
    with open(DEFAULT_TABLE, "rb") as fh:
        return aff, hashlib.sha256(fh.read()).hexdigest()


def run_policy(pf, ex, ep, oracle_geo, policy, affinity):
    """在给定世界上跑一条 episode。policy ∈ {'fbe','sem'}。"""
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
    keys = KEYS + ("n_semantic_decisions", "n_semantic_changed_decisions")
    return {k: out.get(k) for k in keys}


def study_house(house, name, args, affinity):
    ex = export_house(house, cell=args.cell,
                      furniture_blocks=not args.no_furniture)
    pf0 = to_pathfinder(ex, seed=args.seed)
    rng = np.random.RandomState(args.seed)
    eps = build_episodes(ex, pf0, n_per_house=args.n_per_house, seed=args.seed)
    from .pathfinder_api import GridPathfinder

    rows, n_skip = [], 0
    for ep in eps:
        t = try_targeted(ex, pf0, ep, args.gap_m, args.min_ratio,
                         (2.0, 3.0, 4.0, 6.0), (0.5, 0.4, 0.6, 0.3, 0.7))
        if t is None:
            n_skip += 1
            continue
        g_real, seg_real, ratio, nch, pf_real, d0, d1 = t
        pl = try_placebo(ex, pf0, ep, seg_real, nch, rng)
        if pl is None:
            n_skip += 1
            continue
        g_pl, _seg_pl, ratio_pl, _nch_pl, pf_pl = pl

        cell = {}
        for world, pf, oracle, freegrid in (("A", pf0, d0, ex["free"]),
                                            ("C", pf_pl, d0 * ratio_pl, g_pl),
                                            ("B", pf_real, d1, g_real)):
            ex_w = dict(ex, free=freegrid)     # objects 不变，只换栅格
            for pol in ("fbe", "sem"):
                cell["%s_%s" % (world, pol)] = run_policy(
                    pf, ex_w, ep, oracle, pol, affinity)
        cell.update({"category": ep["category"], "ratio_real": float(ratio),
                     "ratio_placebo": float(ratio_pl),
                     "iou_outside_real": float(iou_outside(ex["free"], g_real)),
                     "iou_outside_placebo": float(iou_outside(ex["free"], g_pl))})
        rows.append(cell)
    return {"house": name, "n_episodes": len(eps), "n_paired": len(rows),
            "n_skip": n_skip, "pairs": rows}


def _boot(v, seed=0, n=8000):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.RandomState(seed)
    idx = r.randint(0, len(v), size=(n, len(v)))
    b = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyse(results, metrics=("reached", "n_frontier_decisions", "path_len")):
    """全部对比都以**建筑**为独立单位（项目一贯纪律）。"""
    H = [h for h in results if "skip" not in h and h["n_paired"]]
    if not H:
        return {}
    out = {"n_houses": len(H), "n_pairs": sum(h["n_paired"] for h in H)}

    def per_house(fn):
        return [np.mean([fn(p) for p in h["pairs"]]) for h in H]

    for m in metrics:
        blk = {}
        # 六格均值
        for w in ("A", "C", "B"):
            for pol in ("fbe", "sem"):
                k = "%s_%s" % (w, pol)
                blk[k] = float(np.mean([p[k][m] for h in H for p in h["pairs"]]))
        # G3：原始世界上语义 π vs FBE（正数 = 语义更好；对 reached 是越大越好，
        #      对决策数/路长是越小越好，故按指标定号）
        sign = 1.0 if m == "reached" else -1.0
        g3 = per_house(lambda p: sign * (p["A_sem"][m] - p["A_fbe"][m]))
        # decoy 效应（各策略自己的 B−C）
        dc_f = per_house(lambda p: p["B_fbe"][m] - p["C_fbe"][m])
        dc_s = per_house(lambda p: p["B_sem"][m] - p["C_sem"][m])
        # v7 主张：语义 π 是否缓解了 decoy 造成的退化
        inter = per_house(lambda p: (p["B_sem"][m] - p["C_sem"][m])
                          - (p["B_fbe"][m] - p["C_fbe"][m]))
        # 副作用对称性
        se_f = per_house(lambda p: p["C_fbe"][m] - p["A_fbe"][m])
        se_s = per_house(lambda p: p["C_sem"][m] - p["A_sem"][m])
        blk.update({
            "G3_sem_minus_fbe_on_A": _boot(g3, 1),
            "decoy_fbe_B_minus_C": _boot(dc_f, 2),
            "decoy_sem_B_minus_C": _boot(dc_s, 3),
            "interaction_sem_minus_fbe": _boot(inter, 4),
            "side_effect_fbe_C_minus_A": _boot(se_f, 5),
            "side_effect_sem_C_minus_A": _boot(se_s, 6),
        })
        out[m] = blk
    r = np.array([p["ratio_real"] for h in H for p in h["pairs"]])
    rp = np.array([p["ratio_placebo"] for h in H for p in h["pairs"]])
    out["knob"] = {
        "hit_rate": float((r > 1.2).mean()),
        "ratio_real_p50": float(np.percentile(r, 50)),
        "ratio_placebo_max": float(rp.max()),
        "iou_outside_real_min": float(min(p["iou_outside_real"]
                                          for h in H for p in h["pairs"])),
        "iou_outside_placebo_min": float(min(p["iou_outside_placebo"]
                                             for h in H for p in h["pairs"])),
    }
    return out


def _print_report(R, path):
    print("=" * 88)
    print("2×3 · {FBE, 冻结语义 π} × {A 原始, C 安慰剂, B decoy}")
    print("=" * 88)
    if not R:
        print("[FAIL] 没有配对")
        return
    k = R["knob"]
    print("房子 %d 栋 / 配对 %d 条 ｜ 命中率 %.1f%% ｜ 真墙 p50=%.3f ｜ "
          "安慰剂 max=%.4f ｜ 框外 IoU min 真/安=%.6f/%.6f"
          % (R["n_houses"], R["n_pairs"], 100 * k["hit_rate"],
             k["ratio_real_p50"], k["ratio_placebo_max"],
             k["iou_outside_real_min"], k["iou_outside_placebo_min"]))
    for m in ("reached", "n_frontier_decisions", "path_len"):
        b = R[m]
        print("-" * 88)
        print("【%s】 A_fbe=%.3f A_sem=%.3f ｜ C_fbe=%.3f C_sem=%.3f ｜ "
              "B_fbe=%.3f B_sem=%.3f"
              % (m, b["A_fbe"], b["A_sem"], b["C_fbe"], b["C_sem"],
                 b["B_fbe"], b["B_sem"]))
        for lab, key in (("G3 语义−FBE（原始世界，正数=语义更好）", "G3_sem_minus_fbe_on_A"),
                         ("decoy 效应 · FBE  (B−C)", "decoy_fbe_B_minus_C"),
                         ("decoy 效应 · 语义  (B−C)", "decoy_sem_B_minus_C"),
                         ("★ 交互 (B−C)_sem −(B−C)_fbe", "interaction_sem_minus_fbe"),
                         ("副作用 · FBE (C−A)", "side_effect_fbe_C_minus_A"),
                         ("副作用 · 语义 (C−A)", "side_effect_sem_C_minus_A")):
            mu, lo, hi = b[key]
            star = "  **CI不跨0**" if (lo > 0 or hi < 0) else ""
            print("    %-34s %+9.4f [%+9.4f, %+9.4f]%s" % (lab, mu, lo, hi, star))
    print("=" * 88)
    print("判读：G3 看第一行（A 臂）；v7 主张看 ★ 交互行；副作用两行应当相近。")
    print("saved: %s" % path)


def do_merge(a):
    """把各分片的 houses 拼起来，重跑 analyse（统计口径与单进程完全一致）。"""
    parts = sorted(glob.glob(os.path.join(a.out_dir, "g3_g4_2x3_s*of*.json")))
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
    rep["n_shards_merged"] = len(parts)
    p = os.path.join(a.out_dir, "g3_g4_2x3_merged.json")
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": houses}, fh,
                  ensure_ascii=False, indent=1, default=str)
    _print_report(rep, p)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=500)
    ap.add_argument("--n-per-house", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--gap-m", type=float, default=0.9)
    ap.add_argument("--min-ratio", type=float, default=1.2)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--out-dir", required=True)
    # 2026-08-04：单进程 500 栋约 50 小时。房子之间完全独立 ⇒ 按文件序号取模分片，
    # 32 片并行约 10 分钟。合并只是把各片的 houses 拼起来再跑 analyse()。
    ap.add_argument("--house-offset", type=int, default=0,
                    help="跳过前 N 个 house 文件（G3-v2 预注册要求换一批房子）")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true",
                    help="不跑实验，只合并 --out-dir 下的分片产物并出报告")
    a = ap.parse_args()

    if a.merge:
        return do_merge(a)

    os.makedirs(a.out_dir, exist_ok=True)
    affinity, sha = load_affinity()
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
            if used % 25 == 0 or used <= 3:
                print("  [%3d] %-22s 配对 %2d/%2d" %
                      (used, r["house"][:22], r["n_paired"], r["n_episodes"]))

    rep = analyse(results)
    rep["frozen_policy"] = FROZEN
    rep["semantic_prior_sha256"] = sha
    rep["params"] = vars(a)
    suffix = ("_s%02dof%02d" % (a.shard, a.n_shards)) if a.n_shards > 1 else ""
    p = os.path.join(a.out_dir, "g3_g4_2x3%s.json" % suffix)
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": results}, fh,
                  ensure_ascii=False, indent=1, default=str)

    _print_report(rep, p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
