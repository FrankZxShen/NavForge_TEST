#!/usr/bin/env python3
# stage_a/census_merge.py — 合并分片普查产物 + 执行体健康度体检 + 两批普查对比
#
# 为什么需要它：
#   `semantic_task --n-shards N` 把 181 栋分给 N 个进程（~27 s/栋，单进程要 80 分钟，
#   32 片 3 分钟）。每片写自己的 json，这里合并成一份，并**当场判执行体健康度**——
#   EXP-041 的三处缺陷全部是"不报错、只污染统计"，闸门是唯一能早期抓住它们的东西。
#   指纹用**卡停次数 + 每决策净推进**，不用决策数（为什么见下方 HEALTH 注释）。
#
# `--compare A B` 用于 MIGRATION §3.5 要求的**缺陷①记账**：同一批场景、同一 seed、
#   只有执行体版本不同的两份普查，量化缺陷①把结论挪动了多少。

from __future__ import print_function

import os
import json
import glob

import numpy as np


# 执行体健康度阈值
#
# ⚠ 别拿"决策数"当打转的指纹（我第一版就错在这）。
#   合成 DSL 世界里决策数 ≤36，于是很自然会想设个 p99≤60 的闸门。但真实 HM3D
#   建筑大得多，实测 p99=123、max=131 —— 与修复前那条病态 episode 的 131 撞了个正着，
#   闸门当场误报。逐条查过：这些高决策 episode **卡停中位数 0、最大 1**，
#   **每次决策的净推进 0.85 m，与低决策组的 0.84 m 无差别**。它们只是大房子里
#   诚实的长搜索（找到率 52% vs 94%），不是打转。
#
# 真正的指纹是**卡停次数**与**每决策净推进**（EXP-041 修复前：单条 episode
# 130 次卡停、净位移 0、400 步预算全废）。两者都与房子大小无关，所以可以设死阈值。
HEALTH = {
    "max_stuck_p99": 10,          # 卡停 p99；修复后实测 1，修复前单条就有 130
    "min_advance_m_per_decision": 0.30,   # 每决策净推进中位；打转时 →0，正常 ~0.85
    "min_found_rate": 0.70,
}


def load_shards(out_dir, tag):
    """收集 census_semantic_regret<tag>_sXXofYY.json（无分片时收单文件）。"""
    pats = [os.path.join(out_dir, "census_semantic_regret%s_s*of*.json" % tag),
            os.path.join(out_dir, "census_semantic_regret%s.json" % tag)]
    files = []
    for p in pats:
        files += sorted(glob.glob(p))
    rows, metas = [], []
    for f in files:
        with open(f, "r") as fh:
            d = json.load(fh)
        rows += d.get("rows", [])
        if d.get("meta"):
            metas.append(d["meta"])
    return rows, metas, files


def health(rows):
    """执行体健康度 —— 不是科学结论，是"这批数据能不能用"的体检。"""
    if not rows:
        return {"ok": False, "why": "no rows"}

    def col(k):
        return np.array([float(r.get(k) or 0.0) for r in rows], dtype=float)

    nd = col("n_decisions")
    if not nd.any():
        nd = np.array([len(r.get("decision_regrets", [])) for r in rows], dtype=float)
    stuck = col("n_stuck_events")
    adv = col("path_len") / np.maximum(nd, 1.0)     # 每决策净推进 (m)
    fr = float(np.array([bool(r.get("reached")) for r in rows], dtype=float).mean())

    s99 = float(np.percentile(stuck, 99))
    advm = float(np.median(adv))
    checks = [
        ("卡停 p99 <= %d（EXP-041 死循环指纹）" % HEALTH["max_stuck_p99"],
         s99 <= HEALTH["max_stuck_p99"], "p99=%.0f max=%.0f" % (s99, stuck.max())),
        ("每决策净推进中位 >= %.2f m（打转时→0）" % HEALTH["min_advance_m_per_decision"],
         advm >= HEALTH["min_advance_m_per_decision"], "%.2f m" % advm),
        ("找到率 >= %.0f%%" % (100 * HEALTH["min_found_rate"]),
         fr >= HEALTH["min_found_rate"], "%.1f%%" % (100 * fr)),
    ]
    return {"ok": all(c[1] for c in checks), "checks": checks,
            "n_episodes": len(rows), "n_decisions": int(nd.sum()),
            "decisions_median": float(np.median(nd)),
            "decisions_p99": float(np.percentile(nd, 99)),
            "stuck_p99": s99, "stuck_max": float(stuck.max()),
            "advance_m_per_decision": advm, "found_rate": fr}


def describe(rows):
    """普查的描述性摘要（不设阈值、不判过关 —— 判过关是 verify_predictions 的事）。"""
    if not rows:
        return {}
    def col(k):
        v = [r.get(k) for r in rows if r.get(k) is not None]
        return np.array([float(x) for x in v], dtype=float) if v else np.array([])
    out = {"n_episodes": len(rows),
           "n_scenes": len(set(r.get("scene", "") for r in rows)),
           "n_decisions": int(sum(len(r.get("decision_regrets", [])) for r in rows))}
    for k in ("total_regret_m", "spl", "path_ratio"):
        c = col(k)
        if len(c):
            out[k] = {"mean": float(np.nanmean(c)), "median": float(np.nanmedian(c))}
    # 决策级 regret 的分布：旋钮词汇表要从这里长出来（D6 第③条）
    dr = np.array([float(d["regret_m"]) for r in rows
                   for d in r.get("decision_regrets", [])
                   if isinstance(d, dict) and d.get("regret_m") is not None])
    if len(dr):
        out["decision_regret_m"] = {
            "n": int(len(dr)), "mean": float(dr.mean()),
            "median": float(np.median(dr)),
            "p90": float(np.percentile(dr, 90)),
            "frac_positive": float((dr > 0.5).mean()),
        }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="合并分片普查 + 健康体检 + 两批对比")
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")), "stage_a"))
    ap.add_argument("--tag", default="", help="要合并的普查 tag")
    ap.add_argument("--save", default=None, help="合并后写到哪（默认 <tag>_merged.json）")
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"), default=None,
                    help="对比两批普查（缺陷①记账用）")
    a = ap.parse_args()

    if a.compare:
        for t in a.compare:
            rows, _, files = load_shards(a.out, t)
            d = describe(rows)
            h = health(rows)
            print("=== %s ===  (%d 个分片文件)" % (t or "<no tag>", len(files)))
            print("  episodes=%s decisions=%s 找到率=%.1f%% 卡停p99=%.0f/max=%.0f 每决策推进=%.2fm"
                  % (d.get("n_episodes"), d.get("n_decisions"),
                     100 * h.get("found_rate", float("nan")),
                     h.get("stuck_p99", float("nan")),
                     h.get("stuck_max", float("nan")),
                     h.get("advance_m_per_decision", float("nan"))))
            print("  SPL 中位=%.3f  path_ratio 中位=%.2f"
                  % (d.get("spl", {}).get("median", float("nan")),
                     d.get("path_ratio", {}).get("median", float("nan"))))
            if "decision_regret_m" in d:
                r = d["decision_regret_m"]
                print("  决策级 regret: 中位=%.2fm p90=%.2fm 有损占比=%.1f%%"
                      % (r["median"], r["p90"], 100 * r["frac_positive"]))
        return

    rows, metas, files = load_shards(a.out, a.tag)
    print("合并 %d 个分片文件 → %d 条 episode" % (len(files), len(rows)))
    d = describe(rows)
    h = health(rows)
    print("\n--- 执行体健康度（EXP-041 缺陷的早期告警）---")
    for name, ok, val in h.get("checks", []):
        print("  [%s] %-40s %s" % ("PASS" if ok else "FAIL", name, val))
    print("  → %s" % ("健康，可用于后续统计" if h["ok"]
                      else "⚠ 不健康：先查执行体，不要拿这批数做结论"))
    print("\n--- 描述性摘要 ---")
    print(json.dumps(d, ensure_ascii=False, indent=2))

    p = a.save or os.path.join(a.out, "census_semantic_regret%s_merged.json" % a.tag)
    with open(p, "w") as fh:
        json.dump({"n": len(rows), "meta": metas, "summary": d, "health": h,
                   "rows": rows}, fh, ensure_ascii=False, default=str)
    print("\nsaved: %s" % p)
    return 0 if h["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
