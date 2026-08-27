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
import re
from collections import Counter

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
    "max_stuck_p999": 20,         # v3 ⑤：p99.9 闸门，现行 p99 下 max=108 能过关
    "max_stuck_gt_10_rate": 0.01, # v3 ⑤：stuck>10 的 episode 占比上限
    # v3 ⑤ 绝对上限 —— 百分位闸门看不见单条灾难（6753 条里的 1 条 = 0.015%）。
    # 阈值 30 来自经验：FBE arm (HM3D 121栋) max=16, ProcTHOR FBE max=17。
    # _d8v2_sem 的 max=108 在此阈值下必定 FAIL。
    "max_stuck_abs": 30,
    "min_advance_m_per_decision": 0.30,   # 每决策净推进中位；打转时 →0，正常 ~0.85
    "min_found_rate": 0.70,
}


def load_shards(out_dir, tag):
    """收集 census_semantic_regret<tag>_sXXofYY.json（无分片时收单文件）。

    ⚠ **必须精确匹配 tag**，不能只靠 glob。踩过的坑（2026-07-30）：
      glob `..._d8_sem_s*of*.json` 会把 `..._d8_sem_starved_s00of24.json` 也吃进来
      （`_s` 匹配 `_s`、`*` 吞掉 `tarved_s00`）——于是"语义臂"混进了作废的饿死版，
      episode 数直接翻倍成 13478，而对照臂只有 6739。**两臂样本量不等却不报错**，
      正是本项目反复吃亏的那类"看着对、实则脏"的合并。
      现在用正则钉死分片后缀：tag 之后只能是 `_s<数字>of<数字>.json` 或直接 `.json`。
    """
    pat = re.compile(r"^census_semantic_regret" + re.escape(tag)
                     + r"(_s\d+of\d+)?\.json$")
    try:
        names = sorted(os.listdir(out_dir))
    except OSError:
        names = []
    files = [os.path.join(out_dir, n) for n in names if pat.match(n)]
    rows, metas = [], []
    for f in files:
        with open(f, "r") as fh:
            d = json.load(fh)
        rows += d.get("rows", [])
        if d.get("meta"):
            metas.append(d["meta"])
    return rows, metas, files


def validate_shards(tag, metas, files):
    """验证分片集合完整且同批。

    只看 episode 总数不够：两臂都漏同一片时数量仍可能相等，比较照样是脏的。
    """
    errors = []
    if not files:
        return ["tag %r 没有任何产物" % tag]

    shard_pat = re.compile(
        r"^census_semantic_regret" + re.escape(tag)
        + r"_s(\d+)of(\d+)\.json$")
    parsed = [shard_pat.match(os.path.basename(f)) for f in files]
    sharded = [m for m in parsed if m is not None]
    if sharded and len(sharded) != len(files):
        errors.append("同时存在分片与非分片产物")
    if sharded:
        totals = {int(m.group(2)) for m in sharded}
        if len(totals) != 1:
            errors.append("分片总数不一致: %s" % sorted(totals))
        else:
            total = next(iter(totals))
            got = [int(m.group(1)) for m in sharded]
            if len(got) != len(set(got)):
                errors.append("有重复分片: %s" % got)
            missing = sorted(set(range(total)) - set(got))
            extra = sorted(set(got) - set(range(total)))
            if missing:
                errors.append("缺分片: %s" % missing)
            if extra:
                errors.append("非法分片号: %s" % extra)

    # 同一 tag 内这些元数据必须一致；selection 是 tag 的身份，也一并钉死。
    fields = ("semantics", "selection", "semantic_alpha", "holdout_only",
              "policy_schema", "executor_name", "executor_version",
              "semantic_range_m", "semantic_prior_sha256",
              "n_per_scene", "seed", "n_shards", "hm3d_split")
    for k in fields:
        vals = {json.dumps(m.get(k), sort_keys=True) for m in metas}
        if len(vals) > 1:
            errors.append("meta.%s 不一致: %s" % (k, sorted(vals)))

    if sharded and len(metas) != len(files):
        errors.append("有产物缺 meta: files=%d metas=%d" % (len(files), len(metas)))
    return errors


def episode_key(row):
    """配对实验的 episode 身份；策略改变不得改变这四项。"""
    def vec(name):
        return tuple(round(float(x), 5) for x in (row.get(name) or []))
    return (str(row.get("scene", "")), str(row.get("category", "")),
            vec("start"), vec("goal"))


def validate_pairing(rows_a, rows_b):
    """逐条验证两臂 episode 多重集合相同，而不只是数量相同。"""
    ca = Counter(episode_key(r) for r in rows_a)
    cb = Counter(episode_key(r) for r in rows_b)
    if ca == cb:
        return []
    only_a = list((ca - cb).items())[:3]
    only_b = list((cb - ca).items())[:3]
    return ["episode 身份不配对: only_A=%s only_B=%s" % (only_a, only_b)]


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
    s999 = float(np.percentile(stuck, 99.9))         # v3 ⑤ 尾部闸门
    advm = float(np.median(adv))

    # v3 ⑤ 尾部闸门：stuck>10 计数 + per-building worst-20
    n_stuck_gt_10 = int((stuck > 10).sum())
    building = np.array([str(r.get("scene", "")).split("#")[0] for r in rows])
    # 按建筑聚合 stuck 最大值
    bld_max = {}
    for b, s in zip(building, stuck):
        bld_max[b] = max(bld_max.get(b, 0), s)
    worst_buildings = sorted(bld_max.items(), key=lambda x: -x[1])[:20]

    checks = [
        ("卡停 p99 <= %d（EXP-041 死循环指纹）" % HEALTH["max_stuck_p99"],
         s99 <= HEALTH["max_stuck_p99"], "p99=%.0f max=%.0f" % (s99, stuck.max())),
        # v3 ⑤：绝对上限 —— 百分位闸门抓不住单条灾难
        ("卡停 max <= %d（v3 绝对上限，单条灾难必须拦住）" % HEALTH["max_stuck_abs"],
         float(stuck.max()) <= HEALTH["max_stuck_abs"],
         "max=%.0f" % stuck.max()),
        # v3 ⑤：p99.9 闸门 — 现行 p99 闸门下 max=108 能大摇大摆过关
        ("卡停 p99.9 <= %d（v3 尾部闸门）" % HEALTH.get("max_stuck_p999", 20),
         s999 <= HEALTH.get("max_stuck_p999", 20),
         "p99.9=%.0f" % s999),
        # v3 ⑤：stuck>10 的 episode 占比不得超过 1%
        ("stuck>10 占比 <= %.1f%%（v3 尾部闸门）" % (100 * HEALTH.get("max_stuck_gt_10_rate", 0.01)),
         (n_stuck_gt_10 / max(len(rows), 1)) <= HEALTH.get("max_stuck_gt_10_rate", 0.01),
         "%d/%d (%.1f%%)" % (n_stuck_gt_10, len(rows),
                             100 * n_stuck_gt_10 / max(len(rows), 1))),
        ("每决策净推进中位 >= %.2f m（打转时→0）" % HEALTH["min_advance_m_per_decision"],
         advm >= HEALTH["min_advance_m_per_decision"], "%.2f m" % advm),
        ("找到率 >= %.0f%%" % (100 * HEALTH["min_found_rate"]),
         fr >= HEALTH["min_found_rate"], "%.1f%%" % (100 * fr)),
    ]
    return {"ok": all(c[1] for c in checks), "checks": checks,
            "n_episodes": len(rows), "n_decisions": int(nd.sum()),
            "decisions_median": float(np.median(nd)),
            "decisions_p99": float(np.percentile(nd, 99)),
            "stuck_p99": s99, "stuck_p999": s999,      # v3 ⑤
            "stuck_max": float(stuck.max()),
            "stuck_gt_10_count": n_stuck_gt_10,          # v3 ⑤
            "per_building_worst20": [{"building": b, "max_stuck": int(s)}
                                     for b, s in worst_buildings],   # v3 ⑤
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
        sizes = {}
        batches = {}
        failed = False
        for t in a.compare:
            rows, metas, files = load_shards(a.out, t)
            d = describe(rows)
            h = health(rows)
            shard_errors = validate_shards(t, metas, files)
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
            sizes[t] = (d.get("n_episodes"), len(files))
            batches[t] = rows
            if shard_errors:
                failed = True
                for e in shard_errors:
                    print("  [FAIL] 分片闸门: %s" % e)
            if not h.get("ok", False):
                failed = True
                print("  [FAIL] 执行体健康闸门未通过")

        # 配对设计的硬闸门：两臂 episode 数不等 ⇒ 合并错了或某臂没跑完。
        # 不拦的话会得到一个"看着能读、其实不可比"的对照表（2026-07-30 踩过）。
        ns = [v[0] for v in sizes.values()]
        if len(set(ns)) > 1:
            print("\n⚠⚠ 两臂 episode 数不相等 %s —— **这个对比不成立**。"
                  % {k: v[0] for k, v in sizes.items()})
            print("   常见原因：tag 前缀撞车把别的批次混了进来；或某臂分片没跑完。")
            failed = True

        ta, tb = a.compare
        pair_errors = validate_pairing(batches.get(ta, []), batches.get(tb, []))
        if pair_errors:
            failed = True
            for e in pair_errors:
                print("  [FAIL] 配对闸门: %s" % e)
        else:
            print("\n[PASS] episode 身份逐条配对（scene/category/start/goal 多重集合一致）")
        return 1 if failed else 0

    rows, metas, files = load_shards(a.out, a.tag)
    print("合并 %d 个分片文件 → %d 条 episode" % (len(files), len(rows)))
    shard_errors = validate_shards(a.tag, metas, files)
    if shard_errors:
        for e in shard_errors:
            print("  [FAIL] 分片闸门: %s" % e)
        return 1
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
