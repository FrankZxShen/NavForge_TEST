#!/usr/bin/env python3
"""a3'' 靶子取样：从 2×3 的配对里挑出「先验过时」最严重 / 最反例的 episode。

# 这是干什么的

卡 14B 测出：插入 decoy 后语义 π 比 FBE **退化更多**（★ 交互三指标一致为负，
且有剂量-反应）。机制假设是 —— **区域共现先验预测的是"目标在哪种房型"，
而一堵墙不改变任何房间的房型 ⇒ 先验照旧指向原方向、路却变长了。**

要让 Agent 从中长出判据「语义先验何时过时」（idea §9.2 的 a3''），
第一步是把**最有诊断力的样本**挑出来。本脚本只做这一步，**零算力、只读 JSON**。

# 每条 episode 的"过时伤害"怎么算

    harm(episode) = [B_sem − C_sem] − [B_fbe − C_fbe]        （逐 episode 的交互贡献）

对决策数/路长，harm > 0 = 语义在这条 decoy 上比 FBE 更差；对 reached 反号。
真墙 B 与安慰剂 C **只差那一堵起作用的墙**，所以 harm 已经把"墙本身碍事"扣掉了。

# ⚠ 三条纪律

1. 本脚本的输出是**设计期的诊断素材**，**不是**任何统计结论。排序本身是事后的。
2. 挑出来的样本**不得**回头用于确证——确证必须在**新房子**上重新预注册。
3. 同时输出 `harm` 最大与**最小**（语义反而更好）两端，防止 Agent 只看一边编故事。

用法：

    python -m tools.stage_a.extract_stale_cases \\
      --merged <g3_g4_2x3_merged.json> --top 40 --out cases.json
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

METRIC_SIGN = {"n_frontier_decisions": +1.0, "path_len": +1.0, "reached": -1.0}
# +1 ⇒ 该指标上"越大越差"，harm 直接取交互项；reached 越大越好，故反号。


def harm_of(pair, metric):
    s = METRIC_SIGN[metric]
    return s * ((pair["B_sem"][metric] - pair["C_sem"][metric])
                - (pair["B_fbe"][metric] - pair["C_fbe"][metric]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merged", required=True, help="g3_g4_2x3_merged.json")
    ap.add_argument("--metric", default="n_frontier_decisions",
                    choices=sorted(METRIC_SIGN))
    ap.add_argument("--top", type=int, default=40, help="两端各取多少条")
    ap.add_argument("--min-ratio", type=float, default=1.2,
                    help="只看真的造出绕行的 episode")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    with open(a.merged, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    H = [h for h in d["houses"] if "skip" not in h and h.get("n_paired")]

    cases = []
    for h in H:
        for i, p in enumerate(h["pairs"]):
            if float(p.get("ratio_real", 0.0)) < a.min_ratio:
                continue
            cases.append({
                "house": h["house"], "pair_index": i,
                "category": p.get("category"),
                "ratio_real": round(float(p["ratio_real"]), 4),
                "ratio_placebo": round(float(p["ratio_placebo"]), 6),
                "harm": round(float(harm_of(p, a.metric)), 4),
                "sem_changed_A": p["A_sem"].get("n_semantic_changed_decisions"),
                "sem_changed_B": p["B_sem"].get("n_semantic_changed_decisions"),
                "reached": {k: p[k]["reached"] for k in
                            ("A_fbe", "A_sem", "C_fbe", "C_sem", "B_fbe", "B_sem")},
                a.metric: {k: round(float(p[k][a.metric]), 3) for k in
                           ("A_fbe", "A_sem", "C_fbe", "C_sem", "B_fbe", "B_sem")},
            })
    if not cases:
        print("[FAIL] 没有符合 --min-ratio 的配对")
        return 2

    cases.sort(key=lambda c: c["harm"])
    worst = cases[-a.top:][::-1]          # 语义被 decoy 坑得最惨
    best = cases[:a.top]                  # 语义在 decoy 下反而更好（反例）
    hv = np.array([c["harm"] for c in cases], dtype=float)

    print("=" * 84)
    print("指标 %s ｜ 符合绕行门槛的配对 %d 条 ｜ 房子 %d 栋"
          % (a.metric, len(cases), len({c["house"] for c in cases})))
    print("harm 分布：均值 %+.3f ｜ p10 %+.3f ｜ p50 %+.3f ｜ p90 %+.3f ｜ >0 占比 %.1f%%"
          % (hv.mean(), *np.percentile(hv, [10, 50, 90]), 100 * (hv > 0).mean()))
    print("-" * 84)
    print("【语义被坑最惨的 %d 条】" % len(worst))
    for c in worst[:12]:
        print("  %-20s #%-3d %-16s 绕行 %.2f  harm %+7.2f  语义改变 A/B = %s/%s"
              % (c["house"], c["pair_index"], c["category"], c["ratio_real"],
                 c["harm"], c["sem_changed_A"], c["sem_changed_B"]))
    print("【语义反而更好的 %d 条（反例，必须一起看）】" % len(best))
    for c in best[:6]:
        print("  %-20s #%-3d %-16s 绕行 %.2f  harm %+7.2f"
              % (c["house"], c["pair_index"], c["category"], c["ratio_real"], c["harm"]))

    # 类别层面的粗线索（仅供 Agent 起假设用，不是结论）
    byc = collections.defaultdict(list)
    for c in cases:
        byc[c["category"]].append(c["harm"])
    rows = sorted(((k, float(np.mean(v)), len(v)) for k, v in byc.items() if len(v) >= 50),
                  key=lambda r: -r[1])
    print("-" * 84)
    print("按目标类别的平均 harm（n≥50，**只是线索，不是结论**）：")
    for k, m, n in rows[:8]:
        print("   %-18s %+6.3f  (n=%d)" % (k, m, n))
    print("   ...")
    for k, m, n in rows[-4:]:
        print("   %-18s %+6.3f  (n=%d)" % (k, m, n))
    print("=" * 84)
    print("下一步：对上面两端的 case 用 --log-decisions 重放，拿到每个决策点的候选、"
          "语义乘子与 oracle 代价，才是 Agent 能诊断的证据（卡 17）。")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"metric": a.metric, "min_ratio": a.min_ratio,
                       "n_cases": len(cases),
                       "harm_mean": float(hv.mean()),
                       "harm_pct_positive": float((hv > 0).mean()),
                       "worst": worst, "best": best,
                       "by_category": [{"category": k, "harm_mean": m, "n": n}
                                       for k, m, n in rows]},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
