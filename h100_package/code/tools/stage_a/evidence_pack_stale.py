#!/usr/bin/env python3
"""a3'' 证据包：「语义先验何时过时」—— 供**设计期** Agent 诊断 → 编译。

# 靶子（idea.md §9.2 a3''）

卡 14B 测出：插入 decoy 后语义 π 比 FBE **退化更多**（★ 交互四指标一致为负、
且有剂量-反应）。机制假设是「区域共现先验预测房型，而墙不改变房型 ⇒ 先验成为过时情报」。
要把它变成**可冻结的判据 + 可执行的生成规格**，得让 Agent 看**决策点级**的证据。

本模块把 `replay_2x3_case` 产出的 `a3_cases.json` 转成规程 `a3_protocol.md` 要求的包。

# 三条治理红线（照 a3_protocol §1，一条不许破）

| # | 红线 | 本模块的实现处 |
|---|---|---|
| **G1** | Agent 只在设计期出现，判据冻结后运行期零 agent | 本模块只产出**只读证据**，不进任何测量回路 |
| **G2** | **Agent 的判断绝不充当失败真值** | `regret_m` / `oracle_cost_m` 是模拟器实跑 + 全图 oracle 事后算的**既成事实**；写进 `hard_rules_for_the_reader` |
| **G3** | **留出建筑绝不进包** | 按 **house** 切分 calib / holdout，`assert` 零泄漏 |

# 包里怎么分「决策时可观测」与「事后 oracle」

这条分界是闸门的地基（`agent_diagnose.OBSERVABLE_AT_DECISION`）——用 oracle 量去定义
"签名"，等于拿答案定义问题，机制就不可证伪了。

| 字段 | 决策时可观测？ | 含义 |
|---|---|---|
| `path_distance_to_frontier_m` | ✅ | 部分图上到该候选的规划代价 |
| `semantic_multiplier` / `semantic_lift` | ✅ | 先验给这个方向的加权 / 原始 lift |
| `semantic_n_near` | ✅ | 该 frontier 5 m 内看见几件已知类别物体 |
| `n_seen_semantic_objects` | ✅ | 此刻累计看见多少件 |
| `true_cost_to_goal_m` | ❌ | 事后 oracle |
| `regret_m` / `was_best` | ❌ | 事后 oracle |

# 正负例都要给

只给"语义把事情搞砸了"的样本，Agent 一定会编出一条"语义总是坏的"规则。
所以包里**同时给**：语义改变了选择且**亏很多**的（`hurt`），
以及语义改变了选择却**几乎没亏**的（`fine`）。判据要能把两者分开才算有内容。

用法：

    python -m tools.stage_a.evidence_pack_stale --selftest
    python -m tools.stage_a.evidence_pack_stale \\
      --cases "$NAVFORGE_WORK/a3_cases/a3_cases.json" \\
      --out-dir "$NAVFORGE_WORK/a3_pack" --holdout-frac 0.5

退出码 0 = 正常；2 = 自测失败 / 检测到留出泄漏。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

import numpy as np

# 决策**当时**可观测（本靶子在 a3_protocol 原表上补了三个语义量）
OBSERVABLE = ("path_distance_to_frontier_m", "semantic_multiplier",
              "semantic_lift", "semantic_n_near", "n_candidates",
              "n_seen_semantic_objects", "decision_step")
POSTHOC = ("true_cost_to_goal_m", "regret_m", "was_chosen", "was_best",
           "episode_reached")

# ⚠ 全项目规矩（PI 2026-08-05）：**任何进入模型上下文的文本一律英文。**
#    代码注释、执行卡、周志仍用中文；prompt 不行。
HARD_RULES = [
    "regret_m and true_cost_to_goal_m are ESTABLISHED FACTS: produced by actually "
    "running the simulator and computing full-map oracle costs after the fact. "
    "You may only explain them. You may not redefine them, and you may not treat "
    "your own judgement as if it were one of them.",
    "observable_signature may ONLY reference fields listed under "
    "'observable_at_decision'. Any mechanism whose signature uses "
    "true_cost_to_goal_m / regret_m / was_best is REJECTED - that is defining the "
    "question in terms of the answer.",
    "Every mechanism MUST cite evidence_decisions: a non-empty list of decision_id "
    "values that appear in this pack. A mechanism with no citations is an "
    "unanchored guess and will be rejected.",
    "Every mechanism MUST give a competing_explanation: what else could account "
    "for the same evidence.",
    "Every generation_spec MUST give falsifiable_prediction, prediction_metric, "
    "expected_direction, control_condition, and derived_from_mechanism. "
    "A spec without a control condition is rejected.",
    "spec_type must be exactly one of: 'structural' (changes world structure) or "
    "'semantic_prior' (merely adds objects so the policy learns a prior). "
    "Report them separately; never conflate them.",
    "This pack contains CALIBRATION houses only. Your predictions will be tested "
    "on held-out houses you have never seen.",
    "Answer in English. Output a single JSON object and nothing else.",
]


def _decisions_of(case, arm):
    return case["arms"][arm]["decisions"]


def _flag_best(dec):
    """标出事后 oracle 意义上的最优候选（`was_best`）。"""
    costs = [c.get("oracle_cost_m") for c in dec.get("candidates") or []]
    fin = [c for c in costs if c is not None and np.isfinite(c)]
    return (float(np.min(fin)) if fin else None)


def _pack_decision(case, arm, di, dec, did):
    best = _flag_best(dec)
    cands = []
    for k, c in enumerate(dec.get("candidates") or []):
        oc = c.get("oracle_cost_m")
        cands.append({
            # --- 决策时可观测 ---
            "candidate_id": k,
            "path_distance_to_frontier_m": c.get("partial_cost_m"),
            "semantic_multiplier": c.get("semantic_multiplier"),
            "semantic_lift": c.get("semantic_lift"),
            "semantic_n_near": c.get("semantic_n_near"),
            # --- 事后 oracle（机器人当时不知道）---
            "true_cost_to_goal_m": oc,
            "was_chosen": bool(k == dec.get("chosen_index")),
            "was_best": bool(best is not None and oc is not None
                             and abs(float(oc) - best) < 1e-6),
        })
    return {
        "decision_id": did,
        "house": case["house"], "pair_index": case["pair_index"],
        "arm": arm, "target_category": case["category"],
        "world": {"A": "original", "C": "placebo wall",
                  "B": "real decoy wall"}[arm.split("_")[0]],
        "decision_step": dec.get("step"),
        "n_candidates": dec.get("n_candidates"),
        "n_seen_semantic_objects": dec.get("n_seen_semantic_objects"),
        "semantic_changed_choice_vs_fbe": bool(dec.get("semantic_changed_vs_fbe")),
        "regret_m": dec.get("regret_m"),
        "regret_fraction": dec.get("regret_fraction"),
        "spread_m": dec.get("spread_m"),
        "candidates": cands,
    }


def build(cases, holdout_houses, n_hurt=24, n_fine=16, min_candidates=2):
    """calib 房子里挑「语义改了选择」的决策，按亏损两端各取一批。"""
    calib = [c for c in cases if c["house"] not in holdout_houses]
    rows = []
    for case in calib:
        for arm in ("B_sem", "A_sem"):          # 有墙 / 无墙 两种世界都要
            for di, dec in enumerate(_decisions_of(case, arm)):
                if not dec.get("semantic_changed_vs_fbe"):
                    continue
                if (dec.get("n_candidates") or 0) < min_candidates:
                    continue
                if dec.get("regret_m") is None:
                    continue
                did = "%s#%d/%s/%d" % (case["house"], case["pair_index"], arm, di)
                rows.append((float(dec["regret_m"]),
                             _pack_decision(case, arm, di, dec, did)))
    rows.sort(key=lambda r: r[0])
    fine = [r[1] for r in rows[:n_fine]]                  # 语义改了选择却几乎没亏
    hurt = [r[1] for r in rows[-n_hurt:]][::-1]           # 语义改了选择且亏很多

    pack = {
        "target_question": (
            "Under what conditions does the region co-occurrence prior "
            "('which room type usually contains the target') become STALE - i.e. "
            "following semantic_multiplier increases regret instead of reducing it? "
            "Give criteria computable from decision-time observable fields only, "
            "then compile them into world-generation specs."),
        "hard_rules_for_the_reader": HARD_RULES,
        "observable_at_decision": list(OBSERVABLE),
        "posthoc_only": list(POSTHOC),
        "background": {
            "policy": "score(frontier) = cost(frontier) * lift(target | observed "
                      "groups)^(-alpha), with alpha=1. lift takes the MAX over "
                      "functional groups observed within 5 m of the frontier "
                      "(so it is a CONTRAST signal, not a level signal).",
            "measured_effect": (
                "On 505 unseen generated buildings, inserting a detour wall made the "
                "semantic policy degrade MORE than plain frontier-based exploration "
                "(reached -0.0054 / decisions +0.5401 / path_len +0.4723 / spl -0.0067; "
                "all CIs exclude 0). Stratified by detour strength, only the strong-detour "
                "stratum is significant (+0.820 [+0.238, +1.414])."),
            "ceiling": (
                "Measured over 18,235 decision points: the median cost ratio between the "
                "runner-up and the winning candidate is 3.65. The strongest available lift "
                "(2.7) can therefore flip at most 32.1% of decisions. Any criterion is only "
                "meaningful on that 32%."),
        },
        "n_calib_houses": len({c["house"] for c in calib}),
        "n_holdout_houses": len(holdout_houses),
        "holdout_houses_are_hidden": True,
        "decisions_semantics_hurt": hurt,
        "decisions_semantics_fine": fine,
    }
    return pack, calib


def to_markdown(pack, max_each=8):
    L = ["# Evidence pack: when does the region prior go stale?", "",
         "## Question to answer", pack["target_question"], "",
         "## Hard rules (violating any one of these rejects your output)"]
    L += ["%d. %s" % (i + 1, r) for i, r in enumerate(pack["hard_rules_for_the_reader"])]
    L += ["", "## Background (established facts, not your judgement)"]
    for k, v in pack["background"].items():
        L.append("- **%s**：%s" % (k, v))
    L += ["", "**Observable at decision time**: `%s`" % "`, `".join(pack["observable_at_decision"]),
          "**Post-hoc oracle only** (the robot did NOT know these): `%s`"
          % "`, `".join(pack["posthoc_only"]), ""]
    for key, title in (("decisions_semantics_hurt",
                        "Semantics changed the choice AND cost a lot"),
                       ("decisions_semantics_fine",
                        "Semantics changed the choice but cost almost nothing")):
        L += ["## %s (%d examples)" % (title, min(max_each, len(pack[key])))]
        for d in pack[key][:max_each]:
            L.append("")
            L.append("### `%s` | world=%s | target=%s | step=%s | regret=%.2f m"
                     % (d["decision_id"], d["world"], d["target_category"],
                        d["decision_step"], d["regret_m"]))
            L.append("Objects of known category seen so far: %s. Candidates: %s."
                     % (d["n_seen_semantic_objects"], d["n_candidates"]))
            L.append("| # | dist_on_known_map_m | semantic_multiplier | lift | "
                     "n_near | *true_cost_to_goal_m* | chosen | *was_best* |")
            L.append("|---|---|---|---|---|---|---|---|")
            for c in d["candidates"][:10]:
                L.append("| %d | %s | %s | %s | %s | *%s* | %s | *%s* |" % (
                    c["candidate_id"],
                    _f(c["path_distance_to_frontier_m"]), _f(c["semantic_multiplier"]),
                    _f(c["semantic_lift"]), c["semantic_n_near"],
                    _f(c["true_cost_to_goal_m"]),
                    "✔" if c["was_chosen"] else "", "✔" if c["was_best"] else ""))
    return "\n".join(L)


def _f(v):
    return "-" if v is None else ("%.2f" % float(v))


def split_houses(cases, holdout_frac, seed=0):
    """按 **house** 切分（不是按 case）——同一栋房子不许同时进 calib 与 holdout。"""
    houses = sorted({c["house"] for c in cases})
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(houses))
    n_hold = max(1, int(round(holdout_frac * len(houses))))
    return set(houses[i] for i in idx[:n_hold])


def selftest():
    ok = True
    mk = lambda h, pi, reg, ch: {                                   # noqa: E731
        "house": h, "pair_index": pi, "category": "toilet", "side": "worst",
        "arms": {a: {"decisions": [{
            "step": 3, "chosen_index": 0, "regret_m": reg, "regret_fraction": 0.1,
            "spread_m": 5.0, "n_candidates": 3, "semantic_changed_vs_fbe": ch,
            "n_seen_semantic_objects": 7,
            "candidates": [{"xz": [0, 0], "oracle_cost_m": 10.0 + reg,
                            "partial_cost_m": 4.0, "semantic_multiplier": 2.7,
                            "semantic_lift": 2.7, "semantic_n_near": 2},
                           {"xz": [1, 1], "oracle_cost_m": 10.0,
                            "partial_cost_m": 6.0, "semantic_multiplier": 1.0,
                            "semantic_lift": 1.0, "semantic_n_near": 0},
                           {"xz": [2, 2], "oracle_cost_m": 30.0,
                            "partial_cost_m": 9.0, "semantic_multiplier": 1.0,
                            "semantic_lift": 1.0, "semantic_n_near": 0}]}]}
                 for a in ("A_fbe", "A_sem", "C_fbe", "C_sem", "B_fbe", "B_sem")}}
    cases = [mk("h%02d.json" % i, i, float(i), True) for i in range(10)]
    hold = split_houses(cases, 0.5, seed=0)
    pack, calib = build(cases, hold, n_hurt=3, n_fine=2)

    leaked = [d for k in ("decisions_semantics_hurt", "decisions_semantics_fine")
              for d in pack[k] if d["house"] in hold]
    ids = {d["decision_id"] for k in ("decisions_semantics_hurt",
                                      "decisions_semantics_fine") for d in pack[k]}
    md = to_markdown(pack)
    checks = [
        ("留出房子零泄漏（G3）", len(leaked) == 0, len(leaked)),
        ("calib/holdout 房子不相交", not (hold & {c["house"] for c in calib}), len(hold)),
        ("正例（亏损大）非空", len(pack["decisions_semantics_hurt"]) > 0,
         len(pack["decisions_semantics_hurt"])),
        ("负例（没亏）非空", len(pack["decisions_semantics_fine"]) > 0,
         len(pack["decisions_semantics_fine"])),
        ("两类不重叠", not ({d["decision_id"] for d in pack["decisions_semantics_hurt"]}
                        & {d["decision_id"] for d in pack["decisions_semantics_fine"]}),
         True),
        ("decision_id 唯一且可回查", len(ids) == len(pack["decisions_semantics_hurt"])
         + len(pack["decisions_semantics_fine"]), len(ids)),
        ("硬规则写进包（G2）",
         any("ESTABLISHED FACTS" in r for r in pack["hard_rules_for_the_reader"]),
         len(pack["hard_rules_for_the_reader"])),
        ("★ prompt 全英文（PI 2026-08-05）",
         not re.search(r"[\u4e00-\u9fff]", json.dumps(
             {k: pack[k] for k in ("target_question", "hard_rules_for_the_reader",
                                   "background", "observable_at_decision",
                                   "posthoc_only")}, ensure_ascii=False) + md),
         "clean"),
        ("markdown 里 oracle 列有斜体标注", "*true_cost_to_goal_m*" in md, True),
        ("markdown 不含留出房子名", all(h not in md for h in hold), len(hold)),
    ]
    for lab, good, got in checks:
        print("[%s] %-34s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default="", help="replay_2x3_case 产出的 a3_cases.json")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--holdout-frac", type=float, default=0.5)
    ap.add_argument("--n-hurt", type=int, default=24)
    ap.add_argument("--n-fine", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.cases and a.out_dir):
        ap.error("需要 --cases 与 --out-dir（或用 --selftest）")

    with open(a.cases, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    cases = [c for c in d["cases"] if c.get("verified")]
    if not cases:
        print("[FAIL] 没有通过校验的 case —— 先把 replay 跑通")
        return 2
    hold = split_houses(cases, a.holdout_frac, seed=a.seed)
    pack, calib = build(cases, hold, n_hurt=a.n_hurt, n_fine=a.n_fine)

    for k in ("decisions_semantics_hurt", "decisions_semantics_fine"):
        bad = [x["house"] for x in pack[k] if x["house"] in hold]
        if bad:
            print("[FAIL] **留出泄漏**（破 G3）：%s" % sorted(set(bad))[:5])
            return 2

    os.makedirs(a.out_dir, exist_ok=True)
    pj = os.path.join(a.out_dir, "a3_stale_pack.json")
    pm = os.path.join(a.out_dir, "a3_stale_pack.md")
    with open(pj, "w", encoding="utf-8") as fh:
        json.dump(pack, fh, ensure_ascii=False, indent=1)
    md = to_markdown(pack)
    with open(pm, "w", encoding="utf-8") as fh:
        fh.write(md)
    hj = os.path.join(a.out_dir, "a3_holdout_houses.json")
    with open(hj, "w", encoding="utf-8") as fh:
        json.dump(sorted(hold), fh, ensure_ascii=False, indent=1)

    print("=" * 78)
    print("calib 房子 %d ｜ 留出房子 %d（**不进包**）"
          % (pack["n_calib_houses"], pack["n_holdout_houses"]))
    print("样本：亏损大 %d 条 ｜ 没亏 %d 条"
          % (len(pack["decisions_semantics_hurt"]), len(pack["decisions_semantics_fine"])))
    print("markdown %d 字符（≈%d tokens，够短，能整包塞进一次调用）"
          % (len(md), len(md) // 2))
    print("pack sha256 %s" % hashlib.sha256(md.encode("utf-8")).hexdigest()[:16])
    print("saved: %s / %s / %s" % (pj, pm, hj))
    print("=" * 78)
    print("下一步：`agent_diagnose.call_agent`（provider=deepseek，key 从 "
          "DEEPSEEK_API_KEY 读）。**留出房子名单已单独落盘，检验时用它。**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
