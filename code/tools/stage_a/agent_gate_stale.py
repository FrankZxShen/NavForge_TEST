#!/usr/bin/env python3
"""a3'' 的机器可读闸门（卡 19 重写）。**逐条机制判，不再整批毙。**

# 卡 18 暴露的两个洞（都在我上一版的闸门里）

**洞一（更严重）**：8 条机制**没有一条**引用 `evidence_decisions`，而闸门一条问题都没报。
根因：上一版写的是 `for ref in m.get("evidence_decisions", [])` —— 字段缺失得到空列表，
循环直接跳过。**`a3_protocol.md §3` 第 1 条要求"每条机制必须引用可回查的决策编号"，
没有引用的机制就是没有锚定到证据的臆测。** 本版把"非空"作为硬条件。

**洞二**：整批 pass/fail 的粒度不对。卡 18 里 8 条机制只有 1 条违规
（`M7_semantic_lift_ignores_wall_detours` 的 signature 用了 `true_cost_to_goal_m`），
却把另外 7 条一起挡在门外。**闸门应当是筛子，不是开关。**

⚠ 说明一下这个粒度改动的时机：它是在**看过卡 18 结果之后**决定的。
但它不是为了让某条机制通过——恰恰相反，本版**同时加严了**（evidence_decisions 变硬条件），
卡 18 那 8 条按新闸门**一条都过不了**。改的是粒度，不是松紧。

# 判据

对每条机制：
1. `evidence_decisions` **非空**，且每个编号都能在证据包里查到；
2. `observable_signature` **不得**出现任何事后 oracle 量（拿答案定义问题）；
3. `competing_explanation` 非空；
4. `description` / `mechanism_id` 非空。

对每条规格：`falsifiable_prediction` / `prediction_metric` / `expected_direction` /
`control_condition` / `spec_type` 齐全，且 `spec_type ∈ {structural, semantic_prior}`；
且**必须**声明 `derived_from_mechanism`，该机制必须自己先过闸 ——
否则规格可以脱离任何有证据锚定的机制凭空存在。

用法：

    python -m tools.stage_a.agent_gate_stale --selftest
    python -m tools.stage_a.agent_gate_stale \\
      --raw "$NAVFORGE_WORK/a3_pack/agent_raw.json" \\
      --pack "$NAVFORGE_WORK/a3_pack/a3_stale_pack.json" \\
      --out "$NAVFORGE_WORK/a3_pack/agent_checked.json"

退出码 0 = **至少一条机制存活**；2 = 全军覆没 / 自测失败。
"""

from __future__ import annotations

import argparse
import json
import os
import re

MECH_REQUIRED = ("mechanism_id", "description", "observable_signature",
                 "competing_explanation", "evidence_decisions")
SPEC_REQUIRED = ("spec_id", "spec_type", "falsifiable_prediction",
                 "prediction_metric", "expected_direction", "control_condition",
                 # 卡 19 补：规格必须声明它从哪条机制来 —— 否则规格可以脱离
                 # 任何"有证据锚定的机制"凭空存在，闸门就形同虚设。
                 "derived_from_mechanism")
SPEC_TYPES = ("structural", "semantic_prior")


def _txt(v):
    return json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v


def parse_raw(text):
    """从可能带 ```json 围栏的输出里抠出 JSON。"""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("输出里找不到 JSON 对象")
    return json.loads(s[i:j + 1])


def check_mechanism(m, valid_ids, posthoc):
    bad = []
    for k in MECH_REQUIRED:
        if not m.get(k):
            bad.append("缺 %s（或为空）" % k)
    ev = m.get("evidence_decisions") or []
    if isinstance(ev, str):
        ev = [ev]
    if not ev:
        bad.append("evidence_decisions 为空 —— 机制没有锚定到任何证据（a3_protocol §3.1）")
    for ref in ev:
        if ref not in valid_ids:
            bad.append("引用了证据包里不存在的决策：%r" % ref)
    sig = _txt(m.get("observable_signature", ""))
    for f in posthoc:
        if f in sig:
            bad.append("observable_signature 用了事后 oracle 量 %s（拿答案定义问题）" % f)
    return bad


def check_spec(g, ok_mech_ids):
    bad = []
    for k in SPEC_REQUIRED:
        if not g.get(k):
            bad.append("缺 %s（或为空）" % k)
    if g.get("spec_type") not in SPEC_TYPES:
        bad.append("spec_type 非法：%r（只许 %s）" % (g.get("spec_type"), "/".join(SPEC_TYPES)))
    src = g.get("derived_from_mechanism")
    if src and src not in ok_mech_ids:
        bad.append("依赖的机制 %r 没过闸门" % src)
    return bad


def run(raw_text, pack):
    ids = {d["decision_id"]
           for k in ("decisions_semantics_hurt", "decisions_semantics_fine")
           for d in pack.get(k, [])}
    posthoc = set(pack.get("posthoc_only", []))
    r = parse_raw(raw_text)

    mech, ok_ids = [], set()
    for i, m in enumerate(r.get("mechanisms", []), 1):
        mid = m.get("mechanism_id") or "M%d" % i
        bad = check_mechanism(m, ids, posthoc)
        mech.append({"mechanism_id": mid, "passed": not bad, "problems": bad,
                     "payload": m})
        if not bad:
            ok_ids.add(mid)
    specs = []
    for i, g in enumerate(r.get("generation_specs", []), 1):
        sid = g.get("spec_id") or "G%d" % i
        bad = check_spec(g, ok_ids)
        specs.append({"spec_id": sid, "passed": not bad, "problems": bad,
                      "payload": g})
    return {
        "n_mechanisms": len(mech), "n_mechanisms_passed": sum(m["passed"] for m in mech),
        "n_specs": len(specs), "n_specs_passed": sum(s["passed"] for s in specs),
        "any_survivor": any(m["passed"] for m in mech),
        "mechanisms": mech, "generation_specs": specs,
        "valid_decision_ids": len(ids),
    }


def report(res):
    print("=" * 82)
    print("机制 %d 条，过闸 **%d** 条 ｜ 规格 %d 条，过闸 **%d** 条 ｜ 可引用决策 %d 个"
          % (res["n_mechanisms"], res["n_mechanisms_passed"],
             res["n_specs"], res["n_specs_passed"], res["valid_decision_ids"]))
    print("-" * 82)
    for m in res["mechanisms"]:
        print("[%s] %s" % ("PASS" if m["passed"] else "FAIL", m["mechanism_id"]))
        for p in m["problems"]:
            print("        - %s" % p)
    print("-" * 82)
    for s in res["generation_specs"]:
        print("[%s] %-46s type=%s" % ("PASS" if s["passed"] else "FAIL",
                                      s["spec_id"], s["payload"].get("spec_type")))
        for p in s["problems"]:
            print("        - %s" % p)
    print("=" * 82)
    if res["any_survivor"]:
        print("[PASS] 有存活机制 —— 只对**过闸的**那些做留出检验，其余一律不进下一步。")
    else:
        print("[FAIL] 全军覆没 —— 按卡 19 T2 走**一轮**修复（只回传问题清单，不给建议）。")


def selftest():
    """两个用例就是卡 18 实际踩到的两个洞。"""
    pack = {"posthoc_only": ["true_cost_to_goal_m", "regret_m", "was_best"],
            "decisions_semantics_hurt": [{"decision_id": "h1#0/B_sem/3"}],
            "decisions_semantics_fine": [{"decision_id": "h2#1/A_sem/5"}]}
    raw = json.dumps({"mechanisms": [
        {"mechanism_id": "M_good", "description": "d",
         "observable_signature": {"semantic_lift": "> 2.5"},
         "competing_explanation": "c", "evidence_decisions": ["h1#0/B_sem/3"]},
        {"mechanism_id": "M_no_evidence", "description": "d",       # ← 洞一
         "observable_signature": {"semantic_lift": "> 2.5"},
         "competing_explanation": "c"},
        {"mechanism_id": "M_oracle", "description": "d",            # ← 洞二
         "observable_signature": {"true_cost_to_goal_m": "> 20 (oracle, but ...)"},
         "competing_explanation": "c", "evidence_decisions": ["h1#0/B_sem/3"]},
        {"mechanism_id": "M_bad_ref", "description": "d",
         "observable_signature": {"semantic_lift": "> 2"},
         "competing_explanation": "c", "evidence_decisions": ["nope#9/B_sem/1"]},
    ], "generation_specs": [
        {"spec_id": "G_good", "spec_type": "structural",
         "falsifiable_prediction": "p", "prediction_metric": "m",
         "expected_direction": "positive", "control_condition": "c",
         "derived_from_mechanism": "M_good"},
        {"spec_id": "G_orphan", "spec_type": "structural",
         "falsifiable_prediction": "p", "prediction_metric": "m",
         "expected_direction": "positive", "control_condition": "c",
         "derived_from_mechanism": "M_oracle"},
        {"spec_id": "G_badtype", "spec_type": "vibes",
         "falsifiable_prediction": "p", "prediction_metric": "m",
         "expected_direction": "positive", "control_condition": "c",
         "derived_from_mechanism": "M_good"},
        {"spec_id": "G_no_src", "spec_type": "structural",
         "falsifiable_prediction": "p", "prediction_metric": "m",
         "expected_direction": "positive", "control_condition": "c"},
        {"spec_id": "G_missing", "spec_type": "semantic_prior",
         "falsifiable_prediction": "p", "prediction_metric": "m",
         "expected_direction": "positive"},
    ]}, ensure_ascii=False)
    res = run("```json\n" + raw + "\n```", pack)          # 顺带验围栏解析
    by = {m["mechanism_id"]: m for m in res["mechanisms"]}
    bs = {s["spec_id"]: s for s in res["generation_specs"]}
    checks = [
        ("围栏 ```json 能解析", res["n_mechanisms"] == 4, res["n_mechanisms"]),
        ("合规机制通过", by["M_good"]["passed"], True),
        ("★ 缺 evidence_decisions 被拦（卡 18 洞一）",
         not by["M_no_evidence"]["passed"]
         and any("锚定" in p for p in by["M_no_evidence"]["problems"]), True),
        ("signature 用 oracle 被拦", not by["M_oracle"]["passed"], True),
        ("引用不存在的决策被拦", not by["M_bad_ref"]["passed"], True),
        ("★ 逐条过滤而非整批毙（卡 18 洞二）", res["n_mechanisms_passed"] == 1,
         res["n_mechanisms_passed"]),
        ("合规规格通过", bs["G_good"]["passed"], True),
        ("依赖未过闸机制的规格被拦", not bs["G_orphan"]["passed"], True),
        ("spec_type 非法被拦", not bs["G_badtype"]["passed"], True),
        ("规格缺字段被拦", not bs["G_missing"]["passed"], True),
        ("★ 规格不声明来源机制被拦（卡 19 补）", not bs["G_no_src"]["passed"], True),
        ("any_survivor 正确", res["any_survivor"], True),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-42s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="")
    ap.add_argument("--pack", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.raw and a.pack):
        ap.error("需要 --raw 与 --pack（或用 --selftest）")
    with open(a.raw, "r", encoding="utf-8") as fh:
        raw = fh.read()
    with open(a.pack, "r", encoding="utf-8") as fh:
        pack = json.load(fh)
    res = run(raw, pack)
    report(res)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
        # 只把问题清单单独落一份，供 T2 的修复轮原样回传给 Agent
        pf = os.path.join(os.path.dirname(a.out), "agent_problems.json")
        with open(pf, "w", encoding="utf-8") as fh:
            json.dump({"mechanisms": [{"mechanism_id": m["mechanism_id"],
                                       "problems": m["problems"]}
                                      for m in res["mechanisms"] if not m["passed"]],
                       "generation_specs": [{"spec_id": s["spec_id"],
                                             "problems": s["problems"]}
                                            for s in res["generation_specs"]
                                            if not s["passed"]]},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s  ← 修复轮只许把这份原样发回去，**不许附加任何建议**" % pf)
    return 0 if res["any_survivor"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
