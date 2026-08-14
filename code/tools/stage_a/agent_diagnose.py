#!/usr/bin/env python3
# stage_a/agent_diagnose.py — 调用 LLM/VLM Agent 做失败机制诊断 → 编译生成规格
#
# ===========================================================================
# 这是 C1 闭环的**设计期**那一半：诊断 → 编译。运行期一律确定性代码。
# ===========================================================================
# 流程（每一步都有闸门，不通过就不进下一步）：
#
#   ① 证据包（evidence_pack.py）  ── 只含标定建筑；每条 regret 都是模拟器实跑事实
#        ↓
#   ② Agent 诊断  ── 针对**某一个目标类别**（如 bed）提炼失败机制
#        ↓  输出必须是结构化 JSON，且每条机制都要引用具体决策编号
#   ③ 机器可读校验（本文件 validate_response）── 引用是否存在、字段是否齐、
#        是否臆造了包里没有的量、是否给出可证伪的预测
#        ↓
#   ④ 编译成生成规格（generation spec）── 参数化户型/家具约束 + 一条可检验的预测
#        ↓
#   ⑤ **在留出建筑上检验那条预测**（Agent 从未见过）→ 通过才谈冻结
#
# 供应商无关：DeepSeek / Claude / 任何 OpenAI 兼容端点都可以，只换 base_url + model。
#
# ⚠ 治理红线（写进 system prompt，并由 ③ 机器校验）：
#   * Agent **不得生产失败标签**——found/regret 是既成事实，它只能解释；
#   * Agent **看不到留出建筑**，其提议将在那上面被独立检验；
#   * Agent 只能引用包中出现过的字段，不得臆造未提供的量。

from __future__ import print_function

import json
import os

SYSTEM_PROMPT = """\
You are a **diagnostic analyst** on a robot-navigation research project. Your job is to
extract, from real execution data, the *mechanisms* by which a robot chooses the wrong
place to explore next - and then to compile each mechanism into a specification for
what kind of training world we should generate.

Setting: the robot searches a real scanned home for an instance of a furniture category.
It does not know where the target is; it builds a map as it goes. Whenever it faces
several candidate frontiers (boundaries between mapped and unmapped space), it applies
the plainest possible rule: **go to the frontier that is nearest along a path on the map
it has built so far.** That rule carries no semantic knowledge - it does not know that
beds tend to be in bedrooms.

Each candidate frontier also carries **semantic context the robot genuinely had**: which
object categories it had ALREADY SEEN lying near that frontier ("seen near CHOSEN" / "seen
near BEST" columns). Purely geometric explanations have already been tested and exhausted -
the nearest-frontier rule is provably the geometric optimum, so any remaining regret must
come from not knowing WHICH DIRECTION the target lies in. Look for mechanisms that involve
the relationship between the target category and the semantic context of the candidates.

Afterwards we compute, with a full-map oracle, the true cost of every candidate. So every
choice carries a `regret_m`: how many metres it cost versus the best option available at
that moment.

## Rules you must follow (violating any one voids this diagnosis)

1. **You must not produce failure labels.** `found` and `regret_m` are established facts
   from simulator execution. Explain them; never decide what counts as a failure.
2. **Cite only fields present in the evidence pack.** Do not invent quantities we did not
   measure (room-type labels, whether a door was open, lighting conditions). If you need
   such a quantity to explain something, say so in `what_i_could_not_determine`.
3. **Every mechanism must carry a machine-executable `signature_predicate`** (a list of
   AND-ed conditions over the observable fields listed in the schema). We execute it
   directly; prose alone cannot be tested at scale. It must fire on **5-60%** of
   decisions - a signature matching almost everything cannot guide world generation.
4. **Every mechanism must cite specific `decision_id` values** from the leftmost column of
   the tables (e.g. "P1C3", "P2E7") so a human can look them up. Do NOT invent numbers and
   do NOT cite step counts.
5. **Every generation spec must carry a falsifiable prediction**: if this mechanism is
   real, what measurable consequence should appear in worlds built to that spec? State it
   using quantities we already have (found_rate / regret_m / path distance / frontier size
   / categories already seen).
6. **A mechanism must be SELECTIVE.** If your `observable_signature` would match almost
   every decision, it cannot guide world generation and will be rejected. Aim for a
   signature that fires on roughly 5-60% of decisions. (In a previous round a proposal
   was rejected for matching 97% of decisions.)
7. You are seeing **calibration buildings only**. Your specs will be tested on held-out
   buildings you have never seen, so do not overfit to one floor plan.

## Output format

Output a single JSON object and nothing else:

{
  "target_category": "<category>",
  "mechanisms": [
    {
      "id": "M1",
      "name": "<short name for the mechanism>",
      "statement": "<one sentence: in what situation, and because of what, did the robot make an expensive choice>",
      "evidence_decisions": [<decision_index>, ...],
      "signature_predicate": [{"field": "<one of: n_candidates, chosen_path_distance_m, chosen_frontier_size_cells, min_path_distance_m, max_frontier_size_cells, gap_to_second_shortest_m, n_categories_seen, categories_seen, chosen_nearby_seen_categories, n_chosen_nearby_seen, best_nearby_seen_categories>", "op": "< | <= | > | >= | == | != | contains | not_contains", "value": <number or category string>}],
      "observable_signature": "<plain-language restatement of signature_predicate; combination of features the robot could ACTUALLY observe at that moment. ONLY these are allowed: path_distance_to_frontier_m, straight_line_distance_m, frontier_size_cells, categories_seen_before_this_decision, n_candidates. Using true_cost_to_goal_m or regret_m here is FORBIDDEN - those are post-hoc oracle quantities the robot did not have, and conditioning on them makes the mechanism unfalsifiable>",
      "why_the_nearest_rule_fails_here": "<why minimising path distance to the frontier must lose in this situation>",
      "confidence": "high|medium|low",
      "competing_explanation": "<what else could equally explain this data; write 'none' if nothing>"
    }
  ],
  "generation_specs": [
    {
      "id": "S1",
      "addresses_mechanism": "M1",
      "spec_type": "structural|semantic_prior",
      "world_description": "<what world to generate, in terms of floor plan / connectivity / furniture placement>",
      "controllable_parameters": ["<knob on the generator>", ...],
      "falsifiable_prediction": "<what should be observed in such worlds if the mechanism is real>",
      "prediction_metric": "<which existing quantity tests it>",
      "expected_direction": "increase|decrease",
      "control_condition": "<what the control world looks like - identical except for the mechanism itself>"
    }
  ],
  "what_i_could_not_determine": "<questions the data cannot answer; be honest>"
}
"""

USER_TEMPLATE = """\
Below is the execution evidence for target category **{category}**.

{glossary}

{evidence}

Produce your diagnosis in the JSON format specified in the system prompt. Note in particular:
- This category's found rate is {found_rate:.0%}. Explain **why it is that number**.
- Set `spec_type` honestly: use `structural` for specs that change the **world's structure**,
  and `semantic_prior` for specs that merely supply more instances so a policy can learn a
  prior. Both are legitimate, but we report them separately and never conflate them.
"""


TRAJECTORY_GLOSSARY = {
    "regret_m": "metres this single choice cost versus the best candidate then available "
                "(post-hoc full-map oracle).",
    "chosen dist/size": "path distance on the robot's PARTIAL map to the frontier it chose, "
                        "and that frontier's size in cells. **Path distance is the quantity "
                        "the nearest-frontier rule minimises.**",
    "best dist/size": "the same two numbers for the candidate that was actually best "
                      "(known only post-hoc).",
    "cands": "how many candidate frontiers existed at that decision.",
    "seen so far": "object categories the robot had already observed by then "
                   "(line-of-sight checked). The only semantic context available to it.",
    "total_regret_m": "sum of per-decision regret over the whole trajectory.",
}


# ---------------------------------------------------------------------------
# 供应商无关的调用层
# ---------------------------------------------------------------------------
PROVIDERS = {
    # 阿里云 DashScope 的 OpenAI 兼容端点（Qwen 系列）
    "qwen":     {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                 "model": "qwen3.7-flash", "key_env": "DASHSCOPE_API_KEY"},
    "deepseek": {"base_url": "https://api.deepseek.com/v1",
                 "model": "deepseek-chat", "key_env": "DEEPSEEK_API_KEY"},
    "claude":   {"base_url": "https://api.anthropic.com/v1",
                 "model": "claude-sonnet-5", "key_env": "ANTHROPIC_API_KEY"},
    "openai":   {"base_url": "https://api.openai.com/v1",
                 "model": "gpt-4o", "key_env": "OPENAI_API_KEY"},
}


def build_messages(pack, category, max_decisions=12, mode="decisions"):
    from . import evidence_pack as EP
    c = pack["by_target_category"][category]
    ev = (EP.trajectory_markdown(pack, category, max_pairs=max_decisions)
          if mode == "trajectory"
          else EP.to_markdown(pack, category, max_decisions=max_decisions))
    gl = pack.get("field_glossary") or TRAJECTORY_GLOSSARY
    glossary = "## Field glossary\n" + "\n".join(
        "- `%s`: %s" % (k, v) for k, v in gl.items())
    for extra in ("why_pairs", "target_validity_note"):
        if pack.get(extra):
            glossary += "\n\n" + pack[extra]
    user = USER_TEMPLATE.format(category=category, glossary=glossary, evidence=ev,
                                found_rate=c.get("found_rate",
                                                 c.get("found_rate_usable", 0.0)))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def call_agent(messages, provider="deepseek", model=None, temperature=0.2,
               max_tokens=4000, timeout=180):
    """调用任一 OpenAI 兼容端点（DeepSeek / OpenAI）或 Anthropic。"""
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["key_env"])
    if not key:
        raise RuntimeError("缺少环境变量 %s" % cfg["key_env"])
    model = model or cfg["model"]

    if provider == "claude":
        import anthropic
        cl = anthropic.Anthropic(api_key=key)
        sys_msg = messages[0]["content"]
        rest = [m for m in messages if m["role"] != "system"]
        r = cl.messages.create(model=model, max_tokens=max_tokens,
                               temperature=temperature, system=sys_msg, messages=rest)
        return r.content[0].text

    from openai import OpenAI
    cl = OpenAI(api_key=key, base_url=cfg["base_url"], timeout=timeout)
    r = cl.chat.completions.create(model=model, messages=messages,
                                   temperature=temperature, max_tokens=max_tokens)
    return r.choices[0].message.content


# ---------------------------------------------------------------------------
# ③ 机器可读校验闸门
# ---------------------------------------------------------------------------
# 决策**当时**可观测的量。`observable_signature` 只许用这些——
# 用 true_cost_to_goal_m / regret_m 去定义"签名"，等于拿答案定义问题，
# 机制就不可证伪了（2026-07-29 首轮 Qwen 实跑即犯此错，故加此闸门）。
OBSERVABLE_AT_DECISION = {
    "path_distance_to_frontier_m", "straight_line_distance_m",
    "frontier_size_cells", "categories_seen_before_this_decision",
    "n_candidates",
}
POSTHOC_ONLY = {"true_cost_to_goal_m", "regret_m", "episode_found_target",
                "found_rate", "total_regret_m", "was_best"}

ALLOWED_FIELDS = {
    "regret_m", "path_distance_to_frontier_m", "straight_line_distance_m",
    "frontier_size_cells",
    "true_cost_to_goal_m", "categories_seen_before_this_decision",
    "found_rate", "total_regret_m", "n_candidates", "was_chosen", "was_best",
    "episode_found_target", "decision_step",
}


def validate_response(text, pack, category, max_decisions=12):
    """把 Agent 的输出卡在闸门上。返回 (ok, parsed_or_None, problems[])。"""
    problems = []
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```")[1]
        t = t[4:] if t.lower().startswith("json") else t
    try:
        obj = json.loads(t)
    except Exception as e:
        return False, None, ["输出不是合法 JSON: %s" % e]

    c = pack["by_target_category"][category]
    if "high_regret_decisions" in c:
        n_dec = min(len(c["high_regret_decisions"]), max_decisions)
        valid_idx = set(range(1, n_dec + 1))
    else:
        # 轨迹模式：合法引用 = 渲染里的全局唯一 ID  P<pair><C|E><ordinal>
        valid_idx = set()
        for pi, pr in enumerate(c.get("matched_pairs", [])):
            for k, mk in (("costly_trajectory", "C"), ("efficient_trajectory", "E")):
                for d in pr[k]["decisions"]:
                    valid_idx.add("P%d%s%d" % (pi + 1, mk, int(d["decision_ordinal"])))
        n_dec = len(valid_idx)

    mechs = obj.get("mechanisms") or []
    if not mechs:
        problems.append("没有给出任何机制")
    for m in mechs:
        for k in ("id", "name", "statement", "evidence_decisions",
                  "observable_signature", "confidence"):
            if not m.get(k):
                problems.append("机制 %s 缺字段 %s" % (m.get("id", "?"), k))
        refs = m.get("evidence_decisions") or []
        if not refs:
            problems.append("机制 %s 没有引用任何决策（违反规则 3）" % m.get("id"))
        bad = [r for r in refs if r not in valid_idx]
        if bad:
            ex = sorted(valid_idx)[:6] if isinstance(next(iter(valid_idx), 1), str) \
                else "1..%d" % n_dec
            problems.append("机制 %s 引用了不存在的决策编号 %s（合法示例: %s）"
                            % (m.get("id"), bad[:8], ex))
        pred = m.get("signature_predicate")
        if not pred or not isinstance(pred, list):
            problems.append("机制 %s 缺 signature_predicate（无法自动检验）" % m.get("id"))
        else:
            from .verify_predictions import OBS_FIELDS, OPS
            for cnd in pred:
                if cnd.get("field") not in OBS_FIELDS:
                    problems.append("机制 %s 的谓词用了非法/不可观测字段 %r"
                                    % (m.get("id"), cnd.get("field")))
                if cnd.get("op") not in OPS:
                    problems.append("机制 %s 的谓词算子非法 %r" % (m.get("id"), cnd.get("op")))
        sig = str(m.get("observable_signature", ""))
        leaked = sorted(f for f in POSTHOC_ONLY if f in sig)
        if leaked:
            problems.append(
                "机制 %s 的 observable_signature 里用了**决策时不可观测**的事后量 %s。"
                "拿答案定义签名 = 机制不可证伪。请只用: %s"
                % (m.get("id"), leaked, sorted(OBSERVABLE_AT_DECISION)))

    specs = obj.get("generation_specs") or []
    if not specs:
        problems.append("没有给出任何生成规格")
    mech_ids = {m.get("id") for m in mechs}
    for s in specs:
        for k in ("id", "addresses_mechanism", "spec_type", "world_description",
                  "falsifiable_prediction", "prediction_metric", "expected_direction",
                  "control_condition"):
            if not s.get(k):
                problems.append("规格 %s 缺字段 %s（无法证伪的规格不予采纳）"
                                % (s.get("id", "?"), k))
        if s.get("addresses_mechanism") not in mech_ids:
            problems.append("规格 %s 指向了不存在的机制 %s"
                            % (s.get("id"), s.get("addresses_mechanism")))
        if s.get("spec_type") not in ("structural", "semantic_prior"):
            problems.append("规格 %s 的 spec_type 非法" % s.get("id"))
        if s.get("expected_direction") not in ("increase", "decrease"):
            problems.append("规格 %s 的 expected_direction 非法" % s.get("id"))

    return (len(problems) == 0), obj, problems


def run(pack, category, provider="deepseek", out_dir=None, max_decisions=12,
        mode="decisions", **kw):
    """完整一轮：组装 → 调用 → 校验 → 落盘。"""
    msgs = build_messages(pack, category, max_decisions=max_decisions, mode=mode)
    raw = call_agent(msgs, provider=provider, **kw)
    ok, obj, probs = validate_response(raw, pack, category,
                                       10 ** 6 if mode == "trajectory" else max_decisions)
    rec = {"category": category, "provider": provider, "passed_gate": ok,
           "problems": probs, "response": obj, "raw": raw}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, "a3_diagnosis_%s.json" % category.replace(" ", "_"))
        with open(p, "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
        rec["saved"] = p
    return rec
