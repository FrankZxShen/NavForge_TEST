#!/usr/bin/env python3
"""AEQA LLM-match 打分（不改 SAGE，读 SAGE 自己的产物）

为什么不用 SAGE 的 run_aeqa_llm_match_evaluation.py：
  它的 create_qwen_client() 把 api_key / base_url / model 三个值硬编码成字面量
  "xxx"，脚本原样根本跑不起来。改它就得动 SAGE 源码。本文件读同样的输入、
  用同样的公式、产同样结构的 llm_match_results.json，SAGE 目录一个字节不碰。

★ 刻意复制了 SAGE 原版的两处怪异行为，不"修正"，否则数就跟 SAGE 报的不可比：
  1. system prompt 用的是**未 .format() 的模板原文**（占位符 {question} 等原样留着），
     真正的题面/答案/预测在 user turn 里另起一段重述。SAGE 原版就是这么发的。
  2. questions json 里的 extra_answers 字段从头到尾没被用过。

★ 关于分母（这条直接决定论文里报哪个数）：
  logger_aeqa.log_episode_result 只在 success 时 append gpt_answer_list，
  失败 episode **在 gpt_answer.json 里没有任何条目**。所以：
      mean_llm_match           只对"到达了目标"的题求平均  → 系统性高估
      weighted_mean_llm_match  缺的题按 30.0 补齐后除以全部题数 → 这个才是全集口径
  与 EXCLUSION_RULES §4.2「不许把 abort 从分母里去掉来美化成功率」同一条纪律。

用法:
  NAVFORGE_JUDGE_API_KEY=... NAVFORGE_JUDGE_BASE=... NAVFORGE_JUDGE_MODEL=... \
    python -m tools.stage_a.aeqa_llm_match --exp_dir <results/<policy>_aeqa_<variant>> \
                                           --questions <aeqa_questions-N.json>
"""
import argparse
import json
import os
import pickle
import sys
import time

from openai import OpenAI

# 与 SAGE run_aeqa_llm_match_evaluation.py 逐字相同
PROMPT_TEMPLATE = '''
You are an AI assistant who will help me to evaluate the response given the question, the correct answer, and extra answers that are also correct.
To mark a response, you should output a single integer between 1 and 5 (including 1, 5).
5 means that the response perfectly matches the answer or any of the extra answers.
1 means that the response is completely different from the answer and all of the extra answers.

Example 1:
Question: Is it overcast?
Answer: no
Extra Answers: ['doesn't look like it', 'no',' it's sunny']
Response: yes
Your mark: 1

Example 2:
Question: Who is standing at the table?
Answer: woman
Extra Answers: ['a woman', 'a lady', 'woman']
Response: Jessica
Your mark: 3

Example 3:
Question: Are there drapes to the right of the bed?
Answer: yes
Extra Answers: ['yes, there are drapes', 'yeah', 'the drapes are to the right of the king bed']
Response: yes
Your mark: 5

Your Turn:
Question: {question}
Answer: {answer}
Extra Answers: {extra_answers}
Response: {prediction}
'''

MISSING_RAW_FILL = 1.0    # SAGE 对未作答题目补的 raw 分
MISSING_MATCH_FILL = 30.0  # SAGE 对未作答题目补的 match 分


def make_client():
    base_url = os.environ.get("NAVFORGE_JUDGE_BASE", "")
    if not base_url:
        sys.exit("❌ 未设 NAVFORGE_JUDGE_BASE —— judge LLM 的端点，"
                 "跟被评测的 π 那个 vLLM 不是同一个服务")
    return OpenAI(api_key=os.environ.get("NAVFORGE_JUDGE_API_KEY", "EMPTY"),
                  base_url=base_url)


def call_judge(client, model, question, gt_answer, pred_answer, max_retries=5):
    """与 SAGE call_qwen_score 同构：system=未格式化模板，user=重述三行。"""
    user_prompt = (f"Question: {question}\n"
                   f"Ground truth answer: {gt_answer}\n"
                   f"Predicted answer: {pred_answer}\n\n"
                   "Score (1-5):")
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": PROMPT_TEMPLATE},
                          {"role": "user", "content": user_prompt}],
                temperature=0.0, max_tokens=8, top_p=1.0)
            score = int(completion.choices[0].message.content.strip().split()[0])
            if not 1 <= score <= 5:
                raise ValueError(f"score out of range: {score}")
            return float(score)
        except Exception as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"judge 连续 {max_retries} 次失败: {e}") from e
            time.sleep(2.0)


def load_pickle_any(exp_dir, aggregated, prefix):
    """优先读聚合产物，退回读分片（与 SAGE load_path_lengths 同逻辑）。"""
    p = os.path.join(exp_dir, aggregated)
    if not os.path.exists(p):
        shards = sorted(f for f in os.listdir(exp_dir)
                        if f.startswith(prefix) and f.endswith(".pkl"))
        if not shards:
            return None
        p = os.path.join(exp_dir, shards[0])
    with open(p, "rb") as f:
        return pickle.load(f)


def compute_length_weight(path_lengths):
    """SAGE compute_length_weight 的逐行复制：短路径权重高。"""
    if not path_lengths:
        return {}
    lengths = [float(v) for v in path_lengths.values()]
    l_min, l_max = min(lengths), max(lengths)
    if l_max == l_min:
        return {k: 1.0 for k in path_lengths}
    return {k: min(1.0, max(0.0, (l_max - float(v)) / (l_max - l_min)))
            for k, v in path_lengths.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True,
                    help="SAGE 的 AEQA 结果目录（含 gpt_answer.json）")
    ap.add_argument("--questions", required=True, help="aeqa_questions-N.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pred_path = os.path.join(args.exp_dir, "gpt_answer.json")
    if not os.path.exists(pred_path):
        pred_path = os.path.join(args.exp_dir, "gpt_answer_0.0_1.0.json")
    if not os.path.exists(pred_path):
        sys.exit(f"❌ {args.exp_dir} 里没有 gpt_answer.json，导航阶段可能没跑完")

    preds = json.load(open(pred_path))
    qid_to_item = {it["question_id"]: it for it in json.load(open(args.questions))}
    path_lengths = load_pickle_any(args.exp_dir, "path_length_list.pkl",
                                   "path_length_list_") or {}
    weights = compute_length_weight(path_lengths)

    client = make_client()
    model = os.environ.get("NAVFORGE_JUDGE_MODEL", "")
    if not model:
        sys.exit("❌ 未设 NAVFORGE_JUDGE_MODEL")

    per_question, by_cat = [], {}
    for i, entry in enumerate(preds, 1):
        qid = entry["question_id"]
        item = qid_to_item.get(qid)
        if item is None:
            continue
        raw = call_judge(client, model, item["question"], item["answer"],
                         entry.get("answer", ""))
        match = (raw - 1.0) / 4.0 * 100.0
        weight = float(weights.get(qid, 0.0))
        rec = {"question_id": qid, "question": item["question"],
               "category": item.get("category", "unknown"),
               "gt_answer": item["answer"], "pred_answer": entry.get("answer", ""),
               "raw_score_1_5": raw, "llm_match": match,
               "path_length": float(path_lengths.get(qid, 0.0)),
               "length_weight": weight, "llm_match_spl": match * weight}
        per_question.append(rec)
        by_cat.setdefault(rec["category"], []).append(rec)
        print(f"  [{i}/{len(preds)}] {qid} raw={raw:.0f} match={match:.1f}", flush=True)

    n, total = len(per_question), len(qid_to_item)
    s_raw = sum(r["raw_score_1_5"] for r in per_question)
    s_match = sum(r["llm_match"] for r in per_question)
    s_spl = sum(r["llm_match_spl"] for r in per_question)

    overall = {
        "num_samples": n, "total_samples": total,
        "n_unanswered": total - n,
        "mean_raw_score_1_5": s_raw / n if n else 0.0,
        "mean_llm_match": s_match / n if n else 0.0,
        "mean_llm_match_spl": s_spl / n if n else 0.0,
        "weighted_mean_raw_score_1_5":
            (s_raw + (total - n) * MISSING_RAW_FILL) / total if total else 0.0,
        "weighted_mean_llm_match":
            (s_match + (total - n) * MISSING_MATCH_FILL) / total if total else 0.0,
        "weighted_mean_llm_match_spl": s_spl / total if total else 0.0,
    }

    cat_totals = {}
    for it in qid_to_item.values():
        c = it.get("category", "unknown")
        cat_totals[c] = cat_totals.get(c, 0) + 1

    category_overall = {}
    for cat, recs in by_cat.items():
        nc, tc = len(recs), cat_totals.get(cat, len(recs))
        sr = sum(r["raw_score_1_5"] for r in recs)
        sm = sum(r["llm_match"] for r in recs)
        ss = sum(r["llm_match_spl"] for r in recs)
        frac = tc / total if total else 0.0
        category_overall[cat] = {
            "num_samples": nc, "total_samples": tc, "dataset_fraction": frac,
            "mean_raw_score_1_5": sr / nc if nc else 0.0,
            "mean_llm_match": sm / nc if nc else 0.0,
            "mean_llm_match_spl": ss / nc if nc else 0.0,
            "weighted_mean_raw_score_1_5":
                (sr + (tc - nc) * MISSING_RAW_FILL) / tc if tc else 0.0,
            "weighted_mean_llm_match":
                (sm + (tc - nc) * MISSING_MATCH_FILL) / tc if tc else 0.0,
            "weighted_mean_llm_match_spl": ss / tc if tc else 0.0,
        }

    out = args.out or os.path.join(args.exp_dir, "llm_match_results.json")
    json.dump({"per_question": per_question, "overall": overall,
               "category_overall": category_overall,
               "judge_model": model,
               "note": ("mean_* 只对已作答题目求平均（失败 episode 无答案条目）；"
                        "全集口径请用 weighted_mean_*")},
              open(out, "w"), indent=2)
    print("\n" + json.dumps(overall, indent=2))
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
