# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import difflib
from typing import Any


# Metadata
REWARD_NAME = "nav"
REWARD_TYPE = "batch"


def format_reward(response: str) -> float:
    # Check for strict format:
    # 1. "Frontier Image i\nReason:..."
    # 2. "Memory Image i, Object <name>\nAnswer:..."

    # Using regex to match start of string or newline, allowing for whitespace flexibility
    # We look for "Frontier Image <num>" followed by newline and "Reason:"
    frontier_pattern = re.compile(r"Frontier\s+Image\s+\d+\s*\n\s*Reason:", re.IGNORECASE)

    # ★ 2026-09-07：匹配 "Memory Image i, Object <name>\nAnswer:"
    memory_pattern = re.compile(r"Memory\s+Image\s+\d+\s*,\s*Object\s+.+?\s*\n\s*Answer:", re.IGNORECASE)

    if frontier_pattern.search(response) or memory_pattern.search(response):
        return 1.0
    return 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    # Ensure strict format compliance first
    if format_reward(response) == 0.0:
        return -10.0

    # ★ 2026-09-07：按名字选物体，不再按索引。
    #   pattern 额外捕获 "Object <name>" 部分。
    pattern = r"(Memory|Frontier)\s+Image\s+(\d+)(?:\s*,\s*Object\s+(.+?))?(?:\s*\n|$)"

    match = re.search(pattern, response, re.IGNORECASE)
    gt_match = re.search(pattern, ground_truth, re.IGNORECASE)

    if match and gt_match:
        cat_resp = match.group(1).lower()
        idx_resp = int(match.group(2))
        obj_resp = (match.group(3) or "").strip().lower()

        cat_gt = gt_match.group(1).lower()
        idx_gt = int(gt_match.group(2))
        obj_gt = (gt_match.group(3) or "").strip().lower()

        # --- Frontier：只比 category + index ---
        if cat_resp == "frontier" and cat_gt == "frontier":
            if idx_resp == idx_gt:
                return 1.0
            return -0.5

        # --- Memory：比 category + index + 物体名 ---
        if cat_resp == "memory" and cat_gt == "memory":
            if idx_resp != idx_gt:
                return -0.5

            # index 对了，检查物体名
            name_ok = False
            if obj_resp and obj_gt:
                # 精确匹配（忽略大小写）
                name_ok = obj_resp == obj_gt
                if not name_ok:
                    # 退回子串匹配，容忍冠词/复数
                    name_ok = obj_resp in obj_gt or obj_gt in obj_resp
            elif not obj_gt:
                # GT 没有物体名（eqa 样本），只要 index 对就算对
                name_ok = True

            if not name_ok:
                return -0.5

            # 物体名对了，算基础 reward 1.0
            reward = 1.0

            # Semantic Similarity for Answer
            def extract_answer(text):
                parts = re.split(r"Answer:", text, flags=re.IGNORECASE)
                if len(parts) > 1:
                    return parts[1].strip()
                return ""

            ans_resp = extract_answer(response)
            ans_gt = extract_answer(ground_truth)

            if ans_resp and ans_gt:
                sim = difflib.SequenceMatcher(None, ans_resp, ans_gt).ratio()
                reward += 1 * sim

            return reward

        # --- 交叉惩罚 ---
        if cat_gt == "memory" and cat_resp == "frontier":
            return -1.0
        if cat_gt == "frontier" and cat_resp == "memory":
            return -1.0

    return 0.0


def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = 0.1) -> list[dict[str, float]]:
    scores = []
    for reward_input in reward_inputs:
        response = reward_input["response"]
        
        # Apply the same Qwen2.5-VL format handling as in math.py just in case
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", response)
        
        format_score = format_reward(response)
        accuracy_score = accuracy_reward(response, reward_input["ground_truth"])
        
        scores.append(
            {
                "overall": (1 - format_weight) * accuracy_score + format_weight * format_score,
                "format": format_score,
                "accuracy": accuracy_score,
            }
        )

    return scores
