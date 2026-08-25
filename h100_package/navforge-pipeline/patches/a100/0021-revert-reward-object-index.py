#!/usr/bin/env python3
"""在 A100 上把 reward_function/nav_v1.py 回退到收紧 Object-index 之前的判据。

用法：
    python 0021-revert-reward-object-index.py <SAGE_SRC>
    # 例：python 0021-revert-reward-object-index.py /workdir/szx/NavForge_TEST/SAGE

# 更正 & 背景

Object-index 门槛**不是未记录的临时改动**——它是已有的具名补丁
`0005-sage-nav-reward-require-object-index.patch`（配合 0004 使用），
早就在 patches/ 里，是被批准过的。这里要撤的是"应用 0005 之后训练
表现"，不是"补一个漏掉的补丁"。

诊断没错：评测器要求 Memory 答案带 Object j，旧判据给一个评测判不出来
的格式打满分。但今天训练 40 分钟早停：模型当前的输出习惯还没跟上这个
新门槛——Memory 类 5 次采样全部拿不到 Object j，format_reward 全 0，
组内零方差，GRPO 拿不到梯度，很快撞上 NoGradientLeft。

PI 决定：先回退，训练跑起来；Object-index 精度换个更软的路径处理
（比如先在 prompt 里明确要求格式，观察模型是否学会带 Object j，
再考虑重新收紧）。

# 这个脚本做什么、以及它和 0005 的关系

只把 format_reward / accuracy_reward 两个函数的判据部分改回 0005 之前
的样子，**不碰**语义相似度加分、类别/编号惩罚分支、compute_score。

★ 落地之后的正确心智模型：**0005 已被 0021 撤销**。
  - 这台机器（已经打过 0005）：跑这个脚本，在原地撤销。
  - 任何全新 SAGE checkout（比如 H100）：**跳过 0005，不要打了再撤**，
    直接不应用它即可达到同样的最终状态。
  - 以后如果要重新收紧 Object-index，判据本身没变，但需要先确认模型的
    输出习惯已经跟上（比如统计 rollout 里 Memory 答案带 Object j 的比例），
    不能只改 reward 不管模型是否学得会。
"""
import ast
import shutil
import sys
from pathlib import Path

OLD = '''# ---------------------------------------------------------------------------
# The accepted formats are dictated by the evaluator, not by this file.
#
#   src/eval_utils_gpt_goatbench.py :: explore_step
#       snapshot_match = re.search(r"(?:Snapshot|Memory Image)\\s+(\\d+)", ...)
#       object_match   = re.search(r"Object\\s+(\\d+)", ...)
#       if snapshot_match and object_match:   -> memory answer
#       elif frontier_match:                  -> frontier answer
#       else: response.split(",")[0].strip().split(" ")   -> ValueError, retry
#
# A memory answer WITHOUT "Object j" therefore does not parse at all: it fails
# the split, retries three times and yields None.  Rewarding "Memory Image i"
# during training taught the policy to emit exactly what the benchmark throws
# away -- that is the abort_parse bucket (round 0: 55/278 = 19.8%).
#
# These patterns are deliberately a little STRICTER than the evaluator (they
# also require the "\\nAnswer:" / "\\nReason:" line the prompt asks for).  Being
# stricter is safe: everything rewarded here is certainly parseable at eval.
# Being looser would not be.
# ---------------------------------------------------------------------------
FRONTIER_FORMAT = re.compile(r"Frontier\\s+Image\\s+\\d+\\s*\\n\\s*Reason:", re.IGNORECASE)
MEMORY_FORMAT = re.compile(
    r"Memory\\s+Image\\s+\\d+\\s*,\\s*Object\\s+\\d+\\s*\\n\\s*Answer:", re.IGNORECASE)

FRONTIER_CHOICE = re.compile(r"Frontier\\s+Image\\s+(\\d+)", re.IGNORECASE)
MEMORY_CHOICE = re.compile(
    r"Memory\\s+Image\\s+(\\d+)\\s*,\\s*Object\\s+(\\d+)", re.IGNORECASE)


def parse_choice(text: str):
    """-> ("memory", image_idx, object_idx) | ("frontier", image_idx, None) | None"""
    m = MEMORY_CHOICE.search(text)
    if m:
        return ("memory", int(m.group(1)), int(m.group(2)))
    f = FRONTIER_CHOICE.search(text)
    if f:
        return ("frontier", int(f.group(1)), None)
    return None


def format_reward(response: str) -> float:
    # Check for strict format:
    # 1. "Frontier Image i\\nReason:..."
    # 2. "Memory Image i, Object j\\nAnswer:..."
    if FRONTIER_FORMAT.search(response) or MEMORY_FORMAT.search(response):
        return 1.0
    return 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    # Ensure strict format compliance first
    if format_reward(response) == 0.0:
        return -10.0

    # Capture category, image index and (for memory) object index
    match = parse_choice(response)
    gt_match = parse_choice(ground_truth)

    if match and gt_match:
        cat_resp, idx_resp, obj_resp = match
        cat_gt, idx_gt, obj_gt = gt_match

        # A memory answer names an image AND an object; the object is the actual
        # navigation target, so a wrong object is a wrong target -- scored the
        # same as a wrong image index.
        if cat_resp == cat_gt == "memory" and idx_resp == idx_gt and obj_resp != obj_gt:
            return -0.5

        if cat_resp == cat_gt and idx_resp == idx_gt:'''

NEW = '''def format_reward(response: str) -> float:
    # Check for strict format:
    # 1. "Frontier Image i\\nReason:..."
    # 2. "Memory Image i\\nAnswer:..."

    # Using regex to match start of string or newline, allowing for whitespace flexibility
    # We look for "Frontier Image <num>" followed by newline and "Reason:"
    frontier_pattern = re.compile(r"Frontier\\s+Image\\s+\\d+\\s*\\n\\s*Reason:", re.IGNORECASE)

    # We look for "Memory Image <num>" followed by newline and "Answer:"
    memory_pattern = re.compile(r"Memory\\s+Image\\s+\\d+\\s*\\n\\s*Answer:", re.IGNORECASE)

    if frontier_pattern.search(response) or memory_pattern.search(response):
        return 1.0
    return 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    if format_reward(response) == 0.0:
        return -10.0

    # Capture category and index
    pattern = r"(Memory|Frontier)\\s+Image\\s+(\\d+)"

    match = re.search(pattern, response, re.IGNORECASE)
    gt_match = re.search(pattern, ground_truth, re.IGNORECASE)

    if match and gt_match:
        # Check both category and index
        # Normalize category to lowercase for comparison
        cat_resp = match.group(1).lower()
        idx_resp = int(match.group(2))

        cat_gt = gt_match.group(1).lower()
        idx_gt = int(gt_match.group(2))

        if cat_resp == cat_gt and idx_resp == idx_gt:'''


def main():
    if len(sys.argv) != 2:
        print("用法: python 0021-revert-reward-object-index.py <SAGE_SRC>")
        return 2
    target = Path(sys.argv[1]) / "Evolution/examples/reward_function/nav_v1.py"
    if not target.is_file():
        print("找不到: %s" % target)
        return 2

    src = target.read_text(encoding="utf-8")
    if OLD not in src:
        if NEW in src:
            print("已经是回退后的状态，无需再改：%s" % target)
            return 0
        print("!! 待替换文本没有原样匹配到 —— 文件可能已经被改过或版本不同。")
        print("   没有做任何改动。把文件内容发回去人工核对。")
        return 1

    backup = target.with_suffix(target.suffix + ".before_0021")
    shutil.copy2(target, backup)
    target.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")

    try:
        ast.parse(target.read_text(encoding="utf-8"))
    except SyntaxError as e:
        shutil.copy2(backup, target)
        print("!! 替换后语法检查失败，已自动复原原文件: %s" % e)
        return 1

    print("✅ 已回退: %s" % target)
    print("   备份: %s" % backup)
    print("   ⚠ 训练进程如果正在跑，这份改动**不会**被它读取（已 import 进内存）。")
    print("     先 bin/stop_train.sh <臂> next 停掉，改完再重开。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
