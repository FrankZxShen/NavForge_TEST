#!/usr/bin/env python3
"""把 reward_function/nav_v1.py 恢复成要求 "Object j" 的版本（即补丁 0005 的状态）。

用法：
    python 0022-restore-reward-object-index.py <SAGE_SRC>

# 这是在撤销什么

昨天的 0021 把 reward 回退成「Memory 答案不要求 Object j」，那是**错的**，
本脚本撤销它。作废 0021，改用本脚本。

# 为什么 0021 是错的（证据，不是推测）

`nav_dataset.py :: nav_instruction`（补丁 0004 引入）**明确要求模型输出**：

    "Memory Image i, Object j\\nAnswer: [Answer]"

而 0021 把 reward 的正则改回了 `Memory\\s+Image\\s+\\d+\\s*\\n\\s*Answer:` ——
中间没有 ", Object j" 的位置。实测：

    模型按 prompt 输出 "Memory Image 1, Object 2\\nAnswer: ..."
      0021 之后的 reward 认不认： False   ← 中间那段让正则匹配不上
      0005      的 reward 认不认： True

后果：**所有 Memory 类回答一律 format_reward=0 → accuracy_reward=-10**，
只有 Frontier 类能过。训练日志里 format_reward 起点 0.1883、accuracy 起点
-8.13，全都对得上；而模型 6 步内学会的是「干脆别用 Memory 格式」——
也就是学会输出评测器一定会丢弃的东西（0005 当初要修的正是这个）。

对照 784 步健康参照运行：format_reward 从第 1 步就是 1.0000，
accuracy 784 步里一次都没有为负。那才是 prompt 与 reward 对齐时的样子。

★ 教训：**0004 与 0005 是配套的，只撤其中一个必然制造矛盾。**
"""
import ast
import shutil
import sys
from pathlib import Path

# 0021 之后的状态（要被替换掉的）
OLD = '''def format_reward(response: str) -> float:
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

# 恢复成 0005 的状态
NEW = '''# ---------------------------------------------------------------------------
# The accepted formats are dictated by the evaluator AND by the training prompt,
# which must agree.  Both require "Object j" for a memory answer:
#
#   评测端 src/eval_utils_gpt_goatbench.py :: explore_step
#       snapshot_match AND object_match 两个都要匹配上才算 memory 答案
#   训练端 verl/utils/nav_dataset.py :: nav_instruction（补丁 0004）
#       "Memory Image i, Object j\\nAnswer: [Answer]"
#
# ★ 2026-08-24 教训：这里一度被 0021 回退成不要求 Object j，但 nav_instruction
#   那边没有一起回退，于是模型照 prompt 输出的东西 reward 反而不认 ——
#   所有 Memory 类回答 format_reward=0 → -10，format 起点掉到 0.1883。
#   0004 与 0005 是配套的，只撤其中一个必然制造矛盾。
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


def main():
    if len(sys.argv) != 2:
        print("用法: python 0022-restore-reward-object-index.py <SAGE_SRC>")
        return 2
    target = Path(sys.argv[1]) / "Evolution/examples/reward_function/nav_v1.py"
    if not target.is_file():
        print("找不到: %s" % target)
        return 2

    src = target.read_text(encoding="utf-8")
    if OLD not in src:
        if "MEMORY_FORMAT" in src and "Object" in src:
            print("已经是要求 Object j 的状态（0005），无需再改：%s" % target)
            return 0
        print("!! 待替换文本没有原样匹配到 —— 文件版本对不上。")
        print("   没有做任何改动。把文件内容发回去人工核对。")
        return 1

    backup = target.with_suffix(target.suffix + ".before_0022")
    shutil.copy2(target, backup)
    target.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")

    try:
        ast.parse(target.read_text(encoding="utf-8"))
    except SyntaxError as e:
        shutil.copy2(backup, target)
        print("!! 替换后语法检查失败，已自动复原: %s" % e)
        return 1

    # 自检：prompt 要求的格式，改完之后 reward 认不认
    import importlib.util
    spec = importlib.util.spec_from_file_location("navchk", target)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mem = "Memory Image 1, Object 2\nAnswer: The mug is on the kitchen counter."
    fro = "Frontier Image 0\nReason: The hallway likely leads to the living room."
    ok = (m.format_reward(mem) == 1.0 and m.format_reward(fro) == 1.0
          and m.accuracy_reward(mem, mem) > 0)
    if not ok:
        shutil.copy2(backup, target)
        print("!! 自检失败：改完之后 reward 仍不认 prompt 要求的格式，已复原")
        return 1

    print("✅ 已恢复（要求 Object j，与 nav_instruction 对齐）: %s" % target)
    print("   备份: %s" % backup)
    print("   自检: prompt 示例的 Memory/Frontier 格式 format_reward 都是 1.0 ✓")
    print("   ⚠ 训练进程如果在跑，改动不会被已 import 的进程读取，需要停掉重开。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
