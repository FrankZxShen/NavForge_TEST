#!/usr/bin/env python3
"""记忆图数量上限 —— 测量两条曲线 + 实现截断规则（默认不启用）。

# 背景

PI 决定给记忆图加数量上限。截断规则用 prefilter 已经输出的类别排序，
不新增任何模型调用。

# 两条测量曲线

① 正确率（regret_m == 0 的比例）vs 记忆图数量，分桶报
② 若按 prefilter 排序只保留前 K 张，正确答案被切掉的比例 vs K

# 截断规则（实现但先不启用）

1. 每张记忆图的排名 = 它含有的类别里最高的那个排名（在 selected_classes 中的位置）
2. 按此排序保留前 K 张记忆图
3. 每张图内只保留类别在选中列表里的裁图，最多 m 个，同样按排名
4. 总图片数硬上限，超了继续按排名砍
5. 并列时按 rgb_id 确定性排序 —— 同样输入必须给同样结果

# 只读日志格式

每步输出一行 JSON（写到 stderr，不改评测行为）：

    {
      "subtask_id": "...",
      "step": 0,
      "n_snapshots_total": 15,      # prefilter 前
      "n_snapshots_kept": 8,         # prefilter 后
      "n_crops_total": 42,           # prefilter 前所有 snapshot 的裁图总数
      "n_crops_kept": 23,            # prefilter 后保留的裁图数
      "selected_classes": ["tv","sofa",...],  # prefilter 排序
      "snapshot_categories": {       # 每张 snapshot 的类别
        "rgb_001": ["tv","speaker"],
        ...
      },
      "snapshot_crop_counts": {      # 每张 snapshot 保留的裁图数
        "rgb_001": 2,
        ...
      },
      "chosen_snapshot_rgb_id": "rgb_003",  # 选中的 snapshot（若选了 snapshot）
      "chosen_object_idx": 1                  # 选中的 object（若选了 snapshot）
    }

# 用法

    python -m tools.stage_a.memory_graph_truncation --selftest
    python -m tools.stage_a.memory_graph_truncation measure \\
        --records $WORK/sage_records --out $WORK/memory_graph_curves.json
    python -m tools.stage_a.memory_graph_truncation truncation-log \\
        --selftest   # 打印只读日志格式示例
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys


# ============================================================  截断规则

def rank_snapshot_by_prefilter(categories, selected_classes):
    """一张记忆图的排名 = 它含有的类别里在 selected_classes 中最高的排名。

    categories: 这张 snapshot 包含的类别列表
    selected_classes: prefilter 返回的排序类别列表（index 越小越相关）

    返回 (rank, best_category)。rank = inf 表示没有类别在 selected_classes 中。
    """
    if not selected_classes or not categories:
        return (float("inf"), None)
    rank = float("inf")
    best_cat = None
    for cat in categories:
        if cat in selected_classes:
            idx = selected_classes.index(cat)
            if idx < rank:
                rank = idx
                best_cat = cat
    return (rank, best_cat)


def truncate_snapshots(snapshot_categories, selected_classes,
                       K, m=None, max_total=None):
    """按 prefilter 排序截断记忆图。

    参数:
        snapshot_categories: dict[rgb_id, list[str]] —— 每张 snapshot 的类别
        selected_classes: list[str] —— prefilter 排序
        K: 保留前 K 张记忆图
        m: 每张图最多保留 m 个裁图（None = 不限）
        max_total: 总图片数硬上限（None = 不限）

    返回:
        kept_rgb_ids: list[str] —— 保留的 rgb_id（已排序）
        kept_crops: dict[rgb_id, list[str]] —— 每张保留的裁图类别
    """
    # 1. 每张记忆图排名
    ranked = []
    for rgb_id, cats in snapshot_categories.items():
        rank, best_cat = rank_snapshot_by_prefilter(cats, selected_classes)
        ranked.append((rank, rgb_id, cats, best_cat))

    # 5. 并列时按 rgb_id 确定性排序
    ranked.sort(key=lambda x: (x[0], x[1]))

    # 2. 保留前 K 张
    kept = ranked[:K]

    # 3. 每张图内只保留类别在选中列表里的裁图，最多 m 个
    kept_crops = {}
    for rank, rgb_id, cats, best_cat in kept:
        valid = [c for c in cats if c in selected_classes]
        # 按 selected_classes 排序（rank 小的在前）
        valid.sort(key=lambda c: selected_classes.index(c))
        if m is not None:
            valid = valid[:m]
        kept_crops[rgb_id] = valid

    kept_rgb_ids = [x[1] for x in kept]

    # 4. 总图片数硬上限
    if max_total is not None:
        total = sum(len(v) for v in kept_crops.values())
        if total > max_total:
            # 按排名从低到高砍
            flat = []
            for rank, rgb_id, cats, best_cat in kept:
                for cat in kept_crops.get(rgb_id, []):
                    cat_rank = selected_classes.index(cat) if cat in selected_classes else float("inf")
                    flat.append((cat_rank, rgb_id, cat))
            flat.sort(key=lambda x: (x[0], x[1]))
            flat = flat[:max_total]
            new_crops = collections.defaultdict(list)
            for _, rgb_id, cat in flat:
                new_crops[rgb_id].append(cat)
            kept_crops = dict(new_crops)
            kept_rgb_ids = [r for r in kept_rgb_ids if r in kept_crops]

    return kept_rgb_ids, kept_crops


# ============================================================  测量

def _read_jsonl(paths):
    rows = []
    for p in sorted(paths):
        try:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        except OSError:
            continue
    return rows


def load_records(records_dir):
    """读决策记录和 episode 记录。"""
    dec = _read_jsonl(glob.glob(os.path.join(records_dir, "decisions*.jsonl")))
    eps = _read_jsonl(glob.glob(os.path.join(records_dir, "episodes*.jsonl")))
    return dec, eps


def compute_curve1(decisions, episodes):
    """曲线 1：正确率（regret_m == 0）vs 记忆图数量，分桶报。"""
    ep_by_id = {e["subtask_id"]: e for e in episodes}

    # 按 n_snapshots 分桶
    buckets = [(0, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30),
               (31, 35), (36, 40), (41, 50), (51, 100)]
    bucket_data = collections.defaultdict(lambda: {"total": 0, "correct": 0})

    for d in decisions:
        if d.get("aborted"):
            continue
        ns = d.get("n_snapshots", 0)
        regret = d.get("regret_m")
        if regret is None:
            continue

        # 找到所属的桶
        for lo, hi in buckets:
            if lo <= ns <= hi:
                bucket_data[(lo, hi)]["total"] += 1
                if regret == 0.0:
                    bucket_data[(lo, hi)]["correct"] += 1
                break
        else:
            # 超出所有桶
            key = (51, 100)
            bucket_data[key]["total"] += 1
            if regret == 0.0:
                bucket_data[key]["correct"] += 1

    rows = []
    for (lo, hi), v in sorted(bucket_data.items()):
        if v["total"] > 0:
            rows.append({
                "bucket": f"{lo}-{hi}",
                "lo": lo, "hi": hi,
                "total": v["total"],
                "correct": v["correct"],
                "accuracy": round(v["correct"] / v["total"], 4),
            })

    # Overall
    all_with_regret = [d for d in decisions
                       if not d.get("aborted") and d.get("regret_m") is not None]
    total_all = len(all_with_regret)
    correct_all = sum(1 for d in all_with_regret if d["regret_m"] == 0.0)
    rows.append({
        "bucket": "overall",
        "lo": 0, "hi": 999,
        "total": total_all,
        "correct": correct_all,
        "accuracy": round(correct_all / total_all, 4) if total_all else 0.0,
    })

    return rows


def compute_curve2_from_log(log_path):
    """曲线 2：从只读日志计算正确答案被切掉的比例 vs K。

    需要新的只读日志数据（包含 prefilter 排序信息）。
    """
    if not os.path.exists(log_path):
        return None

    rows = _read_jsonl([log_path])
    if not rows:
        return None

    K_values = [4, 6, 8, 12, 16]
    results = []

    for K in K_values:
        kept_total = 0
        correct_kept = 0
        correct_total = 0

        for r in rows:
            selected = r.get("selected_classes", [])
            snapshot_cats = r.get("snapshot_categories", {})
            chosen_rgb = r.get("chosen_snapshot_rgb_id")
            regret = r.get("regret_m")

            if not selected or not snapshot_cats:
                continue

            # 如果这步选了 snapshot，检查它是否在 top-K 里
            if chosen_rgb and regret is not None:
                correct_total += 1
                kept_ids, _ = truncate_snapshots(
                    snapshot_cats, selected, K=K)
                if chosen_rgb in kept_ids:
                    correct_kept += 1

        if correct_total > 0:
            drop_rate = round(1.0 - correct_kept / correct_total, 4)
            results.append({
                "K": K,
                "correct_total": correct_total,
                "correct_kept": correct_kept,
                "correct_dropped": correct_total - correct_kept,
                "drop_rate": drop_rate,
            })

    return results


# ============================================================  只读日志钩子

# 这段代码设计为被 SAGE 评测循环调用。
# 它不改任何行为，只往 stderr 写一行 JSON。
# 实际的钩子在 patch 里挂（见下方）。

_PREFILTER_STATE = {}


def log_prefilter_step(subtask_id, step_idx,
                       snapshot_categories, selected_classes,
                       keep_index, keep_index_snapshot,
                       snapshot_crop_counts_before,
                       chosen_rgb_id=None, chosen_object_idx=None,
                       regret_m=None):
    """只读日志：每步输出一行 JSON 到 stderr。不改任何行为。"""
    n_total = len(snapshot_categories)
    n_kept = len(keep_index)

    # prefilter 前的总裁图数
    n_crops_before = sum(len(v) for v in snapshot_categories.values())
    # prefilter 后的总裁图数
    n_crops_after = sum(len(v) for v in keep_index_snapshot.values())

    row = {
        "subtask_id": subtask_id,
        "step": step_idx,
        "n_snapshots_total": n_total,
        "n_snapshots_kept": n_kept,
        "n_crops_total": n_crops_before,
        "n_crops_kept": n_crops_after,
        "selected_classes": list(selected_classes),
        "snapshot_categories": {k: list(v) for k, v in snapshot_categories.items()},
        "snapshot_crop_counts": {k: len(v) for k, v in keep_index_snapshot.items()},
        "chosen_snapshot_rgb_id": chosen_rgb_id,
        "chosen_object_idx": chosen_object_idx,
        "regret_m": regret_m,
    }
    print(json.dumps(row, ensure_ascii=False), file=sys.stderr)


# ============================================================  CLI

def _print_curve1(rows):
    print("\033[1m== 曲线 1：正确率 vs 记忆图数量\033[0m")
    print(f"  {'桶':<12} {'决策数':>8} {'正确':>8} {'正确率':>8}")
    print("  " + "-" * 40)
    for r in rows:
        mark = " ★" if r["bucket"] == "overall" else ""
        print(f"  {r['bucket']:<12} {r['total']:>8} {r['correct']:>8}"
              f" {r['accuracy']:>8.4f}{mark}")


def _print_curve2(rows):
    if rows is None:
        print("\n\033[1m== 曲线 2：正确答案被切比例 vs K\033[0m")
        print("  需要只读日志数据（含 prefilter 排序信息）")
        print("  请用 --log 指定日志文件，或重新跑评测生成日志")
        return
    print("\n\033[1m== 曲线 2：正确答案被切比例 vs K\033[0m")
    print(f"  {'K':<6} {'总正确':>8} {'保留':>8} {'被切':>8} {'被切比例':>10}")
    print("  " + "-" * 48)
    for r in rows:
        print(f"  {r['K']:<6} {r['correct_total']:>8} {r['correct_kept']:>8}"
              f" {r['correct_dropped']:>8} {r['drop_rate']:>10.4f}")


def _selftest():
    ok, fail = 0, 0

    def check(name, cond, got=""):
        nonlocal ok
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {name}  got={got}")

    # --- rank_snapshot_by_prefilter ---
    sel = ["tv", "sofa", "lamp"]
    r1, c1 = rank_snapshot_by_prefilter(["tv", "lamp"], sel)
    check("rank 找到最高排名", r1 == 0 and c1 == "tv", (r1, c1))
    r2, c2 = rank_snapshot_by_prefilter(["sofa", "lamp"], sel)
    check("rank 找到次高", r2 == 1 and c2 == "sofa", (r2, c2))
    r3, c3 = rank_snapshot_by_prefilter(["table"], sel)
    check("rank 不在列表中", r3 == float("inf"), r3)
    r4, c4 = rank_snapshot_by_prefilter([], sel)
    check("rank 空类别", r4 == float("inf"), r4)
    r5, c5 = rank_snapshot_by_prefilter(["tv"], [])
    check("rank 空 selected", r5 == float("inf"), r5)

    # --- truncate_snapshots ---
    snaps = {
        "a": ["tv", "speaker"],       # best rank 0
        "b": ["sofa", "lamp"],         # best rank 1
        "c": ["table", "chair"],       # best rank inf
        "d": ["lamp", "tv"],           # best rank 0 (tie with a, sorted by rgb_id)
    }
    kept_ids, kept_crops = truncate_snapshots(snaps, sel, K=2)
    check("K=2 保留 a 和 d（rank 0，按 rgb_id）",
          kept_ids == ["a", "d"], kept_ids)
    check("K=2 只保留选中类别裁图",
          all(c in sel for crops in kept_crops.values() for c in crops))

    # K=3
    kept3, crops3 = truncate_snapshots(snaps, sel, K=3)
    check("K=3 保留 a,d,b", kept3 == ["a", "d", "b"], kept3)

    # m 限制
    kept_m, crops_m = truncate_snapshots(snaps, sel, K=4, m=1)
    check("m=1 每张图最多 1 个裁图",
          all(len(v) <= 1 for v in crops_m.values()), crops_m)

    # max_total
    kept_t, crops_t = truncate_snapshots(snaps, sel, K=4, m=2, max_total=3)
    total = sum(len(v) for v in crops_t.values())
    check("max_total=3 截断", total <= 3, total)

    # 确定性：同样输入同样结果
    kept_a, _ = truncate_snapshots(snaps, sel, K=3)
    kept_b, _ = truncate_snapshots(snaps, sel, K=3)
    check("确定性：同样输入同样结果", kept_a == kept_b)

    # --- compute_curve1 ---
    decisions = [
        {"n_snapshots": 3, "regret_m": 0.0, "subtask_id": "s1"},
        {"n_snapshots": 3, "regret_m": 1.5, "subtask_id": "s1"},
        {"n_snapshots": 10, "regret_m": 0.0, "subtask_id": "s2"},
        {"n_snapshots": 10, "regret_m": 2.0, "subtask_id": "s2"},
        {"n_snapshots": 20, "regret_m": 3.0, "subtask_id": "s3"},
    ]
    c1 = compute_curve1(decisions, [])
    check("curve1 有 overall", any(r["bucket"] == "overall" for r in c1))
    overall = [r for r in c1 if r["bucket"] == "overall"][0]
    check("curve1 overall 正确 2/5",
          overall["correct"] == 2 and overall["total"] == 5,
          (overall["correct"], overall["total"]))

    print(f"selftest: {ok}/{ok + fail}")
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    pm = sub.add_parser("measure", help="从决策记录算曲线 1；从日志算曲线 2")
    pm.add_argument("--records", required=True, help="sage_records 目录")
    pm.add_argument("--log", default="", help="只读日志文件（曲线 2）")
    pm.add_argument("--out", default="", help="输出 JSON")

    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    if a.cmd == "measure":
        dec, eps = load_records(a.records)
        c1 = compute_curve1(dec, eps)
        _print_curve1(c1)

        c2 = compute_curve2_from_log(a.log) if a.log else None
        _print_curve2(c2)

        if a.out:
            out = {"curve1": c1, "curve2": c2}
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)
            print(f"\n  → {a.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
