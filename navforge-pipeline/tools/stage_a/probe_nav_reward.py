#!/usr/bin/env python3
"""拷问 SAGE 的 reward —— **不用 ray、不用 GPU、不用起训练器**。

# 卡 24 的修正：判据换成"组内"，卡 23 那版是我写错的

卡 23 我用**全体样本的标准差**判"有没有 advantage"，得出 `std 0.803 ⇒ OK`。
**错了。** GRPO 的 advantage 是**同一个 prompt 的 n 条 rollout 之间**算的
（组内均值/标准差归一化），组间差异一点用没有。

把卡 23 的 8 条 train rollout 按 n=2 连续配对：

    组0  rewards=[+1.00, -0.80]  极差 1.800  OK
    组1  rewards=[+1.00, +1.00]  极差 0.000  ← ADVANTAGE=0，无梯度
    组2  rewards=[-0.35, -0.35]  极差 0.000  ← ADVANTAGE=0，无梯度
    组3  rewards=[+1.00, -0.80]  极差 1.800  OK

**4 组里 2 组白跑。** 全体标准差 0.803 完全掩盖了这件事。
⇒ 本版的头号指标是 **有效组比例**（组内奖励极差 > 0 的组占比）。

# 第二个指标：判别力 = 模型比"恒答同一个"强多少

卡 23 实测（108 条 rollout）：

    GT 的取值 ：Frontier 0:42  1:14  2:2 ｜ Memory 0:16  1:20  2:10  3:4   （7 种）
    模型输出  ：Frontier 0:96  Memory 0:12                                （2 种）

    模型 acc 0.407  vs  恒答 `Frontier Image 0` 的基线 0.389   ⇒ 差 +0.019（2 条）
    另一次   0.417  vs                            0.426   ⇒ 差 −0.009（比基线还差）

**"选对率 0.41"不是答对四成，是答案恰好是 0 号的基率。** base 模型判别力 ≈ 0。
所以本版一律同时报 `恒答基线` 和 `lift_over_constant`，**不许只报 accuracy**。

# format 那条仍然要看（卡 23 已证不是瓶颈）

`nav_v1.py:41-42`：格式不合直接 **−10.0**。卡 23 实测 base Qwen3-VL-2B
**format 通过率 = 1.000，−10 零条** ⇒ 这条已经不是瓶颈，但保留监控（回归用）。

# 用法

    python -m tools.stage_a.probe_nav_reward --selftest --sage-root <SAGE>
    # rollouts.jsonl 每行 {"response":..., "ground_truth":..., "group_id":...}
    # 没有 group_id 就给 --group-size N 按连续 N 条配对（会明确警告这是假设）
    python -m tools.stage_a.probe_nav_reward --sage-root <SAGE> \\
      --responses rollouts.jsonl --group-size 8 --out report.json

退出码 0 = 判级 OK；2 = WEAK / BLOCK（**别放量训练**）。
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import os
import re
import sys

GT_FRONTIER = "Frontier Image 2\nReason: "
GT_MEMORY = "Memory Image 1, Object 0\nAnswer: "
CHOICE = re.compile(r"(Memory|Frontier)\s+Image\s+(\d+)", re.IGNORECASE)

# 卡 23 已结案的固定用例：证明 scorer 接受我们 answer="" 的 GT
CASES = [
    ("正确选择 + 空 Reason 的 GT", "Frontier Image 2\nReason: the sofa is visible",
     GT_FRONTIER, lambda s: s["accuracy"] == 1.0),
    ("选错索引", "Frontier Image 3\nReason: x", GT_FRONTIER,
     lambda s: s["accuracy"] == -0.5),
    ("该选 Frontier 却选了 Memory", "Memory Image 0, Object 0\nAnswer: a mug", GT_FRONTIER,
     lambda s: s["accuracy"] == -1.0),
    ("Memory 正确（GT 的 answer 为空 ⇒ 没有相似度加成）",
     "Memory Image 1, Object 0\nAnswer: a red mug", GT_MEMORY, lambda s: s["accuracy"] == 1.0),
    ("★ 格式不合 ⇒ -10（组内若全不合格就彻底没梯度）", "I think image 2 is best",
     GT_FRONTIER, lambda s: s["accuracy"] == -10.0 and s["format"] == 0.0),
]


def load_scorer(sage_root):
    """按文件路径加载 `nav_v1.py`，绕开 verl 的包 __init__（那要 yaml/ray 一整套）。"""
    path = os.path.join(sage_root, "Evolution", "examples", "reward_function", "nav_v1.py")
    if not os.path.isfile(path):
        raise RuntimeError("找不到 %s —— --sage-root 指对了吗？" % path)
    spec = importlib.util.spec_from_file_location("sage_nav_reward", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sage_nav_reward"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cases(mod, verbose=True):
    ok = True
    for label, resp, gt, pred in CASES:
        s = mod.compute_score([{"response": resp, "ground_truth": gt}])[0]
        good = bool(pred(s))
        if verbose:
            print("[%s] %-44s overall=%+.2f format=%.0f accuracy=%+.1f"
                  % ("PASS" if good else "FAIL", label, s["overall"], s["format"],
                     s["accuracy"]))
        ok &= good
    return ok


def _choice(text):
    m = CHOICE.search(text or "")
    return (m.group(1).title(), int(m.group(2))) if m else None


def group_stats(rows, scores, group_size=None, tol=1e-9):
    """按 group_id（或连续 group_size 条）分组，算**组内**奖励极差。

    ★ 这是本模块的头号指标：组内极差 = 0 ⇒ GRPO 的 advantage = 0 ⇒ 该组无梯度。
    """
    groups = collections.OrderedDict()
    for i, (r, s) in enumerate(zip(rows, scores)):
        if "group_id" in r:
            gid = r["group_id"]
        elif group_size:
            gid = i // int(group_size)
        else:
            gid = i                       # 没分组信息 ⇒ 每条自成一组（极差恒 0）
        groups.setdefault(gid, []).append(s["overall"])

    spreads, sizes, dead = [], [], []
    n_solved, n_stuck = 0, 0
    for gid, vals in groups.items():
        sp = max(vals) - min(vals)
        spreads.append(sp)
        sizes.append(len(vals))
        if sp <= tol:
            dead.append((gid, round(vals[0], 3), len(vals)))
            # ★★ 卡 30：死组分两种，只有一种是问题。
            #   全对（reward > 0）= 模型**已经会了**，没什么可学 —— 无害，本来就该没梯度；
            #   全错（reward ≤ 0）= 8 次都没蒙对 —— **这种才是真的卡住了**。
            #   卡 29 的 0.281 判 BLOCK 是我的闸门太粗：它把"已经会了"也算成了失败。
            if vals[0] > 0:
                n_solved += 1
            else:
                n_stuck += 1
    n_eff = sum(1 for sp in spreads if sp > tol)
    ng = max(len(groups), 1)
    return {"n_groups": len(groups), "n_effective": n_eff,
            "effective_group_rate": round(n_eff / ng, 4),
            "n_dead_solved": n_solved, "n_dead_stuck": n_stuck,
            "dead_solved_rate": round(n_solved / ng, 4),
            "dead_stuck_rate": round(n_stuck / ng, 4),
            "mean_group_spread": round(sum(spreads) / max(len(spreads), 1), 4),
            "median_group_size": sorted(sizes)[len(sizes) // 2] if sizes else 0,
            "dead_groups": dead[:8]}


def index_diversity(rows):
    """★ 卡 25：模型到底说出过几种索引 —— 这是有效组比例堵不住的漏洞。

    卡 24 实测：三格 128 条 rollout，**索引 127 次是 0**（另 1 次格式违规），
    1/2/3 一次都没出现。于是"组"之所以活，只是 8~16 次里偶然有一次把
    `Frontier` 说成了 `Memory` —— 类别摇摆，不是索引判别。

    按偏离率 p≈0.031 拟合二项 `1−(1−p)^n`：n=8 → 0.223、n=16 → 0.396、
    **n=32 → 0.635**，与实测 0.250 / 0.500 吻合。也就是说
    **把 n 推到 32 就能机械地越过 0.6 的闸门** —— 那是在钻闸门的空子。
    ⇒ 判级必须**同时**要求索引多样性，否则 OK 不作数。
    """
    idx = collections.Counter()
    for r in rows:
        c = _choice(r.get("response", ""))
        if c:
            idx[c[1]] += 1
    n = sum(idx.values())
    ent = 0.0
    for v in idx.values():
        q = v / n
        ent -= q * math.log(q, 2)
    top = idx.most_common(1)[0] if idx else (None, 0)
    return {"n_distinct_index": len(idx),
            "index_entropy_bits": round(ent, 4),
            "index_hist": dict(sorted(idx.items())),
            "top_index_share": round(top[1] / max(n, 1), 4)}


def accuracy_by_gt_index(rows):
    """★ 卡 25：按 **GT 的索引** 分层看准确率 —— 位置偏置的直接签名。

    若模型恒答 0，则 `GT 索引 = 0` 那层准确率接近 1、其余层接近 0。
    这一条能把"任务太难"和"模型根本没在选"分开，**不需要任何新数据**。
    """
    lay = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        g, s = _choice(r.get("ground_truth", "")), _choice(r.get("response", ""))
        if g is None:
            continue
        lay[g[1]][1] += 1
        if s == g:
            lay[g[1]][0] += 1
    return {i: {"n": t, "acc": round(h / t, 4)} for i, (h, t) in sorted(lay.items())}


def category_breakdown(rows):
    """按 GT 类别拆开：**选对类别了吗？选对类别之后索引挑对了吗？**

    ★★ 卡 28 最重要的结果就藏在这里，而总 accuracy 把它糊住了：

        easy 臂 GT 全是 Memory ｜ 模型 84 次里 43 次说 Frontier（必错）
        但它**一旦说 Memory，41 次挑对 39 次 = 95.1%**
        总 accuracy 只有 0.464，看着像"没在看图"，其实是两件事被平均掉了：
          ① 该不该现在回答（类别）—— 错得很厉害
          ② 哪张图是答案（索引）—— 几乎全对

    所以本函数一律报**条件准确率**：`acc | 类别选对`，
    并给一个"若与图无关时该是多少"的独立基线（按 GT 边缘分布配对）。
    """
    out = {}
    by_cat = collections.defaultdict(list)
    for r in rows:
        g, s = _choice(r.get("ground_truth", "")), _choice(r.get("response", ""))
        if g is not None:
            by_cat[g[0]].append((g, s))
    for cat, pairs in sorted(by_cat.items()):
        n = len(pairs)
        gt_idx = collections.Counter(g[1] for g, _s in pairs)
        same = [(g, s) for g, s in pairs if s is not None and s[0] == cat]
        m = len(same)
        k = sum(1 for g, s in same if s[1] == g[1])
        # 独立基线：模型选了索引 i 时，GT 恰好也是 i 的概率 = P(GT=i | GT 类别=cat)
        exp = sum(gt_idx.get(s[1], 0) / float(n) for _g, s in same)
        out[cat] = {
            "n": n,
            "picked_same_category": m,
            "category_rate": round(m / max(n, 1), 4),
            "index_correct_given_category": k,
            "acc_given_category": round(k / max(m, 1), 4),
            "chance_given_category": round(exp / max(m, 1), 4),
            "lift_given_category": round((k - exp) / max(m, 1), 4),
            "gt_index_hist": dict(sorted(gt_idx.items())),
        }
    return out


def group_sanity(rows):
    """★ 卡 29：**一个 GRPO 组 = 同一个 prompt 的 n 条 rollout ⇒ 组内 GT 必须完全相同。**

    卡 28 的 probe：38 条互相独立的题，却只分了 3 个组，于是
    `effective_group_rate = 1.0` 完全是假的。这条检查能一眼看穿：
    组内出现两种 GT ⇒ group_id 打错了。
    """
    if not any("group_id" in r for r in rows):
        return {"has_group_id": False, "n_groups": 0, "n_mixed_gt_groups": 0,
                "sizes": {}, "ok": False,
                "why": "没有 group_id ⇒ 组内统计不可信"}
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(r.get("group_id"), []).append(r.get("ground_truth", ""))
    mixed = [k for k, v in g.items() if len(set(v)) > 1]
    sizes = collections.Counter(len(v) for v in g.values())
    # ★★ 卡 30：只查"组内 GT 一致"是**必要非充分**。
    #   卡 29 的 probe 把 84 条按 **GT 的取值**分成 3 组（大小 40/26/18），
    #   组内 GT 当然一致 —— 我的检查放行了，但那根本不是 GRPO 的组。
    #   真正的 GRPO 组是"同一个 prompt 的 n 条 rollout" ⇒ **组大小必须整齐相等**。
    uneven = len(sizes) > 1
    ok = (not mixed) and (not uneven)
    why = "组内 GT 一致且大小整齐 ✅"
    if mixed:
        why = ("**%d 个组里出现了不止一种 GT ⇒ group_id 打错了，"
               "组内统计全部作废**" % len(mixed))
    elif uneven:
        why = ("**组大小不齐（%s）⇒ 这不是 GRPO 的组。**"
               "GRPO 的组 = 同一个 prompt 的 n 条 rollout，大小必然都等于 rollout.n。"
               "看着像是按 GT 取值或 batch 序号分的 ⇒ 组内统计作废"
               % dict(sorted(sizes.items())))
    return {"has_group_id": True, "n_groups": len(g), "n_mixed_gt_groups": len(mixed),
            "mixed_examples": mixed[:5], "sizes": dict(sorted(sizes.items())),
            "uneven_sizes": uneven, "ok": ok, "why": why}


def discrimination(rows):
    """判别力：模型 accuracy 相对"恒答同一个"的提升。

    ★ 卡 23 教训：`accuracy` 单独看会骗人 —— 0.407 看着像"答对四成"，
    其实等于 GT 恰好是 `Frontier Image 0` 的基率（0.389）。
    """
    gts = [_choice(r.get("ground_truth", "")) for r in rows]
    rsp = [_choice(r.get("response", "")) for r in rows]
    n = len(rows)
    acc = sum(1 for g, s in zip(gts, rsp) if g is not None and g == s) / max(n, 1)
    cnt = collections.Counter(g for g in gts if g is not None)
    best = cnt.most_common(1)[0] if cnt else (None, 0)
    base = best[1] / max(n, 1)
    return {"accuracy": round(acc, 4),
            "best_constant_answer": ("%s Image %d" % best[0]) if best[0] else "",
            "constant_baseline": round(base, 4),
            "lift_over_constant": round(acc - base, 4),
            "n_distinct_gt": len(cnt),
            "n_distinct_response": len({s for s in rsp if s is not None}),
            "gt_hist": dict(sorted(("%s%d" % (k[0][0], k[1]), v) for k, v in cnt.items())),
            "resp_hist": dict(sorted(
                ("%s%d" % (k[0][0], k[1]), v)
                for k, v in collections.Counter(s for s in rsp if s).items()))}


def basic_stats(scores):
    n = len(scores)
    vals = [s["overall"] for s in scores]
    mean = sum(vals) / max(n, 1)
    var = sum((v - mean) ** 2 for v in vals) / max(n, 1)
    return {"n": n,
            "format_rate": round(sum(1 for s in scores if s["format"] == 1.0) / max(n, 1), 4),
            "n_minus10": sum(1 for s in scores if s["accuracy"] == -10.0),
            "overall_mean": round(mean, 4),
            "overall_std_GLOBAL_DO_NOT_USE_AS_GATE": round(math.sqrt(var), 4)}


def grade(eff_rate, fmt_rate, lift, n_distinct_index=None, stuck_rate=None):
    """判级。**两条硬要求：有效组比例 AND 索引多样性**（卡 25 补第二条）。

    只看有效组比例是有漏洞的 —— 提高 `rollout.n` 能机械地把它顶过 0.6，
    但组内方差全来自 Frontier/Memory 的类别摇摆，索引恒为 0。
    **索引才是 frontier 选择本身**，所以它单独一票否决。
    """
    if fmt_rate < 0.1:
        return "BLOCK", "格式几乎全不合 ⇒ 组内全 −10，先解决格式"
    if n_distinct_index is not None and n_distinct_index <= 1:
        return "BLOCK", ("**索引塌缩**：模型只说得出 1 种索引 ⇒ GRPO 只能对已采样的"
                         "动作重加权，永远发现不了别的 frontier。**放量无用**，"
                         "先查图文对齐 / SFT 暖启")
    # ★★ 卡 30：判据从"有效组比例"改成"**卡住组比例**"。
    #   死组分两种，只有"全错"那种是问题；"全对"是模型已经会了，本来就该没梯度。
    #   卡 29 实测 eff=0.281 判 BLOCK —— 但抽样看死组，一半是 +1.0（已经会了）
    #   ⇒ 老闸门把"已经学会"记成了失败，太粗。
    if stuck_rate is None:
        stuck_rate = max(0.0, 1.0 - eff_rate)      # 拿不到就退回老口径（保守）
    if stuck_rate <= 0.40 and eff_rate >= 0.20:
        tag, why = "OK", ("卡住组 %.0f%%、有效组 %.0f%% —— 这是 RL 正常的起点，"
                          "可以谈放量" % (100 * stuck_rate, 100 * eff_rate))
    elif stuck_rate <= 0.60:
        tag, why = "WEAK", ("卡住组 %.0f%% 偏高 ⇒ 先提 rollout.n / 调温"
                            % (100 * stuck_rate))
    else:
        tag, why = "BLOCK", ("卡住组 %.0f%% —— 大多数题 %s 次都没蒙对，"
                             "**别放量**，先 SFT 暖启" % (100 * stuck_rate, "n"))
    if lift <= 0.0 and tag == "OK":
        why += "；⚠ 但判别力 ≤ 恒答基线，模型还没在看图"
    return tag, why


def wilson(k, n, z=1.96):
    """Wilson 95% CI —— 4 个组的时候区间宽 0.65，什么也判不了（卡 24 的教训）。"""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


# ---------------------------------------------------------------------------
def selftest(sage_root):
    mod = load_scorer(sage_root)
    ok = run_cases(mod)

    def sc(rows):
        return mod.compute_score([{"response": r["response"],
                                   "ground_truth": r["ground_truth"]} for r in rows])

    F0 = "Frontier Image 0\nReason: x"
    F1 = "Frontier Image 1\nReason: x"
    M0 = "Memory Image 0, Object 0\nAnswer: x"
    gtF0, gtF1 = "Frontier Image 0\nReason: ", "Frontier Image 1\nReason: "

    # ★ 复刻卡 23 的实测形态：n=2，两组同答（死组）、两组摇摆（活组）
    c23 = [{"response": F0, "ground_truth": gtF0}, {"response": M0, "ground_truth": gtF0},
           {"response": F0, "ground_truth": gtF0}, {"response": F0, "ground_truth": gtF0},
           {"response": F0, "ground_truth": gtF1}, {"response": F0, "ground_truth": gtF1},
           {"response": F0, "ground_truth": gtF0}, {"response": M0, "ground_truth": gtF0}]
    g23 = group_stats(c23, sc(c23), group_size=2)
    b23 = basic_stats(sc(c23))

    # 全死：每组两条都一样
    dead = [{"response": F0, "ground_truth": gtF0}] * 8
    gdead = group_stats(dead, sc(dead), group_size=2)
    # 全活：每组一对一错
    alive = []
    for _ in range(4):
        alive += [{"response": F0, "ground_truth": gtF0},
                  {"response": F1, "ground_truth": gtF0}]
    galive = group_stats(alive, sc(alive), group_size=2)

    # 退化模型：GT 有 4 种、模型只输出 1 种 ⇒ lift 应当 ≈ 0
    degen = [{"response": F0, "ground_truth": g} for g in
             [gtF0] * 5 + [gtF1] * 3 + ["Memory Image 0, Object 0\nAnswer: "] * 2]
    ddeg = discrimination(degen)
    # 有判别力的模型：全对
    good = [{"response": F0, "ground_truth": gtF0}] * 5 + \
           [{"response": F1, "ground_truth": gtF1}] * 5
    dgood = discrimination(good)

    # ★ 卡 25：索引塌缩（复刻卡 24 的 128 条）vs 索引多样
    collapse = [{"response": F0, "ground_truth": gtF0}] * 8 + \
               [{"response": M0, "ground_truth": gtF0}] * 2
    ixc = index_diversity(collapse)
    ixd = index_diversity([{"response": F0, "ground_truth": gtF0}] * 5 +
                          [{"response": F1, "ground_truth": gtF1}] * 5)
    byc = accuracy_by_gt_index([{"response": F0, "ground_truth": gtF0}] * 6 +
                               [{"response": F0, "ground_truth": gtF1}] * 6)

    # ★ 卡 29：复刻卡 28 的形态 —— GT 全是 Memory，一半答 Frontier（必错），
    #   另一半答 Memory 且几乎全对 ⇒ 总 acc 低，条件 acc 高
    gtM0, gtM1 = "Memory Image 0, Object 0\nAnswer: ", "Memory Image 1, Object 0\nAnswer: "
    M1 = "Memory Image 1, Object 0\nAnswer: x"
    _r28 = ([{"response": F0, "ground_truth": gtM0}] * 5 +
            [{"response": F0, "ground_truth": gtM1}] * 5 +
            [{"response": M0, "ground_truth": gtM0}] * 5 +
            [{"response": M1, "ground_truth": gtM1}] * 4 +
            [{"response": M0, "ground_truth": gtM1}] * 1)
    _cb28 = category_breakdown(_r28)
    # 对照：答 Memory 但索引与 GT 无关（真·乱猜）
    _rand = ([{"response": M0, "ground_truth": gtM0}] * 5 +
             [{"response": M1, "ground_truth": gtM0}] * 5 +
             [{"response": M0, "ground_truth": gtM1}] * 5 +
             [{"response": M1, "ground_truth": gtM1}] * 5)
    _bad_g = [{"response": M0, "ground_truth": gtM0, "group_id": 0},
              {"response": M1, "ground_truth": gtM1, "group_id": 0}]
    _ok_g = [{"response": M0, "ground_truth": gtM0, "group_id": 0},
             {"response": M1, "ground_truth": gtM0, "group_id": 0},
             {"response": M0, "ground_truth": gtM1, "group_id": 1},
             {"response": M1, "ground_truth": gtM1, "group_id": 1}]
    # ★ 卡 30：复刻卡 29 的假通过 —— 按 **GT 取值** 分组（大小 40/26/18），
    #   组内 GT 当然一致，但那不是 GRPO 的组
    _bysize = ([{"response": M0, "ground_truth": gtM0, "group_id": "byGT-M0"}] * 4 +
               [{"response": M1, "ground_truth": gtM1, "group_id": "byGT-M1"}] * 2)
    # 死组两种：全对 vs 全错
    _solved = [{"response": M0, "ground_truth": gtM0}] * 4
    _stuck = [{"response": F0, "ground_truth": gtM0}] * 4

    checks = [
        ("★ 空 answer 的 GT 被 scorer 接受（卡 22 结案，回归）", ok, "5/5"),
        ("★ 复刻卡 23：4 组里 2 组无梯度（有效组比例 0.5）",
         g23["n_groups"] == 4 and g23["n_effective"] == 2
         and g23["effective_group_rate"] == 0.5, g23["effective_group_rate"]),
        ("★ 而全体标准差看着很健康（这就是卡 23 判错的原因）",
         b23["overall_std_GLOBAL_DO_NOT_USE_AS_GATE"] > 0.5,
         b23["overall_std_GLOBAL_DO_NOT_USE_AS_GATE"]),
        ("组内全同 ⇒ 有效组比例 0", gdead["effective_group_rate"] == 0.0,
         gdead["effective_group_rate"]),
        ("组内有分歧 ⇒ 有效组比例 1", galive["effective_group_rate"] == 1.0,
         galive["effective_group_rate"]),
        ("死组会被列出来供排查", len(gdead["dead_groups"]) == 4, len(gdead["dead_groups"])),
        ("★ 退化模型（只输出 1 种）⇒ lift ≤ 0",
         ddeg["lift_over_constant"] <= 0.0 and ddeg["n_distinct_response"] == 1,
         (ddeg["accuracy"], ddeg["constant_baseline"], ddeg["lift_over_constant"])),
        ("恒答基线取的是 GT 里最常见的那个",
         ddeg["best_constant_answer"] == "Frontier Image 0", ddeg["best_constant_answer"]),
        ("★ 有判别力的模型 ⇒ lift > 0",
         dgood["lift_over_constant"] > 0.0,
         (dgood["accuracy"], dgood["constant_baseline"])),
        ("判级：0.8→OK / 0.4→WEAK / 0.1→BLOCK",
         (grade(0.8, 1.0, 0.2, 3)[0], grade(0.4, 1.0, 0.2, 3)[0],
          grade(0.1, 1.0, 0.2, 3)[0]) == ("OK", "WEAK", "BLOCK"),
         (grade(0.8, 1.0, 0.2, 3)[0], grade(0.4, 1.0, 0.2, 3)[0],
          grade(0.1, 1.0, 0.2, 3)[0])),
        ("★ 有效组够多但判别力为 0 时，判级里必须点出来",
         "还没在看图" in grade(0.8, 1.0, 0.0, 3)[1], grade(0.8, 1.0, 0.0, 3)[1][-12:]),
        ("格式全崩 ⇒ 直接 BLOCK", grade(1.0, 0.0, 1.0, 3)[0] == "BLOCK",
         grade(1.0, 0.0, 1.0, 3)[0]),
        # --- ★ 卡 25：索引塌缩一票否决 ---
        ("★ 索引只有 1 种 ⇒ 就算有效组 0.9 也 BLOCK（堵住「提 n 过闸」的空子）",
         grade(0.9, 1.0, 0.5, 1)[0] == "BLOCK" and "索引塌缩" in grade(0.9, 1.0, 0.5, 1)[1],
         grade(0.9, 1.0, 0.5, 1)[0]),
        ("★ 复刻卡 24：128 条 rollout 全是索引 0 ⇒ 塌缩被判出",
         ixc["n_distinct_index"] == 1 and ixc["index_entropy_bits"] == 0.0
         and ixc["top_index_share"] == 1.0, ixc["index_hist"]),
        ("索引多样时熵 > 0", ixd["n_distinct_index"] == 2
         and ixd["index_entropy_bits"] == 1.0, ixd["index_entropy_bits"]),
        ("★ 位置偏置签名：GT=0 那层 acc=1，其余层 acc=0",
         byc[0]["acc"] == 1.0 and byc[1]["acc"] == 0.0, {k: v["acc"] for k, v in byc.items()}),
        ("★ 4 个组的 CI 宽 0.65 ⇒ 判不了事（卡 24 的量程问题）",
         round(wilson(1, 4)[1] - wilson(1, 4)[0], 2) == 0.65, wilson(1, 4)),
        ("100 个组的 CI 宽 ≈ 0.19", round(wilson(40, 100)[1] - wilson(40, 100)[0], 2) <= 0.20,
         wilson(40, 100)),
        ("没有 group_id 又没给 group-size ⇒ 每条自成一组（极差恒 0，明显不对劲）",
         group_stats(alive, sc(alive))["effective_group_rate"] == 0.0, 0.0),
        # --- ★ 卡 29：把卡 28 手算出来的那个结果自动化 ---
        ("★ 复刻卡 28：总 acc 低，但「选对类别后」的索引准确率很高",
         abs(_cb28["Memory"]["acc_given_category"] - 0.9) < 1e-9
         and _cb28["Memory"]["category_rate"] == 0.5,
         (_cb28["Memory"]["acc_given_category"], _cb28["Memory"]["category_rate"])),
        ("★ 而总 accuracy 把它糊住了（0.45 看着像没在看图）",
         abs(discrimination(_r28)["accuracy"] - 0.45) < 1e-9,
         discrimination(_r28)["accuracy"]),
        ("条件准确率带独立基线，不是裸报一个数",
         _cb28["Memory"]["chance_given_category"] > 0
         and _cb28["Memory"]["lift_given_category"] > 0.3,
         (_cb28["Memory"]["chance_given_category"],
          _cb28["Memory"]["lift_given_category"])),
        ("★ 真的乱猜时 lift ≈ 0（基线不是摆设）",
         abs(category_breakdown(_rand)["Memory"]["lift_given_category"]) < 0.06,
         category_breakdown(_rand)["Memory"]["lift_given_category"]),
        # --- ★ 卡 29：group_id 打错要能一眼看穿 ---
        ("★ 组内混了两种 GT ⇒ 判 group_id 打错（卡 28：38 条题只分了 3 组）",
         not group_sanity(_bad_g)["ok"] and group_sanity(_bad_g)["n_mixed_gt_groups"] == 1,
         group_sanity(_bad_g)["why"][:24]),
        ("组内 GT 一致且大小整齐 ⇒ 放行",
         group_sanity(_ok_g)["ok"] and group_sanity(_ok_g)["n_groups"] == 2,
         group_sanity(_ok_g)["n_groups"]),
        ("★ 复刻卡 29 的假通过：按 GT 取值分组、大小不齐 ⇒ 必须判出来",
         not group_sanity(_bysize)["ok"] and group_sanity(_bysize)["uneven_sizes"]
         and group_sanity(_bysize)["n_mixed_gt_groups"] == 0,
         group_sanity(_bysize)["sizes"]),
        # --- ★ 卡 30：死组分两种，只有"全错"是问题 ---
        ("★ 全对的死组算「已经会了」，不算失败",
         group_stats(_solved, sc(_solved), 4)["dead_solved_rate"] == 1.0
         and group_stats(_solved, sc(_solved), 4)["dead_stuck_rate"] == 0.0,
         group_stats(_solved, sc(_solved), 4)["dead_solved_rate"]),
        ("★ 全错的死组才算「卡住」",
         group_stats(_stuck, sc(_stuck), 4)["dead_stuck_rate"] == 1.0,
         group_stats(_stuck, sc(_stuck), 4)["dead_stuck_rate"]),
        ("★ 判级改看卡住率：eff 0.28 + 卡住 0.36 ⇒ OK（卡 29 老闸门误判成 BLOCK）",
         grade(0.28, 1.0, 0.2, 3, 0.36)[0] == "OK", grade(0.28, 1.0, 0.2, 3, 0.36)[0]),
        ("卡住率高才 BLOCK", grade(0.28, 1.0, 0.2, 3, 0.70)[0] == "BLOCK",
         grade(0.28, 1.0, 0.2, 3, 0.70)[0]),
        ("拿不到卡住率时退回老口径（保守）",
         grade(0.28, 1.0, 0.2, 3)[0] == "BLOCK", grade(0.28, 1.0, 0.2, 3)[0]),
    ]
    allok = ok
    for lab, good_, got in checks:
        print("[%s] %-54s got=%s" % ("PASS" if good_ else "FAIL", lab, got))
        allok &= bool(good_)
    print("selftest %s" % ("PASS" if allok else "FAIL"))
    return 0 if allok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sage-root", default=os.environ.get("SAGE_ROOT", ""))
    ap.add_argument("--responses", default="",
                    help='JSONL，每行 {"response":..., "ground_truth":..., "group_id":...}')
    ap.add_argument("--group-size", type=int, default=0,
                    help="没有 group_id 时按连续 N 条配对（= rollout.n）")
    ap.add_argument("--out", default="")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.sage_root:
        ap.error("需要 --sage-root（或设 SAGE_ROOT）")
    if a.selftest:
        return selftest(a.sage_root)

    mod = load_scorer(a.sage_root)
    if a.cases or not a.responses:
        print("=" * 84)
        print("固定用例（证明 scorer 接受我们 answer=\"\" 的 GT）")
        print("-" * 84)
        ok = run_cases(mod)
        print("=" * 84)
        if not a.responses:
            return 0 if ok else 2

    rows = []
    with open(a.responses, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    scores = mod.compute_score([{"response": r["response"],
                                 "ground_truth": r.get("ground_truth", "")} for r in rows])
    b = basic_stats(scores)
    g = group_stats(rows, scores, group_size=a.group_size or None)
    d = discrimination(rows)
    ix = index_diversity(rows)
    by = accuracy_by_gt_index(rows)
    cb = category_breakdown(rows)
    gs = group_sanity(rows)
    lo, hi = wilson(g["n_effective"], g["n_groups"])
    tag, why = grade(g["effective_group_rate"], b["format_rate"],
                     d["lift_over_constant"], ix["n_distinct_index"],
                     g.get("dead_stuck_rate"))

    has_gid = gs["has_group_id"]
    print("=" * 84)
    if not gs["ok"] and has_gid:
        print("⚠⚠ **%s**" % gs["why"])
        print("   组数 %d ｜ 组大小分布 %s ｜ 混了 GT 的组示例 %s"
              % (gs["n_groups"], gs["sizes"], gs["mixed_examples"]))
        print("-" * 84)
    if not has_gid:
        if a.group_size:
            print("⚠ JSONL 里没有 group_id ⇒ **假设**连续 %d 条为一组。"
                  "若训练脚本不是这个顺序，下面的组内数字不可信。" % a.group_size)
        else:
            print("⚠ 没有 group_id 也没给 --group-size ⇒ 每条自成一组，"
                  "有效组比例必然是 0。**请给 --group-size（= rollout.n）。**")
    print("样本 %d ｜ format 通过率 %.3f ｜ −10 的条数 %d" % (b["n"], b["format_rate"],
                                                        b["n_minus10"]))
    print("-" * 84)
    print("★ 组内（GRPO 真正用的）：组 %d ｜ **有效组 %d ｜ 有效组比例 %.3f** "
          "95%%CI [%.2f, %.2f]（宽 %.2f）｜ 平均极差 %.3f"
          % (g["n_groups"], g["n_effective"], g["effective_group_rate"],
             lo, hi, hi - lo, g["mean_group_spread"]))
    if hi - lo > 0.25:
        print("   ⚠ **区间太宽，这个数判不了任何事** —— 组数 %d 太少（卡 24 只有 4 个）。"
              "要 CI ≤ 0.2 得约 100 个组。" % g["n_groups"])
    print("   死组拆开：**已经会了 %d（%.3f）｜ 卡住了 %d（%.3f）** "
          "—— 只有后者是问题（★ 卡 30）"
          % (g["n_dead_solved"], g["dead_solved_rate"],
             g["n_dead_stuck"], g["dead_stuck_rate"]))
    if g["dead_groups"]:
        print("   无梯度的组（前 8）：%s" % (g["dead_groups"],))
    print("-" * 84)
    print("★ 判别力：accuracy %.3f ｜ 恒答 `%s` 的基线 %.3f ｜ **lift %+.3f**"
          % (d["accuracy"], d["best_constant_answer"], d["constant_baseline"],
             d["lift_over_constant"]))
    print("   GT 取值 %d 种：%s" % (d["n_distinct_gt"], d["gt_hist"]))
    print("   输出取值 %d 种：%s" % (d["n_distinct_response"], d["resp_hist"]))
    print("-" * 84)
    print("★ 索引多样性（frontier 选择本身）：**说出过 %d 种索引** ｜ 熵 %.3f bits ｜ "
          "最常见索引占 %.3f"
          % (ix["n_distinct_index"], ix["index_entropy_bits"], ix["top_index_share"]))
    print("   索引直方图：%s" % ix["index_hist"])
    if ix["n_distinct_index"] <= 1:
        print("   ⚠ **索引塌缩** —— GRPO 只能对已采样的动作重加权，"
              "`P(其他索引)≈0` 的东西它永远发现不了。**提高 rollout.n 不解决这个。**")
    print("   按 GT 索引分层的准确率（位置偏置签名）：")
    for i, v in by.items():
        bar = "#" * int(round(v["acc"] * 20))
        print("     GT 索引 %d ｜ n=%-4d acc=%.3f  %s" % (i, v["n"], v["acc"], bar))
    print("-" * 84)
    print("★★ 按类别拆开（总 accuracy 会把两件事糊在一起 —— 卡 28 的教训）：")
    for cat, v in cb.items():
        print("   GT=%-8s n=%-4d ｜ 模型也选该类别 %d 次（%.3f）"
              % (cat, v["n"], v["picked_same_category"], v["category_rate"]))
        print("            **选对类别后，索引挑对 %d/%d = %.3f**"
              "（随机基线 %.3f，lift %+.3f）"
              % (v["index_correct_given_category"], v["picked_same_category"],
                 v["acc_given_category"], v["chance_given_category"],
                 v["lift_given_category"]))
    print("-" * 84)
    print("（全体标准差 %.3f —— **不是判据**，卡 23 就是被它骗的）"
          % b["overall_std_GLOBAL_DO_NOT_USE_AS_GATE"])
    print("判级：**%s** —— %s" % (tag, why))
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({**b, **g, **d, **ix,
                       "category_breakdown": cb, "group_sanity": gs,
                       "effective_group_rate_ci": [lo, hi],
                       "accuracy_by_gt_index": {str(k): v for k, v in by.items()},
                       "grade": tag, "grade_why": why,
                       "had_group_id": has_gid, "group_size_assumed": a.group_size},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if tag == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
