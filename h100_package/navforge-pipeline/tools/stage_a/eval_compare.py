#!/usr/bin/env python3
"""评测比较 —— 先把**测量噪声**摆出来，再谈两臂谁高。

# 为什么必须有这个工具

第 1 轮 held-out（n=139）实测：

    π_0（卡 47 原始记录）     43/139 = 30.94%
    π_0（第 1 轮重跑，同题）  53/139 = 38.13%      ← 同一个模型、同一批题，差 10 个 episode
    π_D                       47/139 = 33.81%
    π_R                       46/139 = 33.09%      ← D−R 差 **1 个 episode**

**同一个 π_0 自己跟自己差 10 条，而我们想报的 D−R 差 1 条。**
在这种信噪比下，"D 优于 R"和"训练掉点"都读不出来 —— 不是结论弱，是没有结论。

所以本工具的输出顺序是**先噪声、后差值**：任何 ΔSR 都必须和同策略重复评测的
散布并排打印。差值小于噪声地板时，直接判 `INCONCLUSIVE`，不许写进论文主表。

# 三个子命令

    noise     同一策略的 k 次重复 → 逐题翻转率、SR 散布、是否确定性
    compare   两个策略 → 配对 McNemar（精确二项）+ 配对 bootstrap CI + 分 goal_type
    power     给定 n 和基线 p → 最小可检测效应（别再拿 139 题测 1pt）

# 输入格式

每行一条 subtask（JSONL），或 {"rows": [...]} 的 JSON：

    {"subtask_id": "00839-zt1RVoi7PcG_0_0", "scene_id": "00839-zt1RVoi7PcG",
     "goal_type": "object", "success_by_distance": true, "spl_by_distance": 0.31}

配对靠 `subtask_id`。**两边题目对不上就直接报错**，不做"取交集然后假装配对"。

# 用法

    python -m tools.stage_a.eval_compare --selftest
    python -m tools.stage_a.eval_compare noise   --runs pi0_a.jsonl pi0_b.jsonl \\
        --split eval_split.json --group heldout
    python -m tools.stage_a.eval_compare compare --a piD.jsonl --b piR.jsonl \\
        --split eval_split.json --group heldout --noise-floor-pt 5.7 --out cmp.json
    python -m tools.stage_a.eval_compare power   --n 139 --p 0.345

退出码：0 = 有结论（差值超噪声地板且 McNemar p<0.05）｜ 3 = INCONCLUSIVE ｜ 1 = 输入有问题
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

SCHEMA = "navforge.eval_compare.v1"
METRIC = "success_by_distance"


# ---------------------------------------------------------------- 读入

def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        head = fh.read(1)
        fh.seek(0)
        if head == "{":
            obj = json.load(fh)
            rows = obj.get("rows") or obj.get("episodes") or obj.get("subtasks") or []
            if not rows:
                raise ValueError("%s 是 JSON 但没有 rows/episodes/subtasks 数组" % path)
        else:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    for r in rows:
        if "subtask_id" not in r:
            raise ValueError("%s 有行缺 subtask_id —— 无法配对" % path)
    return rows


def filter_split(rows, split_path, group):
    """按 eval_split.json 的 discovery/heldout 过滤。**不传就是全量**。"""
    if not split_path:
        return rows, None
    sp = json.load(open(split_path, encoding="utf-8"))
    if group not in sp:
        raise ValueError("eval_split.json 里没有 '%s'（有：%s）"
                         % (group, [k for k in sp if isinstance(sp[k], list)]))
    keep = set(sp[group])
    out = [r for r in rows if r.get("scene_id") in keep]
    if not out:
        raise ValueError("按 %s 过滤后一条不剩 —— scene_id 口径对不上" % group)
    return out, len(keep)


def _vec(rows):
    """subtask_id → 0/1，顺带查重。"""
    v = {}
    for r in rows:
        sid = r["subtask_id"]
        if sid in v:
            raise ValueError("subtask_id 重复：%s" % sid)
        val = r.get(METRIC)
        if val is None:
            raise ValueError("%s 缺 %s" % (sid, METRIC))
        v[sid] = 1 if val else 0
    return v


def _align(a, b, name_a="A", name_b="B"):
    """★ 严格配对：题目集合必须逐字相同，不取交集。"""
    ka, kb = set(a), set(b)
    if ka != kb:
        only_a, only_b = sorted(ka - kb)[:3], sorted(kb - ka)[:3]
        raise ValueError(
            "题目集合不同，拒绝配对：%s 独有 %d 条%s ｜ %s 独有 %d 条%s\n"
            "  → 评测没跑齐或 split 口径不一致，先修数据，别取交集"
            % (name_a, len(ka - kb), (" 例 %s" % only_a if only_a else ""),
               name_b, len(kb - ka), (" 例 %s" % only_b if only_b else "")))
    return sorted(ka)


# ---------------------------------------------------------------- 统计

def _binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar(b, c):
    """精确二项 McNemar。b = A 对 B 错，c = A 错 B 对。

    n = b + c 是**不一致对**的数量 —— 一致的题目对差值毫无信息，
    所以真实样本量是 n，不是 139。第 1 轮 D vs R 若 b−c = 1，n 再大也说明不了什么。
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0,
                "why": "没有一条题两边结果不同 ⇒ 两个策略在本题集上不可区分"}
    p = min(1.0, 2.0 * _binom_cdf(min(b, c), n, 0.5))
    return {"b": b, "c": c, "n_discordant": n, "p_value": round(p, 6)}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    d = 1 + z * z / n
    ctr = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


def paired_bootstrap(keys, a, b, n_boot=10000, seed=47):
    """配对 bootstrap：**重采样题目**（不是重采样两次评测），保留配对结构。"""
    rng = random.Random(seed)
    n = len(keys)
    diffs = []
    for _ in range(n_boot):
        sa = sb = 0
        for _ in range(n):
            k = keys[rng.randrange(n)]
            sa += a[k]
            sb += b[k]
        diffs.append((sa - sb) / n)
    diffs.sort()
    return [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot)], 4)]


def min_detectable(n, p, power=0.80, alpha=0.05):
    """两独立臂各 n 题时，80% 功效能测出的最小 SR 差。"""
    z_a, z_b = 1.959963985, 0.8416212336
    return math.sqrt(2 * (z_a + z_b) ** 2 * p * (1 - p) / n)


def n_needed(delta, p, power=0.80, alpha=0.05):
    z_a, z_b = 1.959963985, 0.8416212336
    return math.ceil(2 * (z_a + z_b) ** 2 * p * (1 - p) / delta ** 2)


# ---------------------------------------------------------------- noise

def noise_report(runs, labels):
    """同一策略多次重复 → 噪声地板。**这是所有后续比较的分母。**"""
    vecs = [_vec(r) for r in runs]
    keys = vecs[0].keys()
    for i in range(1, len(vecs)):
        _align(vecs[0], vecs[i], labels[0], labels[i])
    keys = sorted(keys)
    n = len(keys)
    srs = [sum(v[k] for k in keys) / n for v in vecs]
    flips = [k for k in keys if len({v[k] for v in vecs}) > 1]
    out = {
        "schema": SCHEMA, "kind": "noise", "n_subtasks": n,
        "runs": [{"label": l, "n_success": sum(v[k] for k in keys),
                  "sr": round(s, 4)} for l, v, s in zip(labels, vecs, srs)],
        "sr_spread_pt": round((max(srs) - min(srs)) * 100, 2),
        "n_flipped_subtasks": len(flips),
        "flip_rate": round(len(flips) / n, 4),
        "deterministic": len(flips) == 0,
    }
    # 噪声地板：重复评测间 SR 差的观测极差；不足两次重复则退回二项理论值
    if len(runs) >= 2:
        out["noise_floor_pt"] = out["sr_spread_pt"]
        out["noise_floor_basis"] = "observed: %d 次重复评测的 SR 极差" % len(runs)
    else:
        p = srs[0]
        out["noise_floor_pt"] = round(math.sqrt(2 * p * (1 - p) / n) * 100, 2)
        out["noise_floor_basis"] = "theoretical: 只有 1 次评测，用二项 SD(√(2p(1−p)/n))"
    return out


# ---------------------------------------------------------------- compare

def compare_report(rows_a, rows_b, label_a, label_b, noise_floor_pt=None,
                   n_boot=10000, seed=47):
    a, b = _vec(rows_a), _vec(rows_b)
    keys = _align(a, b, label_a, label_b)
    n = len(keys)
    ka, kb = sum(a[k] for k in keys), sum(b[k] for k in keys)
    d = (ka - kb) / n
    disc_b = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    disc_c = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    mc = mcnemar(disc_b, disc_c)

    gt = {}
    for r in rows_a:
        gt.setdefault(r.get("goal_type", "?"), set()).add(r["subtask_id"])
    by_type = {}
    for t, ids in sorted(gt.items()):
        ids = sorted(ids)
        na = sum(a[i] for i in ids)
        nb = sum(b[i] for i in ids)
        by_type[t] = {"n": len(ids), "sr_a": round(na / len(ids), 4),
                      "sr_b": round(nb / len(ids), 4),
                      "delta_pt": round((na - nb) / len(ids) * 100, 2),
                      "n_success_a": na, "n_success_b": nb}

    out = {
        "schema": SCHEMA, "kind": "compare", "metric": METRIC,
        "a": {"label": label_a, "n_success": ka, "sr": round(ka / n, 4),
              "ci95": wilson(ka, n)},
        "b": {"label": label_b, "n_success": kb, "sr": round(kb / n, 4),
              "ci95": wilson(kb, n)},
        "n_subtasks": n,
        "delta_pt": round(d * 100, 2),
        "delta_episodes": ka - kb,
        "mcnemar": mc,
        "paired_bootstrap_ci95_pt": [round(x * 100, 2) for x in
                                     paired_bootstrap(keys, a, b, n_boot, seed)],
        "by_goal_type": by_type,
        "min_detectable_pt_at_this_n": round(
            min_detectable(n, (ka + kb) / (2 * n)) * 100, 2),
    }

    ci = out["paired_bootstrap_ci95_pt"]
    reasons = []
    if ci[0] <= 0 <= ci[1]:
        reasons.append("配对 bootstrap 95%% CI [%+.2f, %+.2f] pt 跨 0" % (ci[0], ci[1]))
    if mc["p_value"] >= 0.05:
        reasons.append("McNemar p=%.3f ≥ 0.05（不一致对仅 %d）"
                       % (mc["p_value"], mc["n_discordant"]))
    if noise_floor_pt is not None:
        out["noise_floor_pt"] = noise_floor_pt
        if abs(out["delta_pt"]) < noise_floor_pt:
            reasons.append("|Δ|=%.2f pt < 噪声地板 %.2f pt（同策略重复评测的散布）"
                           % (abs(out["delta_pt"]), noise_floor_pt))
    out["verdict"] = "INCONCLUSIVE" if reasons else "SIGNIFICANT"
    out["why"] = reasons or ["差值超噪声地板且 McNemar p<0.05"]
    return out


# ---------------------------------------------------------------- 打印

def _print_noise(rep):
    print("\033[1m== 噪声地板（同策略重复评测）\033[0m")
    print("  题目 %d 条" % rep["n_subtasks"])
    for r in rep["runs"]:
        print("  %-24s %3d/%d = %.2f%%" % (r["label"], r["n_success"],
                                           rep["n_subtasks"], r["sr"] * 100))
    print("  SR 极差            %.2f pt" % rep["sr_spread_pt"])
    print("  逐题翻转           %d 条（%.1f%%）" % (rep["n_flipped_subtasks"],
                                                   rep["flip_rate"] * 100))
    print("  确定性             %s" % ("是 ✔" if rep["deterministic"]
                                       else "\033[31m否 —— 评测带随机性，必须先定死\033[0m"))
    print("  \033[1m★ 噪声地板 %.2f pt\033[0m（%s）"
          % (rep["noise_floor_pt"], rep["noise_floor_basis"]))
    print("  ⇒ 任何小于此值的 ΔSR 都不许写进主表。")


def _print_compare(rep):
    a, b = rep["a"], rep["b"]
    print("\033[1m== %s vs %s（%s，n=%d）\033[0m" % (a["label"], b["label"],
                                                    rep["metric"], rep["n_subtasks"]))
    for x in (a, b):
        print("  %-10s %3d/%d = %.2f%%  CI95 [%.1f, %.1f]%%"
              % (x["label"], x["n_success"], rep["n_subtasks"], x["sr"] * 100,
                 x["ci95"][0] * 100, x["ci95"][1] * 100))
    print("  Δ = %+.2f pt（%+d 个 episode）" % (rep["delta_pt"], rep["delta_episodes"]))
    mc = rep["mcnemar"]
    print("  McNemar  b=%d c=%d  不一致对 %d  p=%.4f"
          % (mc["b"], mc["c"], mc["n_discordant"], mc["p_value"]))
    ci = rep["paired_bootstrap_ci95_pt"]
    print("  配对 bootstrap 95%% CI  [%+.2f, %+.2f] pt" % (ci[0], ci[1]))
    if "noise_floor_pt" in rep:
        print("  噪声地板 %.2f pt" % rep["noise_floor_pt"])
    print("  本 n 下最小可检测效应 %.2f pt" % rep["min_detectable_pt_at_this_n"])
    print("  分 goal_type：")
    for t, v in rep["by_goal_type"].items():
        print("    %-12s n=%-4d %5.2f%% vs %5.2f%%   Δ %+6.2f pt"
              % (t, v["n"], v["sr_a"] * 100, v["sr_b"] * 100, v["delta_pt"]))
    col = "\033[31m" if rep["verdict"] == "INCONCLUSIVE" else "\033[32m"
    print("  %s★ %s\033[0m" % (col, rep["verdict"]))
    for w in rep["why"]:
        print("     · " + w)


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    sn = sub.add_parser("noise")
    sn.add_argument("--runs", nargs="+", required=True)
    sn.add_argument("--labels", nargs="*", default=None)
    sn.add_argument("--split"); sn.add_argument("--group", default="heldout")
    sn.add_argument("--out")

    sc = sub.add_parser("compare")
    sc.add_argument("--a", required=True); sc.add_argument("--b", required=True)
    sc.add_argument("--label-a", default=None); sc.add_argument("--label-b", default=None)
    sc.add_argument("--split"); sc.add_argument("--group", default="heldout")
    sc.add_argument("--noise-floor-pt", type=float, default=None)
    sc.add_argument("--n-boot", type=int, default=10000)
    sc.add_argument("--seed", type=int, default=47)
    sc.add_argument("--out")

    sp = sub.add_parser("power")
    sp.add_argument("--n", type=int, default=139)
    sp.add_argument("--p", type=float, default=0.345)

    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    if a.cmd == "power":
        print("基线 SR %.3f，每臂 n=%d" % (a.p, a.n))
        print("  80%% 功效最小可检测差：%.2f pt" % (min_detectable(a.n, a.p) * 100))
        for d in (0.03, 0.05, 0.08, 0.10):
            print("  想测出 %2.0f pt 差 ⇒ 每臂需 n≈%d 题" % (d * 100, n_needed(d, a.p)))
        return 0

    if a.cmd == "noise":
        labels = a.labels or [os.path.basename(p) for p in a.runs]
        if len(labels) != len(a.runs):
            print("labels 个数和 runs 对不上"); return 1
        runs = []
        for p in a.runs:
            rows, _ = filter_split(load_rows(p), a.split, a.group)
            runs.append(rows)
        rep = noise_report(runs, labels)
        rep["group"] = a.group if a.split else "all"
        _print_noise(rep)
        if a.out:
            json.dump(rep, open(a.out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
        return 0

    ra, _ = filter_split(load_rows(a.a), a.split, a.group)
    rb, _ = filter_split(load_rows(a.b), a.split, a.group)
    rep = compare_report(ra, rb,
                         a.label_a or os.path.basename(a.a),
                         a.label_b or os.path.basename(a.b),
                         a.noise_floor_pt, a.n_boot, a.seed)
    rep["group"] = a.group if a.split else "all"
    _print_compare(rep)
    if a.out:
        json.dump(rep, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    return 0 if rep["verdict"] == "SIGNIFICANT" else 3


# ---------------------------------------------------------------- selftest

def _selftest():
    ok = fail = 0

    def check(name, cond, got=""):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s  got=%r" % (name, got))

    def mk(pat, gt="object", scene="s0"):
        return [{"subtask_id": "t%03d" % i, "scene_id": scene, "goal_type": gt,
                 METRIC: bool(v)} for i, v in enumerate(pat)]

    # --- McNemar ---
    check("b=c ⇒ p=1", mcnemar(5, 5)["p_value"] == 1.0)
    check("无不一致对 ⇒ p=1 且给出原因",
          mcnemar(0, 0)["p_value"] == 1.0 and "why" in mcnemar(0, 0))
    check("★ 差 1 条（b=1,c=0）远不显著", mcnemar(1, 0)["p_value"] > 0.9,
          mcnemar(1, 0)["p_value"])
    check("b=10,c=0 显著", mcnemar(10, 0)["p_value"] < 0.01, mcnemar(10, 0)["p_value"])
    check("McNemar 只看不一致对", mcnemar(9, 1)["n_discordant"] == 10)

    # --- 严格配对 ---
    try:
        _align({"a": 1}, {"b": 1}); check("题目不同必须报错", False)
    except ValueError as e:
        check("题目不同必须报错", "拒绝配对" in str(e))
    try:
        _vec([{"subtask_id": "x", METRIC: True}, {"subtask_id": "x", METRIC: True}])
        check("重复 subtask_id 必须报错", False)
    except ValueError as e:
        check("重复 subtask_id 必须报错", "重复" in str(e))
    try:
        _vec([{"subtask_id": "x"}]); check("缺指标必须报错", False)
    except ValueError as e:
        check("缺指标必须报错", METRIC in str(e))

    # --- ★ 第 1 轮真实数复现：D 47 vs R 46 必须判 INCONCLUSIVE ---
    #   构造成只有 1 对不一致（b=1, c=0），其余 46 条同对、92 条同错
    pd_ = [1] * 46 + [1] + [0] * 92
    pr_ = [1] * 46 + [0] + [0] * 92
    rep = compare_report(mk(pd_), mk(pr_), "pi_D", "pi_R", noise_floor_pt=5.70,
                         n_boot=2000)
    check("★ D47/R46 → Δ=+1 episode", rep["delta_episodes"] == 1, rep["delta_episodes"])
    check("★ D47/R46 → 判 INCONCLUSIVE", rep["verdict"] == "INCONCLUSIVE",
          rep["verdict"])
    check("★ 理由里点名噪声地板", any("噪声地板" in w for w in rep["why"]), rep["why"])
    check("★ 不一致对只有 1", rep["mcnemar"]["n_discordant"] == 1)
    check("本 n 下最小可检测效应 > 10 pt",
          rep["min_detectable_pt_at_this_n"] > 10, rep["min_detectable_pt_at_this_n"])

    # --- 真有差别时要判显著 ---
    big_a = [1] * 60 + [0] * 79
    big_b = [0] * 60 + [0] * 79
    rep2 = compare_report(mk(big_a), mk(big_b), "A", "B", noise_floor_pt=5.7,
                          n_boot=2000)
    check("A 全赢 60 条 ⇒ SIGNIFICANT", rep2["verdict"] == "SIGNIFICANT", rep2["verdict"])
    check("bootstrap CI 不跨 0", rep2["paired_bootstrap_ci95_pt"][0] > 0,
          rep2["paired_bootstrap_ci95_pt"])
    check("★ 差值大但小于噪声地板时仍判不确定",
          compare_report(mk([1] * 5 + [0] * 134), mk([0] * 139), "A", "B",
                         noise_floor_pt=10.0, n_boot=500)["verdict"] == "INCONCLUSIVE")

    # --- 分 goal_type ---
    rows_a = mk([1, 1, 0, 0], "object") + mk([1, 0, 0, 0], "image", "s1")
    rows_b = mk([0, 0, 0, 0], "object") + mk([1, 0, 0, 0], "image", "s1")
    for i, r in enumerate(rows_a[4:]):
        r["subtask_id"] = "img%d" % i
    for i, r in enumerate(rows_b[4:]):
        r["subtask_id"] = "img%d" % i
    rep3 = compare_report(rows_a, rows_b, "A", "B", n_boot=200)
    check("分类型：object Δ=+50pt", rep3["by_goal_type"]["object"]["delta_pt"] == 50.0,
          rep3["by_goal_type"]["object"]["delta_pt"])
    check("分类型：image Δ=0", rep3["by_goal_type"]["image"]["delta_pt"] == 0.0)

    # --- noise ---
    r1 = mk([1] * 43 + [0] * 96)
    r2 = mk([1] * 53 + [0] * 86)
    nz = noise_report([r1, r2], ["pi0_c47", "pi0_r1"])
    check("★ π_0 自比散布 7.19 pt", abs(nz["sr_spread_pt"] - 7.19) < 0.01,
          nz["sr_spread_pt"])
    check("★ 判为非确定性", nz["deterministic"] is False)
    check("★ 翻转 10 条", nz["n_flipped_subtasks"] == 10, nz["n_flipped_subtasks"])
    check("噪声地板取观测极差", nz["noise_floor_pt"] == nz["sr_spread_pt"])
    nz1 = noise_report([r1], ["only"])
    check("只有一次重复 ⇒ 退回理论地板",
          "theoretical" in nz1["noise_floor_basis"] and nz1["noise_floor_pt"] > 4,
          nz1["noise_floor_pt"])
    nzd = noise_report([r1, mk([1] * 43 + [0] * 96)], ["x", "y"])
    check("两次完全相同 ⇒ 确定性=True", nzd["deterministic"] is True)

    # --- power ---
    check("139 题测 3pt 差需要几千题", n_needed(0.03, 0.345) > 3000, n_needed(0.03, 0.345))
    check("最小可检测效应随 n 增大而减小",
          min_detectable(1000, 0.345) < min_detectable(139, 0.345))

    # --- split 过滤 ---
    import tempfile
    with tempfile.TemporaryDirectory() as w:
        sp = os.path.join(w, "split.json")
        json.dump({"heldout": ["s1"], "discovery": ["s0"]}, open(sp, "w"))
        rows = mk([1, 0], "object", "s0") + [
            {"subtask_id": "z0", "scene_id": "s1", "goal_type": "object", METRIC: True}]
        sel, _ = filter_split(rows, sp, "heldout")
        check("split 过滤只留 held-out", len(sel) == 1 and sel[0]["scene_id"] == "s1")
        try:
            filter_split(rows, sp, "nope"); check("未知分组报错", False)
        except ValueError as e:
            check("未知分组报错", "没有" in str(e))
        try:
            filter_split(mk([1], "object", "sX"), sp, "heldout")
            check("过滤后为空要报错", False)
        except ValueError as e:
            check("过滤后为空要报错", "一条不剩" in str(e))

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
