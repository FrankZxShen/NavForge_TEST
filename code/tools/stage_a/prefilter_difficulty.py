#!/usr/bin/env python3
"""开训前的难度筛 —— 把**对 GRPO 没有梯度**的样本先扔掉。

# 为什么第 1 轮白训了

`probe` 实测（第 1 轮，n=4，temperature 1.0）：

    臂   n_groups  n_effective  effective_group_rate
    D      272        39            0.1434
    R      242        21            0.0868

GRPO 的 advantage 是**组内**算的：一组 4 条 rollout 若奖励全同，
组内标准差为 0 ⇒ advantage 恒 0 ⇒ **这一组对梯度的贡献是零**。

    有效步数 = 名义步数 × 有效组比例
    D  20 × 0.143 = 2.9 步        R  20 × 0.087 = 1.7 步

"训了 20 步没收敛"是**误诊**。真相是两臂各自只拿到 2～3 步的梯度，
其余 86–91% 的算力花在恒零梯度上。把步数从 20 加到 200 只会把浪费也放大 10 倍。

为什么组内全同？`acc_given_category` 实测 Frontier 0.853 / Memory 0.867 ——
**裸模型在我们造的决策点上已经答对 85%**。这些点根本不含它要学的东西。

⇒ 开训前必须先用 π_0 把样本过一遍，只留下**组内 shaped reward
   有分歧、且不是四条全对**的那些。这与 GRPO 实际计算的 advantage
   对齐：组内 reward 极差为 0 才是恒零梯度。

# 两臂对称：这件事怎么做才不毁掉对照

筛选**对 D 和 R 用同一把尺、同一个 π_0、同一组采样参数**。然后：

  · `keep_rate` 逐臂报告 —— 这本身是结果（"诊断驱动的配方是否产出更多可学决策点"），
    第 1 轮就是 D 0.143 vs R 0.087，z=1.99，p≈0.046。
  · 主表用的训练集 `--trim-to-match` **裁到两臂精确相等** —— 否则 D 多拿的梯度
    会混进 SR 差里，分不清是"配方更好"还是"样本更多"。

两个数分开报，别合成一个。

# 判据

    pass(r)      = reward ≥ --pass-threshold（默认 0.5，仅用于难度分类）
    has_gradient = max(reward) - min(reward) > 1e-9
    keep         = has_gradient and n_pass < n

    all_correct  n_pass == n     已经会了             → 丢（即使措辞分有小方差）
    all_wrong    n_pass == 0     reward 有分歧就有梯度 → 按 span 决定
    mixed        其余            reward 必有分歧      → 留
    format_broken 任一 reward ≤ --format-floor（默认 −5）→ 单独报，不算难度

留下之后还要防集中：`top_house_share ≤ 0.35`，超了就按房子限额（与
`top_goal_share` 同一条纪律，见 EXCLUSION_RULES §5）。

# 输入

每行一条 rollout（JSONL）：

    {"group_id": "...", "sample_id": "...", "house_id": "...",
     "response": "...", "ground_truth": "...", "goal_type": "object"}

已经算好奖励的话直接给 `"reward": 1.0`，本工具就不碰 SAGE（**离线可跑、可自测**）。
没有 reward 就必须给 `--sage-root`，用 `nav_v1.py:compute_score` 现算 ——
★ 判分函数必须和训练时**是同一个**，不许另写一份。

# 用法

    python -m tools.stage_a.prefilter_difficulty --selftest
    python -m tools.stage_a.prefilter_difficulty score \\
        --rollouts pi0_on_D.jsonl --sage-root $SAGE --out scored_D.jsonl
    python -m tools.stage_a.prefilter_difficulty filter \\
        --arm D --rollouts scored_D.jsonl --out keep_D.json
    python -m tools.stage_a.prefilter_difficulty match \\
        --keep D=keep_D.json R=keep_R.json --out prefilter.json

退出码：0 = 过闸门 ｜ 3 = 未过（留存量不足 / 过度集中）｜ 1 = 输入有问题
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random

SCHEMA = "navforge.prefilter_difficulty.v1"

# 闸门（写死；改动走 EXCLUSION_RULES §6）
MIN_KEEP_PER_ARM = 300      # 每臂至少保留多少个可学样本，少于此不许开训
MAX_TOP_HOUSE_SHARE = 0.35  # 单栋房子占比上限（与 top_goal_share 同纪律）
TRIM_SEED = 47              # 与 arm_filter §2.4 同一个 seed


# ---------------------------------------------------------------- 打分

def score_rollouts(rows, sage_root):
    """用 SAGE 自己的 compute_score 现算奖励。**不另写判分逻辑。**

    `compute_score` 返回的是 `{"overall","format","accuracy"}` 字典，不是标量
    —— 取 `overall`（A100 在 r1b 实跑时发现并修，此处采纳）。
    """
    from .probe_nav_reward import load_scorer
    mod = load_scorer(sage_root)
    scores = mod.compute_score([{"response": r.get("response", ""),
                                 "ground_truth": r.get("ground_truth", "")}
                                for r in rows])
    out = []
    for r, s in zip(rows, scores):
        rr = dict(r)
        rr["reward"] = float(s["overall"] if isinstance(s, dict) else s)
        out.append(rr)
    return out


# ---------------------------------------------------------------- 分组

def _sample_key(r):
    return r.get("sample_id") or r.get("group_id")


def group_rows(rows):
    g = collections.OrderedDict()
    for r in rows:
        k = _sample_key(r)
        if k is None:
            raise ValueError("有行既没有 sample_id 也没有 group_id —— 无法分组")
        if "reward" not in r:
            raise ValueError("样本 %s 缺 reward —— 先跑 score 子命令，或给 --sage-root" % k)
        g.setdefault(k, []).append(r)
    return g


def classify(groups, pass_threshold=0.5, format_floor=-5.0, min_group=2, tol=1e-9):
    """逐样本判「有没有梯度」+「难度类别」。

    ★ **留不留看 `has_gradient`（组内奖励极差 > 0），不看 pass_rate。**

    GRPO 的 advantage 是组内均值/标准差归一化，**当且仅当组内奖励全同才恒 0**。
    `nav_v1` 的奖励不是二值的：

        +1.0 ~ +1.9  选对（Memory 还叠答案文本相似度）
        −0.35        类别对、图索引或 Object 索引错
        −0.8         类别就选错了
        −9.0         格式坏

    所以一组 `{−0.8, −0.35}` **四条全错、但错得有轻重** ⇒ 组内有方差 ⇒
    advantage ≠ 0 ⇒ **真有梯度**，它教的是"至少先把类别选对"（即何时该停）。
    这类样本 r1b 实测每臂有 117 / 125 条。

    ⚠ 本函数首版按 `pass_rate == 0 → all_wrong → 丢`，把它们全扔了 ——
    那是把 DAPO 的 dynamic sampling（**二值**奖励下 accuracy∈{0,1} 等价于零方差）
    错译到了 shaped reward 上。r1b 因此误判"训练数据不足"被拦。见 EXCLUSION_RULES §4.3。

    仍然丢 `all_correct`：全对的组即使因答案措辞让相似度略有差别而有方差，
    那点梯度只在打磨措辞，不在导航决策上。
    """
    out = {}
    for k, rs in groups.items():
        rw = [float(r["reward"]) for r in rs]
        n = len(rw)
        n_pass = sum(1 for x in rw if x >= pass_threshold)
        fmt = any(x <= format_floor for x in rw)
        span = max(rw) - min(rw) if rw else 0.0
        if n < min_group:
            cls = "degenerate"      # 组太小，组内 advantage 无意义
        elif n_pass == n:
            cls = "all_correct"
        elif n_pass == 0:
            cls = "all_wrong"
        else:
            cls = "mixed"
        r0 = rs[0]
        out[k] = {"sample_id": k, "n": n, "n_pass": n_pass,
                  "pass_rate": round(n_pass / n, 4) if n else 0.0,
                  "reward_span": round(span, 6),
                  # ★ 决定去留的是这两条
                  "has_gradient": bool(n >= min_group and span > tol),
                  "keep": bool(n >= min_group and span > tol and cls != "all_correct"),
                  "class": cls, "format_broken": fmt,
                  "house_id": r0.get("house_id"), "goal_type": r0.get("goal_type")}
    return out


def _cap_by_house(keys, info, max_share=MAX_TOP_HOUSE_SHARE, seed=TRIM_SEED):
    """★ 反集中：单栋占比超上限就按房子限额裁，**不改变留哪些房子，只改各栋条数**。"""
    if not keys:
        return keys, {"capped": False}
    by = collections.defaultdict(list)
    for k in keys:
        by[info[k]["house_id"]].append(k)
    rng = random.Random(seed)
    for v in by.values():
        v.sort()
        rng.shuffle(v)
    n_house = len(by)
    total = len(keys)
    top = max(len(v) for v in by.values())
    if total == 0 or top / total <= max_share:
        return sorted(keys), {"capped": False, "top_house_share": round(top / total, 4),
                              "n_houses": n_house}
    # 二分找每栋限额：越小越均匀
    lo, hi, best = 1, top, 1
    while lo <= hi:
        mid = (lo + hi) // 2
        kept = sum(min(mid, len(v)) for v in by.values())
        share = mid / kept if kept else 1.0
        if share <= max_share:
            best = mid; lo = mid + 1
        else:
            hi = mid - 1
    sel = []
    for v in by.values():
        sel += v[:best]
    top2 = max(sum(1 for k in sel if info[k]["house_id"] == h) for h in by)
    return sorted(sel), {"capped": True, "per_house_cap": best,
                         "top_house_share": round(top2 / len(sel), 4),
                         "n_houses": n_house, "dropped_by_cap": total - len(sel)}


def filter_arm(rows, arm, pass_threshold=0.5, format_floor=-5.0):
    groups = group_rows(rows)
    info = classify(groups, pass_threshold, format_floor)
    cnt = collections.Counter(v["class"] for v in info.values())
    n_tot = len(info)
    keep = [k for k, v in info.items() if v["keep"]]
    keep, cap = _cap_by_house(keep, info)

    n_grad = sum(1 for v in info.values() if v["has_gradient"])
    n_wrong_grad = sum(1 for v in info.values()
                       if v["has_gradient"] and v["class"] == "all_wrong")

    rep = {
        "schema": SCHEMA, "arm": arm,
        "n_samples": n_tot,
        "n_rollouts": sum(v["n"] for v in info.values()),
        "class_counts": dict(sorted(cnt.items())),
        # ★ 与 probe_nav_reward 同口径：组内奖励极差 > 0 的组占比。
        #   之前这里错填成 mixed 占比，导致 r1 与 r1b 的数不可比。
        "effective_group_rate_before": round(n_grad / n_tot, 4) if n_tot else 0.0,
        "n_has_gradient": n_grad,
        # 四条全错但错得有轻重 —— 首版被误丢的就是这些
        "n_all_wrong_but_graded": n_wrong_grad,
        "mixed_rate": round(cnt["mixed"] / n_tot, 4) if n_tot else 0.0,
        "n_format_broken": sum(1 for v in info.values() if v["format_broken"]),
        "n_kept": len(keep),
        "keep_rate": round(len(keep) / n_tot, 4) if n_tot else 0.0,
        "house_cap": cap,
        "pass_threshold": pass_threshold,
        "keep": keep,
        "per_sample": info,
    }
    rep["gates"] = _gates(rep)
    return rep


def _gates(rep):
    g = []
    g.append({"name": "n_kept ≥ %d" % MIN_KEEP_PER_ARM,
              "value": rep["n_kept"], "ok": rep["n_kept"] >= MIN_KEEP_PER_ARM,
              "why": "可学样本太少，训不出东西；回去扩产或放宽配方"})
    share = rep["house_cap"].get("top_house_share", 0.0)
    g.append({"name": "top_house_share ≤ %.2f" % MAX_TOP_HOUSE_SHARE,
              "value": share, "ok": share <= MAX_TOP_HOUSE_SHARE + 1e-9,
              "why": "留存集中在少数房子 ⇒ 学到的是那几栋的特异性"})
    return g


# ---------------------------------------------------------------- 两臂裁齐

def _stable_arm_seed(seed, arm):
    """从全局 seed + 臂名派生跨进程/跨机器稳定的随机 seed。

    不能用 Python ``hash(arm)``：它受 PYTHONHASHSEED 影响，会让 Mac
    与 A100 在同样写 ``seed=47`` 时裁掉不同样本。
    """
    payload = (str(int(seed)) + ":" + str(arm)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")

def match_arms(reps, seed=TRIM_SEED):
    """★ 裁到两臂**精确相等**。多的一臂随机去尾，记录去掉了谁。"""
    arms = sorted(reps)
    n = min(len(reps[a]["keep"]) for a in arms)
    out = {"schema": SCHEMA, "kind": "match", "seed": seed,
           "n_per_arm": n, "arms": {}}
    for a in arms:
        keep = sorted(reps[a]["keep"])
        rng2 = random.Random(_stable_arm_seed(seed, a))
        rng2.shuffle(keep)
        sel, drop = sorted(keep[:n]), sorted(keep[n:])
        info = reps[a]["per_sample"]
        by_house = collections.Counter(info[k]["house_id"] for k in sel)
        top = max(by_house.values()) if by_house else 0
        out["arms"][a] = {
            "n_samples": reps[a]["n_samples"],
            "keep_rate": reps[a]["keep_rate"],
            "effective_group_rate_before": reps[a]["effective_group_rate_before"],
            "n_kept_before_match": len(keep),
            "n_final": len(sel),
            "n_trimmed": len(drop),
            "n_houses": len(by_house),
            "top_house_share": round(top / len(sel), 4) if sel else 0.0,
            "final": sel, "trimmed": drop,
        }
    out["matched"] = len({out["arms"][a]["n_final"] for a in arms}) == 1
    # keep_rate 的两臂差 —— 这是机制层的结果，单独报，别和 SR 混
    if len(arms) == 2:
        a, b = arms
        out["keep_rate_delta"] = round(reps[a]["keep_rate"] - reps[b]["keep_rate"], 4)
        out["keep_rate_note"] = (
            "★ 两臂 keep_rate 之差是**机制层结果**（配方是否产出更多可学决策点），"
            "与裁齐后的 SR 对照是两件事，论文里分开报。")
    out["gates"] = [{"name": "两臂精确相等", "value": out["n_per_arm"],
                     "ok": out["matched"], "why": "不等就无法归因"},
                    {"name": "n_per_arm ≥ %d" % MIN_KEEP_PER_ARM,
                     "value": out["n_per_arm"],
                     "ok": out["n_per_arm"] >= MIN_KEEP_PER_ARM,
                     "why": "裁齐后仍需够训"}]
    return out


# ---------------------------------------------------------------- 打印

def _print_arm(rep):
    print("\033[1m== 臂 %s 难度筛\033[0m" % rep["arm"])
    print("  样本 %d 个 ｜ rollout %d 条" % (rep["n_samples"], rep["n_rollouts"]))
    for k in ("mixed", "all_correct", "all_wrong", "degenerate"):
        v = rep["class_counts"].get(k, 0)
        note = {"mixed": "至少答对一次", "all_correct": "全对 ⇒ 丢",
                "all_wrong": "四条全错（其中有梯度的仍留）", "degenerate": "组太小，丢"}[k]
        print("    %-12s %4d  %5.1f%%   %s"
              % (k, v, 100 * v / rep["n_samples"] if rep["n_samples"] else 0, note))
    if rep["n_format_broken"]:
        print("    格式坏         %4d（单独计，不算难度）" % rep["n_format_broken"])
    print("  effective_group_rate（组内奖励极差>0，与 probe 同口径）%.4f"
          % rep["effective_group_rate_before"])
    print("    其中「四条全错但错得有轻重」%d 条 —— 这些**有梯度**，教的是先把类别选对"
          % rep["n_all_wrong_but_graded"])
    c = rep["house_cap"]
    if c.get("capped"):
        print("  反集中：每栋限 %d 条，去掉 %d 条 ⇒ top_house_share %.3f"
              % (c["per_house_cap"], c["dropped_by_cap"], c["top_house_share"]))
    print("  \033[1m保留 %d 个（keep_rate %.4f）\033[0m" % (rep["n_kept"], rep["keep_rate"]))
    _print_gates(rep["gates"])


def _print_gates(gates):
    for g in gates:
        v = g["value"]
        vs = ("%.4f" % v) if isinstance(v, float) else str(v)
        print("  [%s] %-28s %s%s" % ("OK  " if g["ok"] else "FAIL", g["name"], vs,
                                     "" if g["ok"] else "   ← " + g["why"]))


def _print_match(m):
    print("\033[1m== 两臂裁齐\033[0m（seed %d）" % m["seed"])
    for a in sorted(m["arms"]):
        v = m["arms"][a]
        print("  %s：%d 样本 → 可学 %d（keep_rate %.4f）→ 裁齐后 %d"
              "  ｜ %d 栋，top %.3f"
              % (a, v["n_samples"], v["n_kept_before_match"], v["keep_rate"],
                 v["n_final"], v["n_houses"], v["top_house_share"]))
    if "keep_rate_delta" in m:
        print("  keep_rate 差 %+.4f" % m["keep_rate_delta"])
        print("  " + m["keep_rate_note"])
    _print_gates(m["gates"])


# ---------------------------------------------------------------- CLI

def _load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    ss = sub.add_parser("score")
    ss.add_argument("--rollouts", required=True)
    ss.add_argument("--sage-root", required=True)
    ss.add_argument("--out", required=True)

    sf = sub.add_parser("filter")
    sf.add_argument("--rollouts", required=True)
    sf.add_argument("--arm", required=True)
    sf.add_argument("--sage-root", default=None)
    sf.add_argument("--pass-threshold", type=float, default=0.5)
    sf.add_argument("--format-floor", type=float, default=-5.0)
    sf.add_argument("--out", required=True)

    sm = sub.add_parser("match")
    sm.add_argument("--keep", nargs="+", required=True, help="臂名=keep_X.json")
    sm.add_argument("--out", required=True)

    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    if a.cmd == "score":
        rows = score_rollouts(_load(a.rollouts), a.sage_root)
        with open(a.out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("  打分 %d 条 → %s" % (len(rows), a.out))
        return 0

    if a.cmd == "filter":
        rows = _load(a.rollouts)
        if any("reward" not in r for r in rows):
            if not a.sage_root:
                print("有行缺 reward，且没给 --sage-root"); return 1
            rows = score_rollouts(rows, a.sage_root)
        rep = filter_arm(rows, a.arm, a.pass_threshold, a.format_floor)
        _print_arm(rep)
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return 0 if all(g["ok"] for g in rep["gates"]) else 3

    reps = {}
    for spec in a.keep:
        if "=" not in spec:
            print("--keep 要写成 臂名=文件"); return 1
        arm, path = spec.split("=", 1)
        reps[arm] = json.load(open(path, encoding="utf-8"))
    m = match_arms(reps)
    _print_match(m)
    json.dump(m, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0 if all(g["ok"] for g in m["gates"]) else 3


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

    def mk(sid, rewards, house="h0", goal="object"):
        return [{"sample_id": sid, "house_id": house, "goal_type": goal,
                 "reward": r} for r in rewards]

    # --- 分类 ---
    rows = (mk("a", [1, 1, 1, 1]) + mk("b", [-1, -1, -1, -1])
            + mk("c", [1, -1, 1, -1]) + mk("d", [1]) + mk("e", [1, -10, 1, 1]))
    info = classify(group_rows(rows))
    check("全对 → all_correct", info["a"]["class"] == "all_correct")
    check("全错 → all_wrong", info["b"]["class"] == "all_wrong")
    check("★ 有通过/失败分歧 → mixed", info["c"]["class"] == "mixed")
    check("组只有 1 条 → degenerate", info["d"]["class"] == "degenerate")
    check("格式坏单独标记", info["e"]["format_broken"] is True)
    check("格式坏但仍按难度分类", info["e"]["class"] == "mixed", info["e"]["class"])
    check("pass_rate 算对", info["c"]["pass_rate"] == 0.5)
    check("reward_span 算对", info["c"]["reward_span"] == 2.0)

    # --- ★★ r1b 回归：shaped reward 下「四条全错但错得有轻重」必须留 ---
    #   首版按 pass_rate==0 一律丢，把每臂 117/125 条有梯度的样本扔了，
    #   误判"训练数据不足"拦下 r1b。见 EXCLUSION_RULES §4.3。
    sr = (mk("w1", [-0.8, -0.35, -0.8, -0.35])      # 全错，但类别对/错有区分
          + mk("w2", [-0.35, -0.35, -0.35, -0.35])  # 全错且全同 ⇒ 真无梯度
          + mk("w3", [-9.0, -0.35, -0.8, -0.8])     # 含格式坏，仍有梯度
          + mk("ok1", [1.0, 1.0, 1.0, 1.0])         # 全对且全同
          + mk("ok2", [1.9, 1.2, 1.5, 1.0]))        # 全对但答案措辞相似度不同
    si = classify(group_rows(sr))
    check("★ 全错但错得有轻重 ⇒ 有梯度", si["w1"]["has_gradient"] is True)
    check("★ 全错但错得有轻重 ⇒ **留**", si["w1"]["keep"] is True)
    check("★ 它的难度类别仍记作 all_wrong（诊断用）", si["w1"]["class"] == "all_wrong")
    check("★ 全错且奖励全同 ⇒ 无梯度、丢",
          si["w2"]["has_gradient"] is False and si["w2"]["keep"] is False)
    check("含格式坏但有梯度 ⇒ 留", si["w3"]["keep"] is True)
    check("★ 全对且全同 ⇒ 丢", si["ok1"]["keep"] is False)
    check("★ 全对但措辞相似度不同 ⇒ 有梯度但**仍丢**（那点梯度只在打磨措辞）",
          si["ok2"]["has_gradient"] is True and si["ok2"]["keep"] is False)

    # --- ★ 复现第 1 轮：272 组只有 39 个 mixed ---
    r1 = []
    for i in range(39):
        r1 += mk("m%03d" % i, [1, -1, 1, -1], "h%d" % (i % 30))
    for i in range(233):
        r1 += mk("e%03d" % i, [1, 1, 1, 1], "h%d" % (i % 30))
    rep = filter_arm(r1, "D")
    check("★ effective_group_rate 复现 0.1434",
          abs(rep["effective_group_rate_before"] - 0.1434) < 0.001,
          rep["effective_group_rate_before"])
    check("★ 只留 mixed", rep["n_kept"] == 39, rep["n_kept"])
    check("★ 39 个远低于 300 ⇒ 闸门 FAIL",
          not rep["gates"][0]["ok"], rep["gates"][0])
    check("all_correct 计数对", rep["class_counts"]["all_correct"] == 233)

    # --- 反集中 ---
    conc = []
    for i in range(80):
        conc += mk("x%03d" % i, [1, -1], "hot")      # 一栋独占 80
    for i in range(20):
        conc += mk("y%03d" % i, [1, -1], "h%d" % i)  # 20 栋各 1
    rc = filter_arm(conc, "C")
    check("★ 集中时触发限额", rc["house_cap"]["capped"] is True)
    check("★ 限额后 top_house_share ≤ 0.35",
          rc["house_cap"]["top_house_share"] <= 0.35 + 1e-9,
          rc["house_cap"]["top_house_share"])
    check("限额只减不增", rc["n_kept"] < 100, rc["n_kept"])
    check("闸门里 top_house_share 判 OK", rc["gates"][1]["ok"])

    even = []
    for i in range(60):
        even += mk("z%03d" % i, [1, -1], "h%d" % (i % 20))
    re_ = filter_arm(even, "E")
    check("不集中时不动", re_["house_cap"]["capped"] is False and re_["n_kept"] == 60,
          re_["n_kept"])

    # --- 裁齐 ---
    def big(arm, n_mixed, n_easy, n_house=30):
        rows = []
        for i in range(n_mixed):
            rows += mk("%s_m%04d" % (arm, i), [1, -1], "%s_h%d" % (arm, i % n_house))
        for i in range(n_easy):
            rows += mk("%s_e%04d" % (arm, i), [1, 1], "%s_h%d" % (arm, i % n_house))
        return filter_arm(rows, arm)

    rD, rR = big("D", 500, 2500), big("R", 320, 3000)
    m = match_arms({"D": rD, "R": rR})
    check("★ 裁到精确相等", m["matched"] and m["n_per_arm"] == 320, m["n_per_arm"])
    check("多的一臂被裁", m["arms"]["D"]["n_trimmed"] == 180,
          m["arms"]["D"]["n_trimmed"])
    check("少的一臂不动", m["arms"]["R"]["n_trimmed"] == 0)
    check("★ keep_rate 差单独保留（机制层结果）",
          abs(m["keep_rate_delta"] - (500 / 3000 - 320 / 3320)) < 1e-3,
          m["keep_rate_delta"])
    check("裁齐后闸门全过", all(g["ok"] for g in m["gates"]))
    check("裁齐可复现",
          match_arms({"D": rD, "R": rR})["arms"]["D"]["final"] == m["arms"]["D"]["final"])
    check("★ 臂 seed 不依赖 Python hash 随机化",
          _stable_arm_seed(47, "D") == 6045377956293165353
          and _stable_arm_seed(47, "R") == 8642383477015212535,
          (_stable_arm_seed(47, "D"), _stable_arm_seed(47, "R")))
    check("裁齐后仍多栋", m["arms"]["D"]["n_houses"] > 10, m["arms"]["D"]["n_houses"])

    small = match_arms({"D": big("D", 50, 500), "R": big("R", 40, 500)})
    check("★ 裁齐后不足 300 ⇒ 闸门 FAIL", not small["gates"][1]["ok"])

    # --- 输入校验 ---
    try:
        group_rows([{"reward": 1.0}]); check("缺 sample_id 报错", False)
    except ValueError as e:
        check("缺 sample_id 报错", "无法分组" in str(e))
    try:
        group_rows([{"sample_id": "a"}]); check("缺 reward 报错", False)
    except ValueError as e:
        check("缺 reward 报错", "缺 reward" in str(e))
    check("group_id 可代替 sample_id", "g1" in group_rows(
        [{"group_id": "g1", "reward": 1.0}]))

    # --- 阈值 ---
    t = classify(group_rows(mk("t", [0.6, 0.4])), pass_threshold=0.5)
    check("阈值 0.5 → mixed", t["t"]["class"] == "mixed")
    t2 = classify(group_rows(mk("t", [0.6, 0.4])), pass_threshold=0.3)
    check("阈值 0.3 → all_correct", t2["t"]["class"] == "all_correct")

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
