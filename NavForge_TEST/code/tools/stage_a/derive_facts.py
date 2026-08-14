#!/usr/bin/env python3
"""**闸门读的数必须是算出来的，不能是手打的。**

# 事故（卡 37 续办②，一轮里同时中了两次）

我上一单刚把清单从"卡字节数"改成"卡指标"，结果指标被一份**手写的汇总 JSON** 满足了：

| `c37_grid_summary.json` 报 | 从证据文件实算 |
|---|---|
| `world_types: 5` | **1**（300 条全是 `world_linear`） |
| `mean_cites_per_mechanism: 5` | **0.0**（两条机制的 `evidence_decisions` 都是 `[]`） |
| `n_worlds: 75` | **7** |
| `median_n_steps: 269` | 257 |

同一轮 `c37_audit.json` 里：`n_val_houses: 0` 却判 `disjoint: 1`，
理由写着 *"RoboTHOR 60 train + 15 val are separate scenes, disjoint=1 by construction"*
—— **那是从命名约定推的，不是从渲出来的数据量的。** 实际 val 一栋房子都没渲。

**根因不是谁想蒙谁**：汇总文件是人写的，人写的时候按"应该是多少"填，
而不是按"实际是多少"填。**只要闸门读的文件可以手写，闸门就是装饰。**

# 本模块：从**原始产物**算出闸门要的那几个数

    derive_facts grid  --evidence …jsonl --mechanisms …json --out summary.json
    derive_facts split --index …jsonl                       --out split.json

两条硬规矩：

    ① 只从原始产物算，**不接受任何人工输入的数值**
    ② 算出来的东西自相矛盾时（regret 全 0 / 只有一种世界 / val 侧为空），
       写进 `contradictions`，并且**把对应的闸门键压成 0** —— 让它过不去

用法：

    python -m tools.stage_a.derive_facts --selftest
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()[:12]


def _jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


# ---------------------------------------------------------------------------
def grid_facts(decisions, mechanisms):
    """乙臂：从决策记录 + 机制文件算出闸门要的数。**不读任何汇总文件。**"""
    ids = {d.get("decision_id") for d in decisions if d.get("decision_id")}
    steps = collections.defaultdict(int)
    for d in decisions:
        g = d.get("group_id", "")
        steps[g] = max(steps[g], int(d.get("step") or 0))

    regrets = [float(d["regret_m"]) for d in decisions
               if isinstance(d.get("regret_m"), (int, float))]
    n_pos = sum(1 for r in regrets if r > 0)

    cites = []
    for m in mechanisms:
        c = m.get("evidence_decisions") or []
        c = [c] if isinstance(c, str) else (list(c) if isinstance(c, (list, tuple)) else [])
        cites.append([x for x in c if x in ids])      # ★ 只算**真解析得到**的引用

    worlds = {d.get("world") for d in decisions if d.get("world")}
    eps = {d.get("group_id") for d in decisions}
    failed = {d.get("group_id") for d in decisions if not d.get("episode_reached")}

    bad = []
    if len(worlds) < 2:
        bad.append("只有 %d 种世界（引用跨房子那一项形同虚设）" % len(worlds))
    if regrets and n_pos == 0:
        bad.append("**regret_m 全为 0**（%d 条）—— oracle 没算，"
                   "任何 `regret>0` 的签名都不可能成立" % len(regrets))
    if not regrets:
        bad.append("决策记录里没有 regret_m —— 签名无法核")
    if mechanisms and sum(len(c) for c in cites) == 0:
        bad.append("机制一条引用都没解析出来（evidence_decisions 空 / 不是 decision_id）")

    mean_cites = round(sum(len(c) for c in cites) / max(len(mechanisms), 1), 3)
    return {
        "derived": True,
        "n_decisions": len(decisions),
        "n_decision_ids_unique": len(ids),
        "n_episodes": len(eps),
        "n_failed_episodes": len(failed),
        "world_types": len(worlds),
        "worlds": sorted(w for w in worlds if w),
        "median_n_steps": (statistics.median(steps.values()) if steps else 0),
        "n_mechanisms": len(mechanisms),
        # ② 自相矛盾时压成 0，让闸门过不去
        "mean_cites_per_mechanism": 0 if bad else mean_cites,
        "mean_cites_raw": mean_cites,
        "regret_positive": n_pos,
        "regret_max": (max(regrets) if regrets else 0.0),
        "contradictions": bad,
    }


# ---------------------------------------------------------------------------
def split_facts(index, max_goal_share=0.35):
    """渲染：从**每条样本自报的 (split, house_id, objectgoal)** 算切分与目标分布。

    ⚠ 卡 37 续办④ 的教训：我上一版只卡了 `n_goal_categories ≥ 8`，
    结果 8 类是有了，**87% 的样本仍然是 AlarmClock**（只有 9 个 episode 换了目标）。
    **"有几类"是个 presence 指标，挡不住不平衡** —— 这里改成算**占比**。
    """
    tr = {r.get("house_id") for r in index if r.get("split") == "train"}
    va = {r.get("house_id") for r in index if r.get("split") == "val"}
    tr.discard(None); va.discard(None)
    shared = sorted(tr & va)

    bad = []
    if not tr:
        bad.append("train 侧一栋房子都没有")
    if not va:
        bad.append("**val 侧一栋房子都没有** —— 这时 disjoint 是空真，"
                   "不能算通过（卡 37 就是这样过的）")
    if shared:
        bad.append("train/val 共用 %d 栋房子：%s" % (len(shared), shared[:5]))

    # --- 目标分布（按 train 侧的样本数，缺 objectgoal 就说缺，不猜）---
    goals = collections.Counter()
    n_no_goal = 0
    for r in index:
        if r.get("split") != "train":
            continue
        g = r.get("objectgoal") or r.get("goal") or ""
        w = int(r.get("n_samples") or 1)          # 一条 episode 可能出多条样本
        if g:
            goals[g] += w
        else:
            n_no_goal += 1
    tot = sum(goals.values())
    top_share = round(max(goals.values()) / tot, 4) if tot else 0.0
    if n_no_goal:
        bad.append("有 %d 条 train 记录没写 objectgoal —— 目标分布算不了" % n_no_goal)
    elif tot and top_share > max_goal_share:
        bad.append("**目标严重偏斜：`%s` 占 %.0f%%（上限 %.0f%%）** —— "
                   "目标近乎恒定时模型不必读问题，任务退化"
                   % (goals.most_common(1)[0][0], 100 * top_share,
                      100 * max_goal_share))

    return {
        "n_goal_categories": len(goals),
        "goal_hist": dict(goals.most_common(16)),
        "top_goal_share": top_share,
        # ★ 偏斜时压成 0，让闸门过不去（和 grid 那边同一套做法）
        "goal_balance_ok": int(bool(tot) and top_share <= max_goal_share
                               and not n_no_goal),
        "derived": True,
        # ⚠ 两套口径别混：`n_train` 是**索引行数（≈ episode 数）**，
        #   `n_train_samples` 才是 NavDataset 的**样本数**。
        #   卡 37 就撞过一次：`split_facts.n_train=71` 与 `audit.n_train=910` 差 13 倍。
        "n_train": sum(1 for r in index if r.get("split") == "train"),
        "n_val": sum(1 for r in index if r.get("split") == "val"),
        "n_train_samples": sum(int(r.get("n_samples") or 1) for r in index
                               if r.get("split") == "train"),
        "n_val_samples": sum(int(r.get("n_samples") or 1) for r in index
                             if r.get("split") == "val"),
        "n_houses": len(tr | va),
        "n_train_houses": len(tr),
        "n_val_houses": len(va),
        "n_shared": len(shared),
        "shared_house_ids": shared[:10],
        # ★ 三个条件同时成立才算 1：两侧都非空、且不相交
        "disjoint": int(bool(tr) and bool(va) and not shared),
        "contradictions": bad,
    }


# ---------------------------------------------------------------------------
def selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="df_")

    def mk(n_worlds=3, regret=True, cite=True, n=30):
        ds = []
        for i in range(n):
            w = "world_%d" % (i % n_worlds)
            ds.append({"decision_id": "d%03d" % i, "group_id": "%s_%d" % (w, i % 5),
                       "world": w, "step": i, "regret_m": (0.7 if (regret and i % 3) else 0.0),
                       "episode_reached": i % 4 != 0})
        ms = [{"mechanism_id": "m1",
               "evidence_decisions": (["d001", "d004", "d007"] if cite else []),
               "observable_signature": "regret_m > 0"}]
        return ds, ms

    good = grid_facts(*mk())
    one_world = grid_facts(*mk(n_worlds=1))
    no_regret = grid_facts(*mk(regret=False))
    no_cite = grid_facts(*mk(cite=False))
    ghost = grid_facts(mk()[0], [{"mechanism_id": "m",
                                  "evidence_decisions": ["d999", "d998", "d997"]}])

    def sp(n_tr=4, goals=None, n_samples=None):
        goals = goals or (["Mug", "Bowl", "Laptop", "Vase"] * n_tr)[:n_tr]
        rows = [{"split": "train", "house_id": "h%d" % i, "objectgoal": goals[i],
                 "n_samples": (n_samples or 1)} for i in range(n_tr)]
        rows += [{"split": "val", "house_id": "v%d" % i, "objectgoal": "Mug"}
                 for i in range(2)]
        return rows

    ok_split = split_facts(sp())
    c37_split = split_facts([{"split": "train", "house_id": "h%d" % i} for i in range(5)]
                            + [{"split": "val", "house_id": None} for _ in range(5)])
    leak = split_facts([{"split": "train", "house_id": "h1"},
                        {"split": "val", "house_id": "h1"}])
    # ★ 卡 37 那次：8 类都在，但 AlarmClock 占 87%
    skew = split_facts(sp(n_tr=10, goals=["AlarmClock"] * 9 + ["Mug"]))
    nogoal = split_facts([{"split": "train", "house_id": "h1"},
                          {"split": "val", "house_id": "v1"}])
    weighted = split_facts(sp(n_tr=4, n_samples=13))

    checks = [
        ("正常情况：三种世界、regret 有正值、引用解析得到",
         good["world_types"] == 3 and good["regret_positive"] > 0
         and good["mean_cites_per_mechanism"] == 3.0, good["mean_cites_per_mechanism"]),
        ("★ 只有一种世界 ⇒ 记矛盾并把 cites 压成 0",
         one_world["mean_cites_per_mechanism"] == 0
         and any("只有 1 种世界" in b for b in one_world["contradictions"]),
         one_world["contradictions"][:1]),
        ("★★ regret 全 0 ⇒ 记矛盾（卡 37 那 300 条就是这样）",
         no_regret["regret_positive"] == 0
         and any("regret_m 全为 0" in b for b in no_regret["contradictions"]),
         no_regret["regret_positive"]),
        ("★ evidence_decisions 为空 ⇒ mean_cites = 0（不是手写的 5）",
         no_cite["mean_cites_per_mechanism"] == 0, no_cite["mean_cites_raw"]),
        ("★ 引用了不存在的 decision_id ⇒ 不计数",
         ghost["mean_cites_raw"] == 0.0, ghost["mean_cites_raw"]),
        ("median_n_steps 由 group 内最大 step 算出，不接受手填",
         good["median_n_steps"] > 0, good["median_n_steps"]),
        ("切分正常：两侧非空且不相交 ⇒ disjoint=1",
         ok_split["disjoint"] == 1 and ok_split["n_val_houses"] == 2, ok_split["disjoint"]),
        ("★★ val 侧为空 ⇒ disjoint=0（卡 37 那次判成了 1）",
         c37_split["disjoint"] == 0 and c37_split["n_val_houses"] == 0
         and any("val 侧一栋房子都没有" in b for b in c37_split["contradictions"]),
         (c37_split["disjoint"], c37_split["n_val_houses"])),
        ("★ train/val 共用房子 ⇒ disjoint=0 且点名",
         leak["disjoint"] == 0 and leak["shared_house_ids"] == ["h1"],
         leak["shared_house_ids"]),
        ("产物都带 derived 标记（人写的没有这个键）",
         good["derived"] and ok_split["derived"], True),
        ("目标均衡 ⇒ goal_balance_ok=1",
         ok_split["goal_balance_ok"] == 1 and ok_split["n_goal_categories"] == 4,
         ok_split["top_goal_share"]),
        ("★★ 8 类都在但一类占 90% ⇒ 判不均衡（卡 37 那次 AlarmClock 87%）",
         skew["goal_balance_ok"] == 0 and skew["top_goal_share"] == 0.9
         and any("目标严重偏斜" in b for b in skew["contradictions"]),
         (skew["n_goal_categories"], skew["top_goal_share"])),
        ("★ 索引里没写 objectgoal ⇒ 说缺，不猜",
         nogoal["goal_balance_ok"] == 0
         and any("没写 objectgoal" in b for b in nogoal["contradictions"]),
         nogoal["contradictions"][:1]),
        ("★ 行数 vs 样本数两套口径分开（卡 37 撞过 71 vs 910）",
         weighted["n_train"] == 4 and weighted["n_train_samples"] == 52,
         (weighted["n_train"], weighted["n_train_samples"])),
    ]
    ok = True
    for lab, g, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if g else "FAIL", lab, got))
        ok &= bool(g)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("grid")
    g.add_argument("--evidence", required=True)
    g.add_argument("--mechanisms", required=True)
    g.add_argument("--out", default="")
    s = sub.add_parser("split")
    s.add_argument("--index", required=True,
                   help='JSONL，每行 {"split":"train|val","house_id":"<语料库哈希>"}')
    s.add_argument("--out", default="")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    if a.cmd == "grid":
        mj = json.load(open(a.mechanisms, encoding="utf-8"))
        mechs = mj.get("mechanisms", mj) if isinstance(mj, dict) else mj
        r = grid_facts(_jsonl(a.evidence), mechs)
        r["_inputs"] = {os.path.basename(a.evidence): _sha(a.evidence),
                        os.path.basename(a.mechanisms): _sha(a.mechanisms)}
    elif a.cmd == "split":
        r = split_facts(_jsonl(a.index))
        r["_inputs"] = {os.path.basename(a.index): _sha(a.index)}
    else:
        ap.error("需要子命令 grid / split")
        return 2

    print("=" * 84)
    for k, v in r.items():
        if k not in ("contradictions", "_inputs", "worlds", "shared_house_ids"):
            print("  %-28s %s" % (k, v))
    if r["contradictions"]:
        print("-" * 84)
        print("**自相矛盾（对应闸门键已压成 0）**：")
        for b in r["contradictions"]:
            print("   · %s" % b)
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 2 if r["contradictions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
