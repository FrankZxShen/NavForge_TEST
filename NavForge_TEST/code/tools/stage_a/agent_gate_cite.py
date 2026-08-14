#!/usr/bin/env python3
"""**第四层闸门：引用自洽** —— 补卡 19 挖出来、欠了十张卡的那个洞。

# 为什么非有不可

卡 19 的 Agent 产出 8/8 全过闸，但把引用摊开一看：

    · 5 条机制引用的是**同 3 条决策**（复用）
    · 7 条引用**全部来自 A 臂（没有插墙）**，而 M7 讲的恰恰是插墙之后
    · M4 / M6 声称的 observable_signature 与它自己引用的决策**相互矛盾**

**引用是事后补的。** 而当时的闸门（`agent_gate_stale.py`）只查
"`evidence_decisions` 非空" —— 非空它当然满足，于是形同虚设。

⇒ 本模块查的是**引用支不支持这条主张**，四项：

| 检查 | 拦住什么 |
|---|---|
| **① 臂匹配** | 讲插墙的机制，却只引用没插墙的臂 —— 卡 19 的 7/7 |
| **② 复用** | 一条决策被太多机制共用 ⇒ 不是"从证据里长出来"，是套模板 |
| **③ 签名可核** | 机制声称的可观测签名，必须在被引用的决策记录里**真的成立** |
| **④ 覆盖** | 引用数太少 / 全来自同一栋房子 ⇒ 无法排除偶然 |

# 不变式（C1，`idea.md §2`）

> **失败标签永远来自仿真器执行，agent 诊断绝不充当真值标签。**

所以本模块**只用决策记录里的既成事实**（`regret_m` / `arm` / `chosen_index` 等，
由模拟器实跑 + 全图 oracle 事后算），**从不问 Agent"你是不是对的"**。

用法：

    python -m tools.stage_a.agent_gate_cite --selftest
    python -m tools.stage_a.agent_gate_cite \\
      --mechanisms agent_out.json --decisions evidence_pack.json --out gate.json

退出码 0 = 全部机制引用自洽；2 = 有机制不自洽（**那条机制作废，不进旋钮词表**）。
"""

from __future__ import annotations

import argparse
import collections
import json
import re

# 机制文本里出现这些词，就认为它在讲"受扰动的那一臂"
TREATMENT_WORDS = ("wall", "blocked", "decoy", "detour", "inserted", "barrier",
                   "partition", "sealed", "no door", "disconnect")
# 讲"原始/未受扰动"的词
CONTROL_WORDS = ("baseline", "unmodified", "original", "no wall", "control arm")

# 签名可核：把 Agent 写的自然语言签名映射到决策记录里的**可判定字段**。
# ⚠ 只收这几种 —— 写不出可判定形式的签名，就是不可核，**判不过**。
SIGNATURE_PATTERNS = (
    (re.compile(r"regret[^.]*?(high|large|positive|>\s*0)", re.I),
     lambda d: (d.get("regret_m") or 0) > 0.0),
    (re.compile(r"regret[^.]*?(zero|no|none|=\s*0)", re.I),
     lambda d: abs(d.get("regret_m") or 0) < 1e-9),
    (re.compile(r"(chose|chosen|selected)[^.]*?(not|non)[- ]?optimal|sub-?optimal", re.I),
     lambda d: d.get("was_best") is False),
    # ⚠ 必须排除 sub-/non-/not optimal，否则"chosen frontier is sub-optimal"
    #   会同时命中这一条和上一条，两个谓词互斥 ⇒ 任何决策都判不成立（自测抓到）
    (re.compile(r"(chose|chosen|selected)(?![^.]*?(sub-?|non-?|not )optimal)"
                r"[^.]*?optimal", re.I),
     lambda d: d.get("was_best") is True),
    (re.compile(r"multiple|several|many[^.]*?(frontier|candidate)", re.I),
     lambda d: (d.get("n_candidates") or 0) >= 3),
)


def _text(m):
    return " ".join(str(m.get(k, "")) for k in
                    ("description", "observable_signature", "competing_explanation"))


def claimed_arm(m):
    """这条机制在讲哪一臂？`treatment` / `control` / `unknown`。"""
    t = _text(m).lower()
    has_t = any(w in t for w in TREATMENT_WORDS)
    has_c = any(w in t for w in CONTROL_WORDS)
    if has_t and not has_c:
        return "treatment"
    if has_c and not has_t:
        return "control"
    return "unknown"


def check_mechanism(m, by_id, max_reuse_share=0.5, min_cites=3, min_houses=2,
                    reuse_count=None):
    """一条机制的四项检查。返回 {name: (ok, got)}。"""
    cites = m.get("evidence_decisions") or []
    if isinstance(cites, str):
        cites = [cites]
    found = [by_id[c] for c in cites if c in by_id]
    missing = [c for c in cites if c not in by_id]

    out = {}
    out["引用的 decision_id 都真实存在"] = (not missing, missing[:5])
    out["引用数 ≥ %d" % min_cites] = (len(found) >= min_cites, len(found))

    houses = {d.get("scene") or d.get("house") or d.get("scene_id") for d in found}
    houses.discard(None)
    out["引用来自 ≥%d 栋房子（排除偶然）" % min_houses] = (
        len(houses) >= min_houses or len(found) == 0, sorted(houses)[:4])

    # ① 臂匹配 —— 卡 19 栽得最狠的一条
    arm_claim = claimed_arm(m)
    arms = collections.Counter(d.get("arm") for d in found)
    if arm_claim == "treatment":
        # 讲插墙的机制，引用里必须**有**受扰动臂（B 臂）的决策
        ok = any(str(a).upper().startswith("B") for a in arms)
        out["★ 讲受扰动的机制，引用里必须有受扰动臂"] = (ok, dict(arms))
    elif arm_claim == "control":
        ok = any(str(a).upper().startswith("A") for a in arms)
        out["★ 讲对照的机制，引用里必须有对照臂"] = (ok, dict(arms))
    else:
        out["臂匹配（本机制未指明臂，跳过）"] = (True, dict(arms))

    # ② 复用
    n_mech = (reuse_count or {}).get("__n_mech__", 1)
    # ⚠ 复用只在机制够多时才有意义：只有 1 条机制时它当然"独占"自己的引用，
    #   拿 1/1=1.0 去判会把自洽的机制误杀（自测抓到）。
    if reuse_count is not None and found and n_mech >= 3:
        # 被**别的**机制共用的最大比例
        share = max((reuse_count.get(c, 1) - 1) for c in cites if c in by_id) / \
            float(n_mech - 1)
        out["★ 引用不被过半机制共用（≤%.0f%%）" % (100 * max_reuse_share)] = (
            share <= max_reuse_share + 1e-9, round(share, 3))

    # ③ 签名可核
    sig = str(m.get("observable_signature", ""))
    preds = [fn for pat, fn in SIGNATURE_PATTERNS if pat.search(sig)]
    if not preds:
        out["★ 签名必须写成可判定形式（否则无法核）"] = (False, sig[:60])
    else:
        hits = sum(1 for d in found if all(fn(d) for fn in preds))
        out["★ 签名在被引用的决策上真的成立（≥半数）"] = (
            bool(found) and hits >= (len(found) + 1) // 2, "%d/%d" % (hits, len(found)))
    return out


def run(mechanisms, decisions, **kw):
    by_id = {}
    for d in decisions:
        did = d.get("decision_id")
        if did:
            by_id[str(did)] = d

    # 统计每条决策被几条机制引用
    reuse = collections.Counter()
    for m in mechanisms:
        c = m.get("evidence_decisions") or []
        if isinstance(c, str):
            c = [c]
        for x in set(c):
            reuse[str(x)] += 1
    reuse["__n_mech__"] = len(mechanisms)

    rows = []
    for m in mechanisms:
        checks = check_mechanism(m, by_id, reuse_count=reuse, **kw)
        bad = [k for k, (ok, _g) in checks.items() if not ok]
        rows.append({"mechanism_id": m.get("mechanism_id", "?"),
                     "claimed_arm": claimed_arm(m), "ok": not bad,
                     "failed": bad, "checks": {k: [v[0], v[1]]
                                               for k, v in checks.items()}})
    n_ok = sum(1 for r in rows if r["ok"])
    return {"n_mechanisms": len(rows), "n_pass": n_ok,
            "pass_rate": round(n_ok / max(len(rows), 1), 4), "rows": rows}


# ---------------------------------------------------------------------------
def _dec(did, arm, scene, regret, best, ncand=4):
    return {"decision_id": did, "arm": arm, "scene": scene,
            "regret_m": regret, "was_best": best, "n_candidates": ncand}


def selftest():
    decs = ([_dec("A-h1-%d" % i, "A", "h1", 0.0, True) for i in range(4)] +
            [_dec("A-h2-%d" % i, "A", "h2", 0.0, True) for i in range(4)] +
            [_dec("B-h1-%d" % i, "B", "h1", 5.0, False) for i in range(4)] +
            [_dec("B-h2-%d" % i, "B", "h2", 4.0, False) for i in range(4)])

    good = {"mechanism_id": "M-good",
            "description": "After a wall is inserted the policy keeps choosing the "
                           "frontier behind the barrier.",
            "observable_signature": "regret_m is high and the chosen frontier is "
                                    "sub-optimal",
            "competing_explanation": "the wall simply lengthens every path",
            "evidence_decisions": ["B-h1-0", "B-h1-1", "B-h2-0", "B-h2-1"]}
    # ★ 复刻卡 19：讲插墙，引用却全来自 A 臂
    wrong_arm = dict(good, mechanism_id="M-wrongarm",
                     evidence_decisions=["A-h1-0", "A-h1-1", "A-h2-0", "A-h2-1"])
    # 签名与被引用的决策矛盾（说 regret 为零，引的却是 regret=5 的 B 臂）
    # ⚠ 各变体用**不同的**引用集，否则它们互相之间就先触发"复用"，
    #   测不出各自那条失效模式（自测第一版就栽在这里）
    contra = dict(good, mechanism_id="M-contra",
                  observable_signature="regret_m is zero for these decisions",
                  evidence_decisions=["B-h1-2", "B-h1-3", "B-h2-2", "B-h2-3"])
    # 签名写成不可核的空话 —— 注意：正则判不了"空泛"，只能判**有没有指名可测字段**。
    # 所以这里用一句完全没提任何可测量的话（提了 sub-optimal 就是可测的）。
    vague = dict(good, mechanism_id="M-vague",
                 observable_signature="the agent seems confused about the layout",
                 evidence_decisions=["B-h1-2", "B-h2-2", "B-h2-3"])
    # 引用太少 + 全来自同一栋房子
    thin = dict(good, mechanism_id="M-thin", evidence_decisions=["B-h1-3"])
    # 引用不存在的 id
    ghost = dict(good, mechanism_id="M-ghost",
                 evidence_decisions=["B-h9-0", "B-h9-1", "B-h9-2"])

    r_good = run([good], decs)["rows"][0]
    r_wrong = run([wrong_arm], decs)["rows"][0]
    r_contra = run([contra], decs)["rows"][0]
    r_vague = run([vague], decs)["rows"][0]
    r_thin = run([thin], decs)["rows"][0]
    r_ghost = run([ghost], decs)["rows"][0]
    # ★ 复刻卡 19 的复用：5 条机制共用同 3 条决策
    shared = ["B-h1-0", "B-h1-1", "B-h2-0"]
    r_reuse = run([dict(good, mechanism_id="M%d" % i, evidence_decisions=shared)
                   for i in range(5)], decs)

    def failed(r, key):
        return any(key in f for f in r["failed"])

    checks = [
        ("自洽的机制放行", r_good["ok"], r_good["failed"]),
        ("★ 复刻卡 19：讲插墙却只引 A 臂 ⇒ 判出来",
         failed(r_wrong, "受扰动臂"), r_wrong["failed"][:2]),
        ("识别出机制在讲哪一臂", r_wrong["claimed_arm"] == "treatment",
         r_wrong["claimed_arm"]),
        ("★ 签名与被引用决策矛盾 ⇒ 判出来（说 regret=0，引的是 regret=5）",
         failed(r_contra, "签名在被引用"), r_contra["failed"][:2]),
        ("★ 签名写成空话（不可判定）⇒ 判出来",
         failed(r_vague, "可判定形式"), r_vague["failed"][:2]),
        ("★ 复刻卡 19：5 条机制共用同 3 条决策 ⇒ 判出来",
         all(failed(r, "共用") for r in r_reuse["rows"]), r_reuse["pass_rate"]),
        ("引用太少 / 只来自一栋房子 ⇒ 判出来",
         failed(r_thin, "引用数") or failed(r_thin, "栋房子"), r_thin["failed"][:2]),
        ("引用了不存在的 decision_id ⇒ 判出来",
         failed(r_ghost, "真实存在"), r_ghost["failed"][:2]),
        ("★ 不问 Agent 对不对，只用模拟器产出的既成事实",
         all(k in ("decision_id", "arm", "scene", "regret_m", "was_best",
                   "n_candidates") for k in decs[0]), sorted(decs[0])),
        ("★ 整批 6 条里只有自洽的那条过（各变体用不同引用集，互不干扰）",
         run([good, wrong_arm, contra, vague, thin, ghost], decs)["n_pass"] == 1,
         [r["mechanism_id"] for r in
          run([good, wrong_arm, contra, vague, thin, ghost], decs)["rows"] if r["ok"]]),
    ]
    ok = True
    for lab, good_, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good_ else "FAIL", lab, got))
        ok &= bool(good_)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mechanisms", default="")
    ap.add_argument("--decisions", default="")
    ap.add_argument("--min-cites", type=int, default=3)
    ap.add_argument("--min-houses", type=int, default=2)
    ap.add_argument("--max-reuse-share", type=float, default=0.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.mechanisms or not a.decisions:
        ap.error("需要 --mechanisms 和 --decisions（或 --selftest）")

    with open(a.mechanisms, "r", encoding="utf-8") as fh:
        mj = json.load(fh)
    mechs = mj.get("mechanisms", mj) if isinstance(mj, dict) else mj
    with open(a.decisions, "r", encoding="utf-8") as fh:
        dj = json.load(fh)
    decs = dj.get("decisions", dj) if isinstance(dj, dict) else dj

    r = run(mechs, decs, min_cites=a.min_cites, min_houses=a.min_houses,
            max_reuse_share=a.max_reuse_share)
    print("=" * 84)
    print("机制 %d ｜ **引用自洽的 %d（%.1f%%）**"
          % (r["n_mechanisms"], r["n_pass"], 100 * r["pass_rate"]))
    print("-" * 84)
    for row in r["rows"]:
        print("[%s] %-16s 讲的是 %-9s %s"
              % ("PASS" if row["ok"] else "FAIL", row["mechanism_id"],
                 row["claimed_arm"], "" if row["ok"] else "｜ " + "；".join(row["failed"])))
    print("=" * 84)
    print("读法：**没过的机制作废，不进旋钮词表。** 这是第四层闸门 ——")
    print("      前三层查格式/字段/机制-规格对应，这一层查**引用支不支持主张**。")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if r["n_pass"] == r["n_mechanisms"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
