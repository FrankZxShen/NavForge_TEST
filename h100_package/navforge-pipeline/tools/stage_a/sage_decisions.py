#!/usr/bin/env python3
"""读 SAGE 决策记录 —— 出四个数，并导出可归因的失败包给 mac。

# 四个数：决定这批失败值不值得送去归因

裸 Qwen3-VL-2B 大概率答不出 `Frontier Image i\\nReason:` 这个格式。
失败若是**格式失败**而不是**导航失败**，归因就是在给噪声编故事，
mac 那一晚的生成 + H100 那一轮训练全部打水漂。

    parse_ok_rate     ≥ 0.50    低于此：失败是格式失败，★ 别归因
    abort_rate        ≤ 0.30    高于此：subtask 大量被 break，连轨迹都没有
    multi_cand_rate   ≥ 0.30    低于此：只有一个候选 = 没得选，不是选择失败
    n_regret_pos      ≥ 100     低于此：可归因的决策点太少

**判据写死在这里，不许跑完看结果再改。**

# 为什么要 regret_m 过滤

GOAT 的失败有七种成因，只有两种和"frontier 选择"有关：

    ① 检测器从头到尾没认出目标      ② snapshot 聚类失败
    ③ ★ 过早选 Snapshot（卡 37 的 M1）  ④ 撞满步数上限
    ⑤ ★ frontier 选错方向            ⑥ 格式解析被 abort
    ⑦ 目标不可达 / navmesh 问题

`regret_m > 0` 才说明**当时有更好的候选却没选** ⇒ ③⑤。
其余的病根不在 π，给它们造场景治不了。

# 红线

`regret_m` 由 `sage_recorder` 用模拟器 pathfinder 算出（红线 2），
**不是从答对答错反推的**。本模块只做统计与筛选，不产生任何新标签。

# 用法

    python -m tools.stage_a.sage_decisions --selftest
    python -m tools.stage_a.sage_decisions stats  --records $WORK/sage_records \\
        --out $WORK/sage_stats.json
    python -m tools.stage_a.sage_decisions export --records $WORK/sage_records \\
        --frames-root $WORK/results/exp_eval_goatbench \\
        --out $WORK/attrib_pack.json --top 200
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os

SCHEMA = "navforge.sage_stats.v1"

# ★ 判据写死。跑之前定，不许看到结果再改。
GATES = {
    "parse_ok_rate": (">=", 0.50),
    "abort_rate": ("<=", 0.30),
    "multi_cand_rate": (">=", 0.30),
    "n_regret_pos": (">=", 100),
}

ABORT_OUTCOMES = ("abort_parse", "abort_setpoint")
FAIL_OUTCOMES = ("fail_wrong_place", "fail_timeout")


def _read_jsonl(paths):
    rows = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue          # 跑批中途被杀会留半行，跳过即可
        except OSError:
            continue
    return rows


def load(records_dir):
    """读一个记录目录（支持多切片并行产生的 *_<tag>.jsonl）。"""
    dec = _read_jsonl(sorted(glob.glob(os.path.join(records_dir, "decisions*.jsonl"))))
    eps = _read_jsonl(sorted(glob.glob(os.path.join(records_dir, "episodes*.jsonl"))))
    return dec, eps


def compute_stats(decisions, episodes):
    """四个数 + 分布。全部是算出来的，没有手写常量。"""
    real = [d for d in decisions if not d.get("aborted")]
    aborts = [d for d in decisions if d.get("aborted")]

    n_dec = len(real)
    n_parse_ok = sum(1 for d in real if d.get("parse_ok"))
    n_multi = sum(1 for d in real if (d.get("n_candidates") or 0) >= 2)
    regrets = [d["regret_m"] for d in real if d.get("regret_m") is not None]
    n_regret_pos = sum(1 for r in regrets if r > 0)

    n_eps = len(episodes)
    outcomes = collections.Counter(e.get("outcome", "?") for e in episodes)
    n_abort_eps = sum(outcomes[o] for o in ABORT_OUTCOMES)
    n_fail_eps = sum(outcomes[o] for o in FAIL_OUTCOMES)
    n_success = outcomes.get("success", 0)

    def rate(a, b):
        return round(a / b, 4) if b else 0.0

    stats = {
        "schema": SCHEMA,
        "derived": True,
        # -- 四个闸门数 --
        "parse_ok_rate": rate(n_parse_ok, n_dec),
        "abort_rate": rate(n_abort_eps, n_eps),
        "multi_cand_rate": rate(n_multi, n_dec),
        "n_regret_pos": n_regret_pos,
        # -- 支撑数 --
        "n_decisions": n_dec,
        "n_abort_records": len(aborts),
        "n_episodes": n_eps,
        "n_success": n_success,
        "n_fail": n_fail_eps,
        "n_abort_episodes": n_abort_eps,
        "success_rate": rate(n_success, n_eps),
        "outcome_hist": dict(outcomes),
        "goal_type_hist": dict(collections.Counter(
            e.get("goal_type", "?") for e in episodes)),
        # -- regret 分布 --
        "n_regret_computed": len(regrets),
        "regret_mean": round(sum(regrets) / len(regrets), 4) if regrets else None,
        "regret_max": round(max(regrets), 4) if regrets else None,
        # 选了 Snapshot = "我认为已经找到了" ⇒ 卡 37 的 M1 机制
        "chose_snapshot_rate": rate(
            sum(1 for d in real if d.get("chose_snapshot")), n_dec),
        "mean_candidates": round(
            sum((d.get("n_candidates") or 0) for d in real) / n_dec, 2) if n_dec else 0.0,
    }

    failed, reasons = [], []
    for key, (op, thr) in GATES.items():
        got = stats.get(key)
        ok = (got >= thr) if op == ">=" else (got <= thr)
        reasons.append({"key": key, "op": op, "threshold": thr, "value": got, "ok": bool(ok)})
        if not ok:
            failed.append(key)
    stats["gates"] = reasons
    stats["gate_pass"] = not failed
    stats["gate_failed"] = failed

    verdict = "GO"
    if "parse_ok_rate" in failed:
        verdict = "STOP_FORMAT"      # ★ 失败是格式失败，归因无意义
    elif "abort_rate" in failed:
        verdict = "STOP_ABORT"
    elif failed:
        verdict = "WEAK"
    stats["verdict"] = verdict
    stats["verdict_note"] = {
        "GO": "失败可用，送 mac 归因",
        "STOP_FORMAT": "★ 失败是格式失败不是导航失败。先让 π 在生成场景上训一轮拿到能出格式的 π_0，再开归因循环",
        "STOP_ABORT": "大量 subtask 被 break，没有轨迹。先查 VLM 服务与 prompt 长度限制",
        "WEAK": "可归因决策偏少，可归因但样本不足；加评测量或加轮数",
    }[verdict]
    return stats


def _oracle_coverage(decisions):
    """非 abort 的决策里，有多少条真的带了 `oracle_best`。

    这是 `regret_m` / `failure_mode` / 一切 oracle 判断的地基。
    缺了它下游**不会报错**，只会静默把所有失败判成 frontier 类。
    """
    real = [d for d in decisions if not d.get("aborted")]
    have = sum(1 for d in real if (d.get("oracle_best") or {}).get("kind"))
    return {"n_decisions": len(real), "n_with_oracle": have,
            "frac": round(have / len(real), 4) if real else None,
            "degenerate": bool(real and len(real) >= 20 and have / len(real) < 0.5)}


def _oracle_kind(d):
    return str(((d.get("oracle_best") or {}).get("kind") or "")).lower()


def _failure_mode(d):
    """给一条决策贴失败模式标签。**只看已落盘的字段，不做任何推断。**

    · `recall_miss`  —— oracle 判定该收口（snapshot），策略却没收口。
      这正是 `RESULTS_r1c_iter1.md §9` 去污染后的那个指标所测的东西，
      也是 §9.5 预注册为下一轮 ② 主判据的机制。
    · `commit_wrong` —— 收口了，但 oracle 说该继续探索。
    · `frontier_bad` —— 双方都在 frontier 上，只是选错了。
    """
    ok = _oracle_kind(d)
    chose_snap = bool(d.get("chose_snapshot"))
    if "snap" in ok:
        return "recall_miss" if not chose_snap else "frontier_bad"
    return "commit_wrong" if chose_snap else "frontier_bad"


FOCUS_MODES = ("all", "recall", "frontier")


def build_attrib_pack(decisions, episodes, frames_root="", top=200,
                      per_subtask_cap=5, focus="all"):
    """导出给 mac 归因的包。

    **只吃 fail_\\* 的 episode，且只取其中 regret_m > 0 的决策点。**
    不是整条 50 步轨迹 —— 那太糊，出不来具体机制（卡 43 的教训）。

    `focus`（2026-08-23 加）：
      · `all`      —— 原行为，所有失败决策按 regret 降序
      · `recall`   —— **只取 `recall_miss`**，即「该收口时没敢收口」
      · `frontier` —— 只取 frontier 选择类

    ★ 为什么加 focus：§9 证明「选 Memory 时的 regret」这个指标可被
      「不收口」机械刷分，§9.5 已把 ② 的主判据改为 recall。
      归因若仍在全体失败里按 regret 混着取，出来的配方就不对准那个机制。
      实测（r1c 的 π_D）：1321 条决策里 oracle 判该收口 827 条、其中 759 条没收口
      —— recall_miss 是失败池的大头，但按 regret 排序会与 494 条 frontier 类混在一起。
    ⚠ **这不是调闸门凑过关**：focus 不改任何阈值，只决定「诊断对准哪个机制」，
      且 `all` 仍是默认。选了哪种会写进包的 meta 与统计里，可复算。
    """
    if focus not in FOCUS_MODES:
        raise ValueError("focus 只能是 %s，给的是 %r" % (list(FOCUS_MODES), focus))
    fail_ids = {e["subtask_id"] for e in episodes
                if e.get("outcome") in FAIL_OUTCOMES and e.get("subtask_id")}
    ep_by_id = {e.get("subtask_id"): e for e in episodes}

    cands = []
    for d in decisions:
        if d.get("aborted") or d.get("subtask_id") not in fail_ids:
            continue
        r = d.get("regret_m")
        if r is None or r <= 0 or (d.get("n_candidates") or 0) < 2:
            continue
        d = dict(d)
        d["failure_mode"] = _failure_mode(d)
        cands.append(d)

    # 组成统计**在过滤之前**算，好让「我们丢掉了什么」始终可见
    composition = collections.Counter(d["failure_mode"] for d in cands)

    if focus == "recall":
        cands = [d for d in cands if d["failure_mode"] == "recall_miss"]
    elif focus == "frontier":
        cands = [d for d in cands if d["failure_mode"] == "frontier_bad"]

    cands.sort(key=lambda d: d["regret_m"], reverse=True)

    # ★ 每个 subtask 限额（卡 47 实测修正）。
    #   纯按 regret 降序取 top-N 会被少数长 episode 垄断 —— 撞满 num_step 的
    #   subtask 有几十个决策，若目标又远，它的每一个决策 regret 都高。
    #   卡 47 实测：200 条里 Top5 subtask 占 49%，且 92 条来自仅 5 个 timeout
    #   episode，goal_type 从 99/91/88 歪成 141/36/23。
    #   那样聚出来的是**那几个 episode 的特异性**，不是普遍机制 ——
    #   照它造场景治不了病。加限额后 Top5 占比降到 15%，goal_type 也回平。
    if per_subtask_cap and per_subtask_cap > 0:
        seen = collections.Counter()
        capped = []
        for d in cands:                       # 已按 regret 降序 ⇒ 每个 subtask 留最严重的几个
            sid = d.get("subtask_id")
            if seen[sid] >= per_subtask_cap:
                continue
            seen[sid] += 1
            capped.append(d)
        cands_sel = capped
    else:
        cands_sel = cands
    picked = cands_sel[:top]

    items = []
    for d in picked:
        ep = ep_by_id.get(d["subtask_id"], {})
        # ★ 2026-08-23 修：`candidates[].image` **本身就是相对路径**，
        #   实测长这样（r1c 的 π_D，28954 条全部如此）：
        #       "00803-k1cupFYWXJ6_0_0/frontier/000_0.png"
        #       "00803-k1cupFYWXJ6_0_0/snapshot/000_0-view_5.png"
        #   与 sage_recorder.py:332 的 `f"{subtask_id}/frontier/{step:03d}_{i}.png"` 一致。
        #   旧代码在它前面又拼了一层 `<scene>_ep_<episode>/frontier/`，拼出
        #       <root>/<scene>_ep_0/frontier/<scene>_0_0/frontier/000_0.png
        #   —— 全部落空；且把 snapshot 类也硬写成 frontier/。
        #   正确做法：直接 frames_root + image，一层都不加。
        #   （旧数据里 image 可能是裸文件名，那时退回卡 47 的拼法。）
        _parts = str(d.get("subtask_id", "")).rsplit("_", 2)
        _epdir = f"{_parts[0]}_ep_{_parts[1]}" if len(_parts) == 3 else ""

        def _frame_path(name, kind):
            if not (frames_root and name):
                return name
            if "/" in str(name):                 # 已是相对路径 —— 直接拼
                return os.path.join(frames_root, name)
            sub = "snapshot" if "snap" in str(kind).lower() else "frontier"
            if _epdir:                           # 旧布局兜底
                return os.path.join(frames_root, _epdir, sub, name)
            return os.path.join(frames_root, name)
        # ★ 2026-08-25 修：kind 比较必须大小写无关。
        #   SAGE 落盘的 `chosen.kind` 是 "Frontier"/"SnapShot"（首字母大写，见
        #   sage_recorder），而 `candidates[].kind` 是 "frontier"/"snapshot"（小写）。
        #   原来这里直接用 `==`，于是 **is_chosen 永远为 False** —— 盘上 r1/r1c/piD/
        #   r2b/r2c 五份包命中数全是 0。后果不是报错而是静默降级：
        #   `decision_attribution._decision_prompt` 里 chosen 恒为 None，
        #   标着「CHOSEN by the agent (wrong)」的那张图从来没进过 prompt，
        #   「选了 A 其实该选 B」的对照从未真正送到模型面前。
        #   `oracle_best.kind` 恰好是小写才一直是对的 —— 这也是它没被发现的原因。
        def _same_kind(ref, kind):
            return str((ref or {}).get("kind") or "").lower() == str(kind or "").lower()

        imgs = []
        for c in d.get("candidates", []):
            name = c.get("image")
            imgs.append({
                "idx": c.get("idx"),
                "kind": c.get("kind"),
                "image": name,
                "path": _frame_path(name, c.get("kind")),
                "geodesic_to_goal": c.get("geodesic_to_goal"),
                "is_chosen": c.get("idx") == (d.get("chosen") or {}).get("idx")
                             and _same_kind(d.get("chosen"), c.get("kind")),
                "is_oracle_best": c.get("idx") == (d.get("oracle_best") or {}).get("idx")
                                  and _same_kind(d.get("oracle_best"), c.get("kind")),
            })
        items.append({
            "subtask_id": d["subtask_id"],
            "scene_id": d.get("scene_id"),
            "step": d.get("step"),
            "question": d.get("question"),
            "goal_type": d.get("goal_type"),
            "episode_outcome": ep.get("outcome"),
            "episode_final_distance": ep.get("final_distance"),
            "regret_m": d["regret_m"],
            "failure_mode": d.get("failure_mode"),
            "chosen": d.get("chosen"),
            "oracle_best": d.get("oracle_best"),
            "raw_response": d.get("raw_response"),
            "reason": d.get("reason"),
            "candidate_images": imgs,
        })

    return {
        "schema": "navforge.attrib_pack.v1",
        "derived": True,
        "frames_root": frames_root,
        "n_failed_episodes": len(fail_ids),
        "n_candidate_decisions": len(cands),
        "n_exported": len(items),
        "n_subtasks_exported": len({i["subtask_id"] for i in items}),
        "n_scenes_exported": len({i["scene_id"] for i in items}),
        "top": top,
        "per_subtask_cap": per_subtask_cap,
        "focus": focus,
        # ★ 2026-08-23：直接量**病因**，不靠组成比例这个代理。
        #   `_failure_mode` 在 `oracle_best` 缺失时 ok="" ⇒ 掉到最后一支 ⇒ 判成
        #   frontier_bad（chose_snapshot 为真的则判 commit_wrong）。
        #   r1b 的 piD 实测 703/703 全 frontier_bad。
        #   一开始我用「单一模式占 100%」当指纹，实测抹掉 oracle 得到的是
        #   93.7% + 6.3%，判据根本不触发 —— 代理量不可靠，所以改成直接数
        #   有多少条决策带得动 oracle_best。它是 regret/oracle 一切判断的地基。
        "oracle_coverage": _oracle_coverage(decisions),
        # ★ 过滤**之前**的组成 —— 「本次诊断丢掉了哪些机制」必须留痕，
        #   否则下一轮读这个包的人无法判断配方为什么只覆盖一种失败。
        "composition_before_focus": dict(composition),
        "n_after_focus": len(cands),
        "note": "只含 fail_* episode 中 regret_m>0 且候选≥2 的决策点；"
                "regret_m 由模拟器 pathfinder 算出，非从答对答错反推；"
                "failure_mode 由 oracle_best.kind 与 chose_snapshot 两个已落盘字段判定，不做推断",
        "items": items,
    }


def _print_stats(s):
    print("=" * 66)
    print("SAGE 决策记录 · 统计")
    print("=" * 66)
    print(f"  episode {s['n_episodes']:5d}   成功 {s['n_success']:4d}"
          f"   失败 {s['n_fail']:4d}   abort {s['n_abort_episodes']:4d}"
          f"   SR {s['success_rate']:.3f}")
    print(f"  决策    {s['n_decisions']:5d}   平均候选 {s['mean_candidates']:.2f}"
          f"   选 Snapshot 率 {s['chose_snapshot_rate']:.3f}")
    if s["regret_mean"] is not None:
        print(f"  regret  均值 {s['regret_mean']:.3f}  最大 {s['regret_max']:.3f}"
              f"  可算 {s['n_regret_computed']}")
    print("-" * 66)
    for g in s["gates"]:
        mark = "OK  " if g["ok"] else "FAIL"
        print(f"  [{mark}] {g['key']:16s} {g['op']} {g['threshold']:<6} 实际 {g['value']}")
    print("-" * 66)
    print(f"  outcome: {s['outcome_hist']}")
    print(f"  ★ {s['verdict']} —— {s['verdict_note']}")
    print("=" * 66)


def _selftest():
    import tempfile

    ok, fail = 0, 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s" % name)

    SC = "00821-eF36g7L6Z9M"          # 真实格式：<scene>_<episode>_<idx>

    def dec(sid, step, regret, ncand=2, parse_ok=True, aborted=False, snap=False):
        row = {"subtask_id": f"{SC}_0_{sid}", "scene_id": SC, "step": step,
               "n_candidates": ncand, "parse_ok": parse_ok, "regret_m": regret,
               "chose_snapshot": snap, "question": "find toilet",
               # ★ 用 SAGE 真实落盘的大小写（"Frontier"，首字母大写）。
               #   原 fixture 写的是小写，于是下面「标出实际选择」那条 check
               #   在 is_chosen 恒为 False 的情况下依然通过 —— fixture 不复现生产，
               #   缺陷就一路带到了 r1/r1c/piD/r2b/r2c 五轮产物里。
               "chosen": {"kind": "Frontier", "idx": 0},
               "oracle_best": {"kind": "frontier", "idx": 1},
               "candidates": [
                   {"kind": "frontier", "idx": 0, "image": f"{step}_0.png",
                    "geodesic_to_goal": 9.0},
                   {"kind": "frontier", "idx": 1, "image": f"{step}_1.png",
                    "geodesic_to_goal": 3.0}]}
        if aborted:
            row["aborted"] = True
            row["abort_outcome"] = "abort_parse"
        return row

    def ep(sid, outcome):
        return {"subtask_id": f"{SC}_0_{sid}", "outcome": outcome,
                "goal_type": "object", "final_distance": 4.2}

    # 1) 健康数据 → GO
    ds = [dec("a", i, 6.0) for i in range(60)] + [dec("b", i, 6.0) for i in range(60)]
    es = [ep("a", "fail_wrong_place"), ep("b", "fail_timeout"), ep("c", "success")]
    s = compute_stats(ds, es)
    check("parse_ok_rate=1.0", s["parse_ok_rate"] == 1.0)
    check("multi_cand_rate=1.0", s["multi_cand_rate"] == 1.0)
    check("n_regret_pos=120", s["n_regret_pos"] == 120)
    check("abort_rate=0", s["abort_rate"] == 0.0)
    check("verdict=GO", s["verdict"] == "GO")
    check("gate_pass", s["gate_pass"] is True)
    check("SR 算对", abs(s["success_rate"] - 1 / 3) < 1e-3)

    # 2) ★ 格式崩 → STOP_FORMAT（裸 2B 的典型场景）
    ds2 = [dec("a", i, 6.0, parse_ok=(i % 5 == 0)) for i in range(100)]
    s2 = compute_stats(ds2, [ep("a", "fail_wrong_place")])
    check("格式崩 → STOP_FORMAT", s2["verdict"] == "STOP_FORMAT")
    check("parse_ok_rate=0.2", abs(s2["parse_ok_rate"] - 0.2) < 1e-6)

    # 3) abort 多 → STOP_ABORT
    s3 = compute_stats([dec("a", 0, 6.0)] * 200,
                       [ep("a", "abort_parse"), ep("b", "abort_setpoint"),
                        ep("c", "fail_wrong_place")])
    check("abort 多 → STOP_ABORT", s3["verdict"] == "STOP_ABORT")

    # 4) regret 少 → WEAK
    s4 = compute_stats([dec("a", i, 6.0) for i in range(10)],
                       [ep("a", "fail_wrong_place")])
    check("regret 少 → WEAK", s4["verdict"] == "WEAK")

    # 5) abort 记录不计入决策分母
    s5 = compute_stats([dec("a", 0, 6.0), dec("a", 1, None, aborted=True)],
                       [ep("a", "fail_wrong_place")])
    check("abort 不进决策分母", s5["n_decisions"] == 1 and s5["n_abort_records"] == 1)

    # 6) 导出包：只吃 fail_*，只取 regret>0
    ds6 = ([dec("a", i, 5.0) for i in range(3)]      # 失败 → 要
           + [dec("s", i, 5.0) for i in range(3)]    # 成功 → 不要
           + [dec("a", 9, 0.0)]                      # regret=0 → 不要
           + [dec("a", 8, 2.0, ncand=1)])            # 单候选 → 不要
    pack = build_attrib_pack(ds6, [ep("a", "fail_wrong_place"), ep("s", "success")],
                             frames_root="/frames", top=200)
    check("只导出失败 episode 的高 regret 决策", pack["n_exported"] == 3)
    check("不含成功 episode", all(i["subtask_id"].endswith("_a") for i in pack["items"]))
    check("按 regret 降序", pack["items"][0]["regret_m"] >= pack["items"][-1]["regret_m"])
    check("标出 oracle 最优", any(im["is_oracle_best"] for im in pack["items"][0]["candidate_images"]))
    check("标出实际选择", any(im["is_chosen"] for im in pack["items"][0]["candidate_images"]))
    # ★ 回归：kind 大小写不一致时仍须命中，且必须命中**正确那一张**。
    #   这条是 2026-08-25 补的——原来只有上面那句，而 fixture 用小写 kind，
    #   所以 is_chosen 恒 False 的缺陷能一路通过自测。
    _ci = pack["items"][0]["candidate_images"]
    _chosen = [im for im in _ci if im["is_chosen"]]
    check("★ chosen.kind 大小写不一致时仍命中", len(_chosen) == 1)
    check("★ 命中的是 chosen.idx 那一张",
          bool(_chosen) and _chosen[0]["idx"] == 0 and _chosen[0]["kind"] == "frontier")
    check("★ chosen 与 oracle 不是同一张",
          bool(_chosen) and not _chosen[0]["is_oracle_best"])
    # SnapShot（驼峰）同样要命中
    _snap = build_attrib_pack(
        [{"subtask_id": f"{SC}_0_z", "scene_id": SC, "step": 0, "n_candidates": 2,
          "parse_ok": True, "regret_m": 4.0, "chose_snapshot": True, "question": "q",
          "chosen": {"kind": "SnapShot", "idx": 1},
          "oracle_best": {"kind": "frontier", "idx": 0},
          "candidates": [{"kind": "frontier", "idx": 0, "image": "0_0.png",
                          "geodesic_to_goal": 9.0},
                         {"kind": "snapshot", "idx": 1, "image": "0_1.png",
                          "geodesic_to_goal": 3.0}]}],
        [ep("z", "fail_wrong_place")], frames_root="/frames", top=200)
    check("★ SnapShot（驼峰）也命中",
          sum(1 for im in _snap["items"][0]["candidate_images"] if im["is_chosen"]) == 1)
    check("帧路径含 episode 目录 + frontier/",
          pack["items"][0]["candidate_images"][0]["path"]
          == f"/frames/{SC}_ep_0/frontier/" + pack["items"][0]["candidate_images"][0]["image"])
    check("top 截断生效", build_attrib_pack(ds6, [ep("a", "fail_wrong_place")], top=2)["n_exported"] == 2)

    # 6b) ★ 每 subtask 限额：防少数长 episode 垄断（卡 47 实测 Top5 占 49%）
    hog = [dec("hog", i, 100.0 - i) for i in range(40)]      # 一个 subtask 40 条高 regret
    others = [dec(f"o{k}", 0, 5.0) for k in range(10)]       # 10 个 subtask 各 1 条
    es6b = [ep("hog", "fail_timeout")] + [ep(f"o{k}", "fail_wrong_place") for k in range(10)]
    nocap = build_attrib_pack(hog + others, es6b, top=200, per_subtask_cap=0)
    capped = build_attrib_pack(hog + others, es6b, top=200, per_subtask_cap=5)
    hog_id = f"{SC}_0_hog"
    check("不限额时被单个 subtask 垄断",
          sum(1 for i in nocap["items"] if i["subtask_id"] == hog_id) == 40)
    check("限额后该 subtask 只留 5 条",
          sum(1 for i in capped["items"] if i["subtask_id"] == hog_id) == 5)
    check("限额后覆盖全部 11 个 subtask", capped["n_subtasks_exported"] == 11)
    check("限额留的是 regret 最高的几条",
          max(i["regret_m"] for i in capped["items"]) == 100.0)

    # 7) 读盘：坏行跳过、多切片合并
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "decisions_0.jsonl"), "w") as fh:
            fh.write(json.dumps(dec("a", 0, 1.0)) + "\n")
            fh.write('{"broken": \n')                       # 被杀留下的半行
        with open(os.path.join(d, "decisions_1.jsonl"), "w") as fh:
            fh.write(json.dumps(dec("b", 0, 1.0)) + "\n")
        with open(os.path.join(d, "episodes_0.jsonl"), "w") as fh:
            fh.write(json.dumps(ep("a", "fail_wrong_place")) + "\n")
        dd, ee = load(d)
        check("多切片合并 + 坏行跳过", len(dd) == 2 and len(ee) == 1)

    # 8) 空目录不崩
    s8 = compute_stats([], [])
    check("空输入不崩", s8["n_decisions"] == 0 and s8["verdict"] == "STOP_FORMAT")

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p1 = sub.add_parser("stats", help="出四个数 + 闸门判定")
    p1.add_argument("--records", required=True)
    p1.add_argument("--out", default="")

    p2 = sub.add_parser("export", help="导出失败决策包给 mac 归因")
    p2.add_argument("--records", required=True)
    p2.add_argument("--frames-root", default="")
    p2.add_argument("--out", required=True)
    p2.add_argument("--top", type=int, default=200)
    p2.add_argument("--per-subtask-cap", type=int, default=5,
                    help="每个 subtask 最多取几条（默认 5；0=不限，不建议）")
    p2.add_argument("--focus", default="all", choices=list(FOCUS_MODES),
                    help="诊断对准哪个失败机制：all（默认，原行为）/ "
                         "recall（该收口时没收口，§9.5 预注册的 ② 主判据）/ frontier")

    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    dec, eps = load(a.records)
    if a.cmd == "stats":
        s = compute_stats(dec, eps)
        _print_stats(s)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(s, fh, ensure_ascii=False, indent=2)
            print(f"  → {a.out}")
        return 0 if s["gate_pass"] else 2      # 退出码 2 = 闸门没过

    pack = build_attrib_pack(dec, eps, a.frames_root, a.top, a.per_subtask_cap,
                             focus=a.focus)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(pack, fh, ensure_ascii=False, indent=2)
    print(f"失败 episode {pack['n_failed_episodes']} ｜ 可归因决策 "
          f"{pack['n_candidate_decisions']} ｜ 导出 {pack['n_exported']} "
          f"（{pack['n_subtasks_exported']} subtask / {pack['n_scenes_exported']} scene，"
          f"每 subtask 上限 {pack['per_subtask_cap']}）")
    comp = pack.get("composition_before_focus") or {}
    if comp:
        tot = sum(comp.values()) or 1
        print("  失败机制组成（过滤前）：" + "　".join(
            f"{k} {v}（{100.0*v/tot:.1f}%）" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])))
    if pack.get("focus") != "all":
        print(f"  ★ focus={pack['focus']} ⇒ 过滤后剩 {pack['n_after_focus']} 条可选，"
              f"其余机制**本轮不诊断**（已记进包的 meta）")
    print(f"  → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
