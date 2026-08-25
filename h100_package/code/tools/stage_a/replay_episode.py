#!/usr/bin/env python3
"""定向重跑单条 episode，保留轨迹与全部决策记录（诊断用，不进统计）。

为什么需要它：普查产物为了体积把两样东西丢掉了 ——
  * `keep_trajectory` 默认 False（`reference_body.py` 的 `FrontierBody.__init__`）
  * `semantic_task.run_episode` 结尾 `out.pop("decisions", None)`
于是"某条 episode 到底怎么卡停 79 次的"永远查不清。本脚本把这两样留下来，
**只对指定的几条 episode 跑**，代价是秒级。

它复用 `semantic_task` 的场景加载与 episode 生成（同 seed ⇒ 逐条相同），
只把 rollout 那一段自己写一遍以保留原始记录。**不修改任何生产代码。**

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.replay_episode \\
      --scene 00878-XB4GS9ShBRE#f0 --category armchair \\
      --start-x 3.84 --start-z -1.39 \\
      --arms fbe,v2,v3,v3_t50 \\
      --out-dir "$NAVFORGE_WORK/replay_00878"

`--scene` 用普查产物里的 `scene` 字段原样（含 `#f0` 楼层后缀）。
`--start-x/--start-z` 从 `w4_worst20.csv` 取，容差 `--tol` 默认 0.05 m。

退出码 0 = 正常；1 = 没匹配到 episode；2 = 场景没加载出来。
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import (_load_floors, build_episodes,
                            make_detector, make_semantic_sensor)


ARM_SPECS = {
    # 名字            selection          alpha  aggregation  gate_m
    "fbe":     ("nearest_to_agent", None, None, None),
    "v2":      ("semantic",         None, None, None),
    "v3":      ("semantic_v3",      None, "max", 0.25),
    "v3_t50":  ("semantic_v3",      None, "max", 0.50),
    "v3_a0":   ("semantic_v3",      0.0,  "max", 0.50),
}


def _load_affinity():
    import hashlib
    from .semantic_policy import Affinity, DEFAULT_TABLE
    aff = Affinity.load()
    with open(DEFAULT_TABLE, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    return aff, sha


def find_episode(scene_name, category, start_xz, tol, n_per_scene, seed,
                 semantics="l1"):
    """按 (scene, category, start) 在同 seed 的 episode 集合里定位那一条。"""
    building = scene_name.split("#")[0]
    root = os.environ.get("HM3D_ROOT", ".")
    scenes, inst_by = _load_floors(root, None, semantics=semantics,
                                   n_shards=1, only_buildings={building})
    for sc in scenes:
        if sc["name"] != scene_name:
            continue
        base = sc.get("base_scene", sc["name"].split("#")[0])
        inst = inst_by.get(base, [])
        eps = build_episodes(sc, inst, n_per_scene=n_per_scene, seed=seed)
        for ep in eps:
            if category and str(ep["category"]) != str(category):
                continue
            s = np.asarray(ep["start"], dtype=float)
            if (abs(s[0] - start_xz[0]) <= tol
                    and abs(s[2] - start_xz[1]) <= tol):
                return sc, inst, ep
    return None, None, None


def run_one(scene, inst, ep, arm, affinity):
    """跑一条，**保留** decisions 与 trajectory。与 run_episode 逐行对齐，只多留两样。"""
    sel, alpha, agg, gate = ARM_SPECS[arm]
    pf = scene["pf"]
    kw = dict(task="objectnav", selection=sel, keep_trajectory=True)

    sem_sensor = None
    if sel in ("semantic", "semantic_v3"):
        from .semantic_policy import SemanticScorer, SemanticScorerV3
        Cls = SemanticScorerV3 if sel == "semantic_v3" else SemanticScorer
        skw = {}
        if alpha is not None:
            skw["alpha"] = alpha
        if sel == "semantic_v3" and agg is not None:
            skw["aggregation"] = agg
        kw["semantic_scorer"] = Cls(affinity, ep["category"], **skw)
        if gate is not None:
            kw["semantic_gate_m"] = gate
        sem_sensor = make_semantic_sensor(pf, inst, ep["category"])

    body = FrontierBody(pf, **kw)
    assert_executor_contract(body)
    det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal,
                       detector=det, semantic_sensor=sem_sensor)

    dr = decision_regrets(res, pf, goal)
    out = score_episode(res, ep["oracle_geodesic_m"])
    out.update(summarize_regrets(dr))
    out["decision_regrets"] = dr
    out["category"] = ep["category"]
    out["scene"] = ep["scene"]
    # ↓ 这两样正是普查产物丢掉的东西
    out["decisions_raw"] = res.get("decisions")
    out["trajectory"] = res.get("trajectory")
    out["arm"] = arm
    return out


def stuck_segments(traj, thresh=0.02, window=5):
    """从轨迹反推卡停位置：连续 `window` 步位移都 < thresh。

    普查里 `n_stuck_events` 只有计数，位置没落盘；轨迹在手就能反推出来，
    不必再去改执行体。
    """
    if not traj:
        return []
    t = np.asarray(traj, dtype=float)
    if t.ndim != 2 or len(t) < window + 1:
        return []
    d = np.linalg.norm(np.diff(t[:, [0, 2]], axis=0), axis=1)
    segs, run = [], 0
    for i, step in enumerate(d):
        if step < thresh:
            run += 1
            if run == window:
                segs.append({"step": int(i - window + 1),
                             "xz": [float(t[i, 0]), float(t[i, 2])]})
        else:
            run = 0
    return segs


def summarize(out):
    dr = out.get("decision_regrets") or []
    raw = out.get("decisions_raw") or []
    from collections import Counter
    oc = Counter(str(d.get("outcome")) for d in raw)
    segs = stuck_segments(out.get("trajectory"))
    return {
        "arm": out["arm"],
        "reached": bool(out.get("reached")),
        "n_steps": out.get("n_steps"),
        "path_len": round(float(out.get("path_len") or 0), 2),
        "spl": round(float(out.get("spl") or 0), 4),
        "n_frontier_decisions": out.get("n_frontier_decisions"),
        "n_scored_decisions": len(dr),
        "n_replans": out.get("n_replans"),
        "n_stuck_events": out.get("n_stuck_events"),
        "semantic_degraded": out.get("semantic_degraded"),
        "degradation_step": out.get("degradation_step"),
        "outcome_hist": dict(oc),
        "n_stuck_segments_from_traj": len(segs),
        "first_stuck_segments": segs[:5],
        "n_gating_applied": sum(
            1 for d in raw if d.get("semantic_gating_applied")),
        "n_changed_vs_fbe": sum(
            1 for d in raw if d.get("semantic_changed_vs_fbe")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True, help="含楼层后缀，如 00878-XB4GS9ShBRE#f0")
    ap.add_argument("--category", default=None)
    ap.add_argument("--start-x", type=float, required=True)
    ap.add_argument("--start-z", type=float, required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--n-per-scene", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--semantics", default="l1", choices=["l1", "l2"])
    ap.add_argument("--arms", default="fbe,v2,v3,v3_t50")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    bad = [s for s in arms if s not in ARM_SPECS]
    if bad:
        raise SystemExit("[FAIL] 未知臂 %r，可选：%s" % (bad, sorted(ARM_SPECS)))

    os.makedirs(a.out_dir, exist_ok=True)
    affinity, sha = _load_affinity()
    print("冻结先验 sha256 %s" % sha[:8])

    sc, inst, ep = find_episode(a.scene, a.category, (a.start_x, a.start_z),
                                a.tol, a.n_per_scene, a.seed, a.semantics)
    if sc is None:
        print("[FAIL] 场景 %s 没加载出来（检查 HM3D_SPLIT / 建筑名）" % a.scene)
        return 2
    if ep is None:
        print("[FAIL] 在 %s 上没匹配到 episode（category=%r start=(%.3f,%.3f) tol=%.3f）"
              % (a.scene, a.category, a.start_x, a.start_z, a.tol))
        return 1

    print("匹配到 episode: scene=%s category=%s start=%s oracle_geo=%.2f m"
          % (ep["scene"], ep["category"],
             np.round(np.asarray(ep["start"], dtype=float), 3).tolist(),
             float(ep["oracle_geodesic_m"])))

    summaries = []
    for arm in arms:
        out = run_one(sc, inst, ep, arm, affinity)
        s = summarize(out)
        summaries.append(s)
        p = os.path.join(a.out_dir, "replay_%s_%s.json"
                         % (a.scene.replace("#", "_"), arm))
        with open(p, "w") as fh:
            json.dump(out, fh, ensure_ascii=False, default=str)
        print("  [%-7s] reached=%-5s steps=%-5s replans=%-4s stuck=%-4s "
              "degraded=%-5s outcomes=%s"
              % (arm, s["reached"], s["n_steps"], s["n_replans"],
                 s["n_stuck_events"], s["semantic_degraded"], s["outcome_hist"]))

    sp = os.path.join(a.out_dir, "replay_summary_%s.json"
                      % a.scene.replace("#", "_"))
    with open(sp, "w") as fh:
        json.dump({"scene": a.scene, "category": ep["category"],
                   "start": [float(x) for x in np.asarray(ep["start"])],
                   "oracle_geodesic_m": float(ep["oracle_geodesic_m"]),
                   "semantic_prior_sha256": sha,
                   "arms": summaries}, fh, ensure_ascii=False, indent=2)
    print("saved: %s" % sp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
