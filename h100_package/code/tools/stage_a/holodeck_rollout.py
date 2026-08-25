#!/usr/bin/env python3
# stage_a/holodeck_rollout.py — 把 Holodeck/ProcTHOR 世界喂给**冻结的** FrontierBody
#
# 这是 W3-a 的收尾验收（MIGRATION §4 第 2 条的后半句：
# "导出可通行栅格 + 带类别标签物体位置 —— **直接喂现有执行体与统计层**"）。
#
# 纪律（照抄 HM3D 普查，一处不改）：
#   * 执行体：`FrontierBody(task="objectnav", selection="nearest_to_agent")`，**冻结**，
#     与 181 栋 HM3D 普查用的是同一个类、同一套参数。换的只有世界来源。
#   * 打分：`decision_regrets` / `score_episode`，同一套。
#   * 目标信息只经 `make_detector` 这一个通道进执行体（不许旁路给坐标）。
#
# ⚠ 只用全连通房子（`is_fully_connected`）。ProcTHOR-10k 实测只有 71.7% 全连通；
#   不筛的话目标可能落在断开的连通块里，"找不到" ≡ "目标不可达" ——
#   那正是 `STAGE_A_AUDIT` §3 判死的同义反复。

from __future__ import print_function

import os
import json
import glob

import numpy as np

from .holodeck_export import export_house, to_pathfinder, is_fully_connected
from .semantic_task import make_detector
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, summarize_regrets, score_episode)

MIN_GEODESIC = 3.0        # m，起点离目标太近就没得选，不成其为决策
SNAP_RADIUS = 1.2         # m，物体中心吸附到最近可走格的搜索半径


def _snap_to_free(free, origin, cell, xz, radius=SNAP_RADIUS):
    """物体中心 → 最近的可走格中心。

    为什么必须吸附：正式导出会把家具占地标成不可走，因此物体中心按定义落在障碍内。
    ObjectNav 的导航目标应是物体旁边最近的可走点；不吸附会把“目标点在家具内部”
    误当成世界不可达。
    """
    ix = int(round((xz[0] - origin[0]) / cell))
    iz = int(round((xz[1] - origin[1]) / cell))
    r = int(np.ceil(radius / cell))
    nx, nz = free.shape
    best, bd = None, 1e18
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            a, b = ix + di, iz + dj
            if 0 <= a < nx and 0 <= b < nz and free[a, b]:
                d = di * di + dj * dj
                if d < bd:
                    bd, best = d, (a, b)
    if best is None:
        return None
    return np.array([origin[0] + best[0] * cell, 0.0, origin[1] + best[1] * cell],
                    dtype=np.float32)


def build_episodes(ex, pf, n_per_house=10, seed=0, min_geodesic=MIN_GEODESIC,
                   only_category=None):
    """按类别造 objectnav episode。与 `semantic_task.build_episodes` 同构。

    ★ 卡 32 加 `only_category`：卡 31 的驱动是**先按全部类别随机采、再事后过滤**到
    `toilet`。40 个类别里挑中它的概率约 1/40 ⇒ 240 条采样只剩 0–3 条 toilet
    episode，`reached` 的样本量小得没法看。**直接指定类别，采样效率提高约 40 倍。**
    """
    rng = np.random.RandomState(seed)
    free, origin, cell = ex["free"], ex["origin"], ex["cell"]

    by_cat = {}
    for o in ex["objects"]:
        p = _snap_to_free(free, origin, cell, o["center_xz"])
        if p is None:
            continue
        by_cat.setdefault(o["category"], []).append(p)
    by_cat = {k: np.asarray(v) for k, v in by_cat.items() if len(v) >= 1}
    if only_category is not None:
        from .category_names import canonical_category      # noqa: PLC0415
        want = canonical_category(only_category)
        by_cat = {k: v for k, v in by_cat.items()
                  if canonical_category(k) == want}
    if not by_cat:
        return []

    xs, zs = np.nonzero(free)
    cats = sorted(by_cat)
    eps, tries = [], 0
    while len(eps) < n_per_house and tries < n_per_house * 20:
        tries += 1
        k = rng.randint(len(xs))
        start = np.array([origin[0] + xs[k] * cell, 0.0, origin[1] + zs[k] * cell],
                         dtype=np.float32)
        if not pf.is_navigable(start):
            continue
        cat = cats[rng.randint(len(cats))]
        T = by_cat[cat]
        best, bi = np.inf, -1
        for i, t in enumerate(T):
            g, _ = pf.geodesic(start, t)
            if np.isfinite(g) and g < best:
                best, bi = g, i
        if bi < 0 or best < min_geodesic:
            continue
        eps.append({"category": cat, "start": start,
                    "targets": T, "nearest_target": T[bi],
                    "oracle_geodesic_m": float(best),
                    "n_instances_of_cat": int(len(T))})
    return eps


def run_house(house, n_per_house=10, seed=0, cell=0.05,
              furniture_blocks=True):
    ex = export_house(house, cell=cell, furniture_blocks=furniture_blocks)
    pf = to_pathfinder(ex, seed=seed)
    rows = []
    for ep in build_episodes(ex, pf, n_per_house=n_per_house, seed=seed):
        body = FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
        assert_executor_contract(body)      # E1/E2/E3：不许旁路拿全图
        det = make_detector(pf, ep["targets"])
        goal = np.asarray(ep["nearest_target"], dtype=np.float32)
        res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal, detector=det)
        dr = decision_regrets(res, pf, goal)
        out = score_episode(res, ep["oracle_geodesic_m"])
        out.update(summarize_regrets(dr))
        out["decision_regrets"] = dr
        out["category"] = ep["category"]
        out.pop("decisions", None)
        rows.append(out)
    return rows, ex


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Holodeck/ProcTHOR 世界 → 冻结 FrontierBody（W3-a 验收）")
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=50)
    ap.add_argument("--n-per-house", type=int, default=10)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-furniture", action="store_true",
                    help="关闭家具占地（仅作保真度消融；正式 W3-a 默认开启）")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.skip_existing and a.out and os.path.isfile(a.out):
        print("已存在，跳过: %s" % a.out)
        return 0

    files = sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
    rows, used, skipped = [], 0, 0
    for f in files:
        if used >= a.n_houses:
            break
        with open(f, "r") as fh:
            house = json.load(fh)
        if not is_fully_connected(house):
            skipped += 1
            continue          # 见文件头：不筛就会重造"目标不可达"的同义反复
        try:
            r, _ = run_house(
                house, n_per_house=a.n_per_house, seed=a.seed, cell=a.cell,
                furniture_blocks=not a.no_furniture)
        except Exception as e:
            print("  [%s] 失败，跳过: %s" % (os.path.basename(f), str(e)[:70]))
            continue
        rows += r
        used += 1

    if not rows:
        raise SystemExit("没有跑出任何 episode")

    g = lambda k: np.array([float(r.get(k) or 0.0) for r in rows], dtype=float)
    nd, stuck, pl = g("n_decisions"), g("n_stuck_events"), g("path_len")
    found = np.array([bool(r.get("reached")) for r in rows], dtype=float)
    adv = float(np.median(pl / np.maximum(nd, 1.0)))
    drm = np.array([float(d["regret_m"]) for r in rows
                    for d in r.get("decision_regrets", [])
                    if isinstance(d, dict) and d.get("regret_m") is not None])

    print("=" * 74)
    print("W3-a 验收 · Holodeck/ProcTHOR 世界 → 冻结 FrontierBody")
    print("=" * 74)
    print("  房子 %d 栋（跳过非全连通 %d 栋） episode %d 条  决策 %d 次"
          % (used, skipped, len(rows), int(nd.sum())))
    print("  找到率 %.1f%%   决策/条 中位 %.0f   卡停 p99 %.0f / max %.0f"
          % (100 * found.mean(), np.median(nd),
             np.percentile(stuck, 99), stuck.max()))
    print("  每决策净推进中位 %.2f m" % adv)
    if len(drm):
        print("  决策级 regret: 中位 %.2f m  p90 %.2f m  有损占比 %.1f%%"
              % (np.median(drm), np.percentile(drm, 90), 100 * (drm > 0.5).mean()))

    # 与 census_merge 同一套健康闸门（阈值也一样，便于和 HM3D 直接比）
    from .census_merge import HEALTH
    checks = [
        ("卡停 p99 <= %d" % HEALTH["max_stuck_p99"],
         np.percentile(stuck, 99) <= HEALTH["max_stuck_p99"]),
        ("每决策净推进 >= %.2f m" % HEALTH["min_advance_m_per_decision"],
         adv >= HEALTH["min_advance_m_per_decision"]),
        ("找到率 >= %.0f%%" % (100 * HEALTH["min_found_rate"]),
         found.mean() >= HEALTH["min_found_rate"]),
    ]
    print("-" * 74)
    for name, ok in checks:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", name))
    ok_all = all(o for _, o in checks)
    print("  → %s" % ("链路打通，可挂统计层" if ok_all else "⚠ 先查，别拿这批数做结论"))

    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"n": len(rows), "n_houses": used,
                       "meta": {"seed": a.seed, "cell": a.cell,
                                "n_per_house": a.n_per_house,
                                "furniture_blocks": not a.no_furniture},
                       "rows": rows},
                      fh, ensure_ascii=False, default=str)
        print("saved: %s" % a.out)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
