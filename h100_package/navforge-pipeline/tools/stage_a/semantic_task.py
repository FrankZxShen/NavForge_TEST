#!/usr/bin/env python3
# stage_a/semantic_task.py — 语义搜索任务 + 决策级 regret 普查（D6）
#
# 任务（PI 2026-07-28b 定义）：
#   机器人从 HM3D 场景里的**随机位置**出发，去**找某一类物体**（"找一张桌子"）。
#   目标位置**对执行体不可见**——只能靠探索时"看见"。
#
# 为什么必须这样设（EXP-027 的教训）：
#   PointNav（目标坐标已知）下贪心 frontier 选择在真实房子里已近最优
#   （path_ratio 中位 1.05–1.17）→ **没有头部空间就没有失败可测**。
#   只有目标未知时，"该优先选哪个 frontier"才真正需要智能。
#
# 参考策略 = **最近 frontier（经典 FBE）**：
#   目标未知时"朝目标最近"根本算不出来；FBE 是无语义知识的规范基线，
#   任何像样的语义策略都该赢它。它的 regret 恰好刻画"纯几何在哪里会坑你"。
#
# 度量 = **每次决策的 oracle regret**（reference_body.decision_regrets）：
#   同一决策点、同一候选集内部比较 → 天然约掉"房子多大"这个混杂。
#
# ⚠ 检测模型是**理想化**的（几何可见性，非渲染）：距离 ≤ D 且视线不被
#   navmesh 上的不可通行区遮断即视为看见。故本普查的 regret 是真实难度的**下界**
#   （真实感知会漏检，只会更难）。渲染级检测属 Stage B。

from __future__ import print_function

import os
import json

import numpy as np

from . import semantic_scene as S
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, summarize_regrets, score_episode)

DETECT_RANGE = 3.0        # m，看见**目标**的最大距离（确认"找到了"用）
# 语义观测的量程 —— 与执行体的深度传感器量程一致（reference_body.SENSOR_RANGE=5.0）。
# ⚠ 不要复用 DETECT_RANGE：那是"确认目标"的距离，不是"看清那边有沙发"的距离。
#   首版误用 3.0 m 的后果（EXP-046 实测）：语义系数只在 **6%** 的 frontier 打分上非平凡、
#   每条 episode 平均只观测到 2 件物体 ⇒ 94% 的决策退化成纯 FBE，
#   于是"语义 π vs FBE"测出来几乎完全相同 —— 那是**通道饿死**，不是"语义没用"。
SEMANTIC_RANGE = 5.0
SUCCESS_DIST = 1.0        # m，判定"找到"的距离（ObjectNav 惯例）
VIS_STEP = 0.25           # m，视线采样步长
VIS_MAX_BLOCKED = 0.10    # 视线上不可通行采样点占比超过此值 = 被挡住


def line_of_sight(pf, a3, b3, step=VIS_STEP, max_blocked=VIS_MAX_BLOCKED):
    """几何可见性代理：两点直线上不可通行采样点的比例是否足够低。

    ⚠ 这是**代理**不是渲染：用 navmesh 的不可通行区近似"墙和大件家具会挡视线"。
    墙一定挡（非可通行），大件家具也会（navmesh 在其周围被腐蚀掉）。
    但小物件、玻璃、镜面等一律挡不住 → 结论偏"容易看见" → regret 偏小 → **下界**。
    """
    a = np.asarray(a3, dtype=float)
    b = np.asarray(b3, dtype=float)
    d = float(np.hypot(b[0] - a[0], b[2] - a[2]))
    if d < 1e-6:
        return True
    n = max(3, int(d / step))
    blocked = 0
    for t in np.linspace(0.0, 1.0, n):
        p = a + (b - a) * t
        if not pf.is_navigable(p):
            blocked += 1
    # 2026-08-03：近距离时 n 太小（d=0.05m → n=3），单点被挡就超阈值。
    # 允许至少 1 个被挡点，与 max_blocked 的比例逻辑配平。
    return blocked <= max(1, int(np.ceil(max_blocked * n)))


def make_detector(pf, targets_xyz, detect_range=DETECT_RANGE, success_dist=SUCCESS_DIST):
    """构造检测器：给执行体的**唯一**目标信息通道。

    targets_xyz: 同一目标类别的所有实例位置（找到任意一个都算成功——
                 这与 ObjectNav 的惯例一致："去找一把椅子"，哪把都行）。
    """
    T = np.asarray(targets_xyz, dtype=float).reshape(-1, 3)

    def detector(pos):
        p = np.asarray(pos, dtype=float)
        dxz = np.hypot(T[:, 0] - p[0], T[:, 2] - p[2])
        order = np.argsort(dxz)
        seen_xz, found = None, False
        for k in order:
            if dxz[k] > detect_range:
                break
            # 2026-08-03：成功半径以内**不查视线**。
            #   LOS 的作用是防"隔墙看见远处目标"，1 m 内没有这个风险；
            #   而 line_of_sight 的比例判据在 d<=1 m 时只有 3–4 个采样点，
            #   一个被挡就是 25–33% > VIS_MAX_BLOCKED=10%，**必然 FAIL**。
            #   实测：agent 站在目标 0.051 m 处被判 reached=False（00878 armchair）。
            if dxz[k] > success_dist and not line_of_sight(pf, p, T[k]):
                continue
            seen_xz = (float(T[k][0]), float(T[k][2]))
            if dxz[k] <= success_dist:
                found = True
            break
        return {"found": found, "seen_xz": seen_xz}

    return detector


def build_episodes(scene, instances, n_per_scene=40, seed=0, min_geodesic=3.0,
                   floor_band=1.2, min_instances_per_cat=1):
    """生成语义搜索 episode：随机起点 + 一个目标**类别**。

    只在**当前楼层**内取起点与目标（跨层搜索会被楼梯主导，首轮普查先排除）。
    """
    pf, grid = scene["pf"], scene["grid"]
    floor_y = scene.get("floor_height")
    rng = np.random.RandomState(seed)

    # 该层的可搜索实例，按类别归并
    by_cat = {}
    for o in S.searchable_instances(instances):
        c = np.asarray(o["center"], dtype=float)
        if floor_y is not None and abs(c[1] - floor_y) > floor_band:
            continue
        by_cat.setdefault(o["category"], []).append(c)
    by_cat = {k: np.asarray(v) for k, v in by_cat.items()
              if len(v) >= min_instances_per_cat}
    if not by_cat:
        return []

    # 起点候选：该层 free 栅格上的随机可通行点
    xs, zs = np.nonzero(grid.free)
    if len(xs) == 0:
        return []
    cats = sorted(by_cat)
    eps = []
    tries = 0
    while len(eps) < n_per_scene and tries < n_per_scene * 12:
        tries += 1
        k = rng.randint(len(xs))
        xz = grid.cell_to_world(xs[k], zs[k])
        start = pf.snap_point(np.array([xz[0], grid.height_at(xs[k], zs[k]), xz[1]],
                                       dtype=np.float32))
        if not pf.is_navigable(start):
            continue
        cat = cats[rng.randint(len(cats))]
        T = by_cat[cat]
        # 目标须与起点测地可达；取最近的那个实例算 oracle 距离
        best, best_i = np.inf, -1
        for i, t in enumerate(T):
            tp = pf.snap_point(np.asarray(t, dtype=np.float32))
            g, _ = pf.geodesic(start, tp)
            if np.isfinite(g) and g < best:
                best, best_i = g, i
        if best_i < 0 or best < min_geodesic:
            continue
        eps.append({
            "scene": scene["name"], "category": cat,
            "start": [float(v) for v in start],
            "targets": [[float(v) for v in pf.snap_point(np.asarray(t, dtype=np.float32))]
                        for t in T],
            "nearest_target": [float(v) for v in
                               pf.snap_point(np.asarray(T[best_i], dtype=np.float32))],
            "oracle_geodesic_m": float(best),
            "n_instances_of_cat": int(len(T)),
        })
    return eps


def make_semantic_sensor(pf, instances, target_category,
                         detect_range=SEMANTIC_RANGE):
    """D8：执行体的**非目标**语义观测通道 → [(功能组, (x,z))]。

    纪律三条（少一条 D8 就白做）：
      ① **排除目标类别** —— 目标只能走 detector。否则语义通道就成了目标位置的旁路，
         "找到"会退化成"传感器直接告诉我目标在哪"。
      ② 与 detector 同样的量程 + 视线遮挡，不给额外的观测特权。
      ③ 只报**功能组**不报具体实例 id，避免把标注粒度当成感知能力。
    """
    from .semantic_prior import group_of
    pool = []
    for o in instances or []:
        cat = o.get("category", "")
        if cat == target_category:
            continue                     # ① 目标不进这个通道
        g = group_of(cat)
        if g is None:
            continue
        c = o.get("center")
        if c is None:
            continue
        pool.append((g, np.asarray(c, dtype=float)))

    def sensor(pos):
        p = np.asarray(pos, dtype=float)
        out = []
        for g, c in pool:
            if np.hypot(c[0] - p[0], c[2] - p[2]) > detect_range:
                continue
            if not line_of_sight(pf, p, c):      # ② 同样被墙挡
                continue
            out.append((g, (float(c[0]), float(c[2]))))
        return out

    return sensor


def run_episode(scene, ep, body_kw=None, instances=None, affinity=None,
                semantic_alpha=None, semantic_aggregation="max",
                semantic_gate_m=0.50):
    """跑一条语义搜索 episode，并算出决策级 regret。"""
    pf = scene["pf"]
    kw = dict(task="objectnav", selection="nearest_to_agent")
    kw.update(body_kw or {})

    sem_sensor = None
    if kw.get("selection") in ("semantic", "semantic_v3"):
        # D8/D10：装配语义 π（v2 或 v3）。scorer 只吃"冻结的先验 + 执行体自己的观测"。
        from .semantic_policy import SemanticScorer, SemanticScorerV3
        if affinity is None:
            raise ValueError("selection='%s' 需要已冻结的 affinity 先验"
                             % kw.get("selection"))
        ScorerCls = (SemanticScorerV3 if kw.get("selection") == "semantic_v3"
                     else SemanticScorer)
        scorer_kw = {}
        if semantic_alpha is not None:
            scorer_kw["alpha"] = semantic_alpha
        if kw.get("selection") == "semantic_v3":
            scorer_kw["aggregation"] = semantic_aggregation
        kw["semantic_scorer"] = ScorerCls(affinity, ep["category"], **scorer_kw)
        kw["semantic_gate_m"] = semantic_gate_m
        sem_sensor = make_semantic_sensor(pf, instances, ep["category"])

    body = FrontierBody(pf, **kw)
    assert_executor_contract(body)

    targets = np.asarray(ep["targets"], dtype=float)
    det = make_detector(pf, targets)
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)

    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal,
                       detector=det, semantic_sensor=sem_sensor)
    dr = decision_regrets(res, pf, goal)
    out = score_episode(res, ep["oracle_geodesic_m"])
    out.update(summarize_regrets(dr))
    out["decision_regrets"] = dr
    out["category"] = ep["category"]
    out["scene"] = ep["scene"]
    out["n_instances_of_cat"] = ep["n_instances_of_cat"]
    out.pop("decisions", None)
    return out


def census(scenes, instances_by_scene, n_per_scene=40, seed=0, body_kw=None,
           verbose=True, affinity=None, semantic_alpha=None,
           semantic_aggregation="max", semantic_gate_m=0.25):
    """**描述性普查**——不设阈值、不判过关。

    只回答：真实房子里 frontier 选择失败长什么样、多常见、代价多大。
    旋钮词汇表应当从这份普查里长出来（D6 第③条），而不是人先猜一个再去验。
    """
    rows = []
    for sc in scenes:
        base = sc.get("base_scene", sc["name"].split("#")[0])
        inst = instances_by_scene.get(base, [])
        eps = build_episodes(sc, inst, n_per_scene=n_per_scene, seed=seed)
        n_ok = 0
        for ep in eps:
            try:
                r = run_episode(sc, ep, body_kw=body_kw, instances=inst,
                                affinity=affinity, semantic_alpha=semantic_alpha,
                                semantic_aggregation=semantic_aggregation,
                                semantic_gate_m=semantic_gate_m)
            except Exception as e:
                if verbose:
                    print("    [%s] episode failed: %s" % (sc["name"], e))
                continue
            rows.append(r)
            n_ok += 1
        if verbose:
            sub = [r for r in rows[-n_ok:]] if n_ok else []
            fr = np.mean([r["reached"] for r in sub]) if sub else float("nan")
            mr = np.nanmean([r["total_regret_m"] for r in sub]) if sub else float("nan")
            print("  [%-24s] episodes=%-3d 找到率=%.0f%%  总regret均值=%.1fm"
                  % (sc["name"], n_ok, 100 * fr, mr))
    return rows


# ===========================================================================
# 普查入口：python -m stage_a.semantic_task
# ===========================================================================
def _load_floors(root, n_scenes=None, cell=0.08, semantics="l2",
                 shard=None, n_shards=1, verbose=True, only_buildings=None):
    """semantics: l1=用 semantic.txt(官方标注) | l2=用渲染+检测(不需标注)

    `shard`/`n_shards`：按场景取模分片，供多进程并行普查（每片独立进程，互不共享状态）。
    L1 下自动只取带标注的场景——HM3D-Semantics v0.2 只标了 181/900 栋。
    """
    from . import hm3d_scenes as H
    from . import calibrate as CAL
    scenes, inst_by = [], {}
    listed = H.list_scenes(limit=n_scenes, annotated_only=(semantics == "l1"))
    if only_buildings:
        # D8 对比只在先验的留出建筑上跑（标定集绝不进来）
        listed = [t for t in listed if t[0] in only_buildings]
    if n_shards and n_shards > 1:
        listed = [t for i, t in enumerate(listed) if i % n_shards == int(shard or 0)]
    if verbose:
        print("场景数=%d (semantics=%s, shard=%s/%s)"
              % (len(listed), semantics, shard, n_shards))
    for name, path, kind in listed:
        sim, pf = H.open_scene(path, kind)
        # ⚠ 不能用 os.path.join(root, name)：官方目录结构下少了 train/ 或 val/ 这一段，
        #   会让 L1 在每个场景上抛 "no semantic.txt"。必须走 resolve_scene_dir。
        sd = H.resolve_scene_dir(name)
        if semantics == "l2":
            # 惰性 import：detect_semantics 会拉起 torch/ultralytics，L1 路线不该为它付代价
            # （也不该冒 numpy 被顶到 2.x 的险）。
            from . import detect_semantics as D
            try:
                inst_by[name] = D.to_instance_format(D.detect_scene(sd, None, None))
            except Exception as e:
                print("  [%s] 无 L2 检测缓存，跳过: %s" % (name, str(e)[:60]))
                continue
        else:
            try:
                inst_by[name] = S.load_or_extract(sd)
            except Exception as e:
                # 单个场景标注坏掉不该带走整片：记录并跳过。
                print("  [%s] 语义提取失败，跳过: %s" % (name, str(e)[:80]))
                continue
        for k, fl in enumerate(pf.floor_levels(min_area_m2=12.0)[:4]):
            try:
                scenes.append(CAL.analyze_scene(pf, "%s#f%d" % (name, k), cell=cell,
                                                floor_height=fl["height"],
                                                base_scene=name, verbose=False))
            except Exception as e:
                print("  [%s#f%d] ANALYZE FAILED: %s" % (name, k, e))
    return scenes, inst_by


def main():
    import argparse
    ap = argparse.ArgumentParser(description="语义搜索 · 决策级 regret 描述性普查（D6）")
    ap.add_argument("--n-per-scene", type=int, default=30)
    ap.add_argument("--n-scenes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selection", default="nearest_to_agent",
                    help="参考策略：nearest_to_agent(FBE) | info_gain | euclid_to_goal "
                         "| semantic(D8，需已冻结先验)")
    ap.add_argument("--semantic-alpha", type=float, default=None,
                    help="语义先验强度；0=退化为纯 FBE（消融用）")
    ap.add_argument("--semantic-aggregation", default="max", choices=["max", "soft"],
                    help="v3 聚合方式：max（默认，离散拉开候选）| soft（距离加权，已证伪）")
    ap.add_argument("--semantic-gate-m", type=float, default=0.50,
                    help="v3 几何门控阈值（米）；penalty > 此值时禁止语义改写 FBE；"
                         "τ=0.50 为三档对照中唯一双指标 CI 均不跨 0 的值")
    ap.add_argument("--holdout-only", action="store_true",
                    help="只跑先验的**留出建筑**（D8 对比必须用这个，否则标定集泄漏）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--semantics", default="l2", choices=["l1", "l2"])
    ap.add_argument("--shard", type=int, default=0, help="本进程处理的分片号 [0, n-shards)")
    ap.add_argument("--n-shards", type=int, default=1, help="分片总数（多进程并行普查）")
    ap.add_argument("--skip-existing", action="store_true",
                    help="产物已存在就直接返回（断点续跑：重启只补没跑完的分片）")
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")), "stage_a"))
    a = ap.parse_args()

    suffix = a.tag or ""
    if a.n_shards > 1:
        suffix += "_s%02dof%02d" % (a.shard, a.n_shards)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "census_semantic_regret%s.json" % suffix)
    if a.skip_existing and os.path.isfile(p):
        print("已存在，跳过: %s" % p)
        return []

    root = os.environ.get("HM3D_ROOT", ".")
    print("=== 语义搜索普查（描述性，不设阈值、不判过关）===")

    # D8：语义 π 需要**已冻结**的先验；且比较必须在**留出建筑**上做，
    # 否则先验见过的建筑会把优势灌水（C3 的 calibrate/apply 单向纪律）。
    affinity, holdout, affinity_sha256 = None, None, None
    if a.selection in ("semantic", "semantic_v3") or a.holdout_only:
        import hashlib
        from .semantic_policy import Affinity, DEFAULT_TABLE
        affinity = Affinity.load()
        with open(DEFAULT_TABLE, "rb") as fh:
            affinity_sha256 = hashlib.sha256(fh.read()).hexdigest()
        holdout = set(affinity.table.get("holdout_buildings") or [])
        print("先验: %d 栋标定 / %d region；留出建筑 %d 栋"
              % (affinity.table.get("n_buildings", -1),
                 affinity.table.get("n_regions", -1), len(holdout)))

    # 防呆（与分片无关）：--holdout-only 标注建筑太少。必须在 _load_floors 之前跑。
    # 2026-08-01 修复：旧版按分片算 min(2, ceil(100/32))=4，尾部几片只有 2-3 栋，
    # 断言把分片 25-31 全杀了 → 121 栋变 100 栋。现改为扫描全量标注建筑数，与分片无关。
    if a.holdout_only:
        from . import hm3d_scenes as H
        n_ann = len(H.list_scenes(annotated_only=True))
        if n_ann < 100:
            raise SystemExit(
                "[FAIL] 带官方语义标注的建筑只有 %d 栋（期望 >=100）。"
                "检查 HM3D_SPLIT（当前=%r，应为 'train,val'）。"
                % (n_ann, os.environ.get("HM3D_SPLIT")))

    scenes, inst_by = _load_floors(root, a.n_scenes, semantics=a.semantics,
                                   shard=a.shard, n_shards=a.n_shards,
                                   only_buildings=(holdout if a.holdout_only else None))
    print("楼层数=%d  来自 %d 栋" % (len(scenes), len(inst_by)))
    rows = census(scenes, inst_by, n_per_scene=a.n_per_scene, seed=a.seed,
                  body_kw={"selection": a.selection},
                  affinity=affinity, semantic_alpha=a.semantic_alpha,
                  semantic_aggregation=a.semantic_aggregation,
                  semantic_gate_m=a.semantic_gate_m)

    # meta 随产物走：合并/复算/审计时不必回头猜这批数是怎么来的。
    meta = {"semantics": a.semantics, "selection": a.selection,
            "semantic_alpha": a.semantic_alpha,
            "semantic_aggregation": (a.semantic_aggregation
                                     if a.selection == "semantic_v3" else None),
            "semantic_gate_m": (a.semantic_gate_m
                               if a.selection == "semantic_v3" else None),
            "holdout_only": bool(a.holdout_only),
            "policy_schema": 2,
            "executor_name": FrontierBody.name, "executor_version": FrontierBody.version,
            "semantic_range_m": SEMANTIC_RANGE,
            "semantic_prior_sha256": affinity_sha256,
            "n_per_scene": a.n_per_scene, "seed": a.seed,
            "shard": a.shard, "n_shards": a.n_shards,
            "hm3d_root": root, "hm3d_split": os.environ.get("HM3D_SPLIT", "val"),
            "n_scenes_loaded": len(inst_by), "n_floors": len(scenes)}
    with open(p, "w") as fh:
        json.dump({"n": len(rows), "meta": meta, "rows": rows},
                  fh, ensure_ascii=False, default=str)
    print("saved: %s  (n=%d)" % (p, len(rows)))
    return rows


if __name__ == "__main__":
    main()
