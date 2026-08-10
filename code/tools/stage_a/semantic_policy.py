#!/usr/bin/env python3
# stage_a/semantic_policy.py — D8：给 π 一个**真的会用语义**的选择规则
#
# 为什么需要它（D8，PI 2026-07-30 拍板"替换为一个会语义的 π"）：
#   冻结执行体的 `_choose` 在 objectnav 下**只用路径距离**（FBE）。
#   EXP-042 §26.5 由此判定：任何"语义机制"对这个 π **只能是几何的代理**，
#   原理上不可能是因果的。所以在换掉 π 之前，重跑签名分析没有意义。
#
# 这里提供的是"语义 → frontier 选择"的那一环：
#   机器人一路上**看见**了什么（非目标物体），据此判断"目标更可能在哪个方向"。
#   例：找床时看见衣柜/床头柜 → 那边像卧室，加分；看见马桶/洗手池 → 像卫生间，减分。
#
# ---------------------------------------------------------------------------
# 方法纪律（C3：real → calibrate → freeze → apply，单向不可逆）
# ---------------------------------------------------------------------------
#   * 先验**只从标定建筑**估计，**冻结**成 JSON，再用到**留出建筑**上。
#     标定与留出**不得共享建筑**（同栋不同层不是独立样本）。
#   * 先验用的是 HM3D `semantic.txt` 的 **region**（房间）共现，
#     **不碰任何执行结果 / regret / oracle 距离** —— 它只知道"什么和什么摆在一屋"，
#     不知道"机器人在哪失败了"。否则就成了拿答案定义问题。
#   * 运行期这张表是**确定性冻结代码**，零 Agent 参与（idea.md §2·C1）。

from __future__ import print_function

import os
import json
import glob

import numpy as np

from .semantic_prior import FUNCTIONAL_GROUPS, group_of

DEFAULT_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "semantic_affinity.json")

# frontier 邻域半径：多远之内看见的物体算"属于这个方向"。
# 与语义量程同量级——frontier 落在已知地图的边界上，通常离已观测物体不近；
# 半径太小会让绝大多数 frontier 拿不到任何语义证据（见 semantic_task.SEMANTIC_RANGE 注释）。
NEIGHBORHOOD_M = 5.0
# 先验强度。0 = 退化成纯 FBE（可用于消融）
DEFAULT_ALPHA = 1.0
# lift 的裁剪范围，防止稀有共现把分数打飞
LIFT_CLIP = (0.25, 4.0)


# ---------------------------------------------------------------------------
# 标定：从 HM3D region 共现估 lift
# ---------------------------------------------------------------------------
def _groups_by_region(instances):
    """instance 列表 → {region_id: set(功能组)}。"""
    reg = {}
    for o in instances:
        g = group_of(o.get("category", ""))
        if g is None:
            continue
        reg.setdefault(o.get("region"), set()).add(g)
    return reg


def build_affinity(scene_dirs, verbose=True):
    """标定建筑 → lift 表。

    lift(T|O) = P(T 在这间房 | O 在这间房) / P(T 在这间房)
      > 1 : 看见 O 提示 T 就在附近（同一功能区）
      < 1 : 看见 O 反而说明这儿不是 T 该在的地方
    """
    from . import semantic_scene as S

    groups = sorted(FUNCTIONAL_GROUPS)
    n_reg = 0
    cnt = {g: 0.0 for g in groups}
    joint = {(a, b): 0.0 for a in groups for b in groups}

    for sd in scene_dirs:
        try:
            inst = S.load_or_extract(sd)
        except Exception as e:
            if verbose:
                print("  [%s] 跳过: %s" % (os.path.basename(sd), str(e)[:60]))
            continue
        for _, gs in _groups_by_region(inst).items():
            n_reg += 1
            for g in gs:
                cnt[g] += 1.0
            for a in gs:
                for b in gs:
                    joint[(a, b)] += 1.0

    if n_reg == 0:
        raise RuntimeError("没有任何 region，标定失败")

    p = {g: cnt[g] / n_reg for g in groups}
    lift = {}
    for o in groups:
        for t in groups:
            # P(T|O) = joint / count(O)
            if cnt[o] < 5 or p[t] <= 0:
                continue                      # 样本太少不估，留给默认 1.0
            p_t_given_o = joint[(o, t)] / cnt[o]
            lift["%s|%s" % (t, o)] = float(np.clip(p_t_given_o / p[t],
                                                   LIFT_CLIP[0], LIFT_CLIP[1]))
    table = {"n_regions": n_reg, "n_buildings": len(scene_dirs),
             "p_group": p, "lift": lift,
             "neighborhood_m": NEIGHBORHOOD_M,
             "note": "lift(T|O)=P(T in region|O in region)/P(T in region); "
                     "built from HM3D semantic.txt regions only — no execution data"}
    if verbose:
        print("标定完成: %d 栋 / %d 个 region" % (len(scene_dirs), n_reg))
    return table


class Affinity(object):
    """冻结后的先验。只读，运行期确定性。"""

    def __init__(self, table):
        self.table = table
        self.lift = table.get("lift", {})
        self.neighborhood_m = float(table.get("neighborhood_m", NEIGHBORHOOD_M))

    @classmethod
    def load(cls, path=DEFAULT_TABLE):
        with open(path, "r") as fh:
            return cls(json.load(fh))

    def save(self, path=DEFAULT_TABLE):
        d = os.path.dirname(path)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with open(path, "w") as fh:
            json.dump(self.table, fh, ensure_ascii=False, indent=1)
        return path

    def lift_of(self, target_group, observed_group):
        return float(self.lift.get("%s|%s" % (target_group, observed_group), 1.0))

    def score(self, target_group, observed_groups):
        """一组观测 → 单个 lift。取最大值：一件强提示物就够（"看见马桶就是卫生间"）。"""
        if not target_group or not observed_groups:
            return 1.0
        vals = [self.lift_of(target_group, g) for g in observed_groups]
        return float(max(vals)) if vals else 1.0


# ---------------------------------------------------------------------------
# 运行期：给 FrontierBody 用的打分器
# ---------------------------------------------------------------------------
class SemanticScorer(object):
    """把"已看见的物体"变成 frontier 的语义打分。

    `FrontierBody(selection="semantic", semantic_scorer=...)` 会调用它。
    **它只看执行体自己观测到的东西**，不碰 oracle、不碰目标坐标。
    """

    def __init__(self, affinity, target_category, alpha=DEFAULT_ALPHA,
                 neighborhood_m=None):
        self.aff = affinity
        self.target_group = group_of(target_category or "")
        self.alpha = float(alpha)
        self.radius = float(neighborhood_m or affinity.neighborhood_m)

    def frontier_multiplier(self, frontier_xz, seen_objects):
        """返回 (multiplier, 调试信息)。multiplier < 1 = 该方向更值得去。

        seen_objects: [(group, (x,z))]，执行体一路观测累计。
        """
        if self.target_group is None or not seen_objects:
            return 1.0, {}
        fx, fz = float(frontier_xz[0]), float(frontier_xz[1])
        near = []
        for g, xz in seen_objects:
            if (xz[0] - fx) ** 2 + (xz[1] - fz) ** 2 <= self.radius ** 2:
                near.append(g)
        if not near:
            return 1.0, {}
        lift = self.aff.score(self.target_group, set(near))
        # cost / lift^alpha —— lift 高 ⇒ 有效代价降低 ⇒ 更容易被选中
        mult = float(lift ** (-self.alpha))
        return mult, {"n_near": len(near), "groups": sorted(set(near)),
                      "lift": lift}


# ---------------------------------------------------------------------------
# v3 运行期打分器（D9/D10 结案：升级 scorer）
# ---------------------------------------------------------------------------
class SemanticScorerV3(object):
    """v3：修复 v2 的三处机制缺陷。

    与 v2 (SemanticScorer) 的区别：
      ④ 打掉齐次性：max 聚合（默认，离散 lift 天然拉开候选）。
         soft（距离加权）作为消融保留——2026-07-31 实测证明它反而使齐次性上升
         （58.5%→67.0%），因为平滑化就是同质化。
    """

    def __init__(self, affinity, target_category, alpha=DEFAULT_ALPHA,
                 neighborhood_m=None, aggregation="max"):
        self.aff = affinity
        self.target_group = group_of(target_category or "")
        self.alpha = float(alpha)
        self.radius = float(neighborhood_m or affinity.neighborhood_m)
        self.aggregation = str(aggregation)   # "max"（默认）| "soft"

    def frontier_multiplier(self, frontier_xz, seen_objects):
        """返回 (multiplier, 调试信息)。

        aggregation="max": 对 5 m 球内物体取 max lift（同 v2，离散拉开候选）。
        aggregation="soft": 距离加权软聚合（2026-07-31 实测证伪——平滑化即同质化）。
        """
        if self.target_group is None or not seen_objects:
            return 1.0, {}
        fx, fz = float(frontier_xz[0]), float(frontier_xz[1])
        near_groups = []
        near_lifts = []
        for g, xz in seen_objects:
            d2 = (xz[0] - fx) ** 2 + (xz[1] - fz) ** 2
            if d2 > self.radius ** 2:
                continue
            lift = self.aff.lift_of(self.target_group, g)
            near_groups.append(g)
            near_lifts.append((lift, float(d2 ** 0.5)))

        if not near_groups:
            return 1.0, {}

        if self.aggregation == "soft":
            # 距离加权软聚合（消融保留：2026-07-31 实测反而更同质）
            total_w, weighted_lift = 0.0, 0.0
            for lift, d in near_lifts:
                w = 1.0 / (1.0 + d)
                total_w += w
                weighted_lift += lift * w
            lift = float(np.clip(weighted_lift / total_w,
                                 LIFT_CLIP[0], LIFT_CLIP[1]))
        else:
            # max 聚合（默认）：离散 lift 跳变天然把不同 frontier 拉开
            lift = float(np.clip(max(l for l, _ in near_lifts),
                                 LIFT_CLIP[0], LIFT_CLIP[1]))
        mult = float(lift ** (-self.alpha))
        return mult, {"n_near": len(near_groups),
                      "groups": sorted(set(near_groups)),
                      "lift": lift, "aggregation": self.aggregation}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="标定/冻结语义先验（D8）")
    ap.add_argument("--calib-scenes", type=int, default=60,
                    help="用多少栋带标注建筑做标定（其余留作留出集）")
    ap.add_argument("--out", default=DEFAULT_TABLE)
    ap.add_argument("--show", action="store_true", help="打印已冻结的表")
    a = ap.parse_args()

    if a.show:
        aff = Affinity.load(a.out)
        gs = sorted(FUNCTIONAL_GROUPS)
        print("先验来源: %d 栋 / %d region" % (aff.table.get("n_buildings", -1),
                                              aff.table.get("n_regions", -1)))
        print("\nlift(目标T | 看见O)   行=T, 列=O")
        print("%-12s" % "", "".join("%9s" % g[:8] for g in gs))
        for t in gs:
            print("%-12s" % t[:12],
                  "".join("%9.2f" % aff.lift_of(t, o) for o in gs))
        return 0

    from . import hm3d_scenes as H
    listed = H.list_scenes(annotated_only=True)
    dirs = [H.resolve_scene_dir(n) for n, _, _ in listed]
    # 前 N 栋标定，其余留出 —— 划分按名字排序**固定**，可复算
    calib = dirs[:a.calib_scenes]
    print("标定集 %d 栋，留出 %d 栋（**留出集绝不参与标定**）"
          % (len(calib), len(dirs) - len(calib)))
    table = build_affinity(calib)
    table["calib_buildings"] = [os.path.basename(d) for d in calib]
    table["holdout_buildings"] = [os.path.basename(d) for d in dirs[a.calib_scenes:]]
    p = Affinity(table).save(a.out)
    print("frozen: %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
