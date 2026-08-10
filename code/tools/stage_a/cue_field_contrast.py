#!/usr/bin/env python3
"""语义提示旋钮的**处理强度闸门**：静态、处理前、策略无关。

# 为什么需要它（卡 16 PART 0）

卡 14B 的 T3b 得到全 null，但那不是科学结论，是**旋钮做坏了**：

  * 提示物 **100.0%** 取的是"目标自己那一组"（先验对角最高，1.39–4.00）；
  * 而 `Affinity.score` 对 frontier 邻域内**已观测组取 max**（`semantic_policy.py:136-141`）；
  * ⇒ 只要同组物体**已经在 5 m 球里**，再加一个 **max 不变、干预等于没做**。
  * 实测：通道只被推动 0.61pp（C 3.68% → B 4.29%），行为效应自然测不出来。

**结构性根因**：插墙旋钮有处理强度闸门（绕行比 ≥1.2、命中率 88.9%、搜不到就丢弃该
episode）；提示旋钮**一个都没有**。本模块补上这个闸门。

# 闸门必须满足的三条（否则会引入选择偏倚）

  1. **处理前**：只看世界（`objects[]` + 栅格），**不看任何 rollout 结果**。
     ⚠ 用 `n_semantic_changed_decisions` 之类的臂内产出做筛选是**治疗后条件化**，
     会直接污染 B−C —— 这是 §26.3 已经踩过的坑，不许重犯。
  2. **策略无关**：FBE 臂与语义臂看到的是同一批被接受的 episode。
  3. **两臂对称**：C 与 B 用同一组位置 P，只换类别；闸门比的是同一批采样位置上的
     `score_B − score_C`。

# 与运行期的关系（诚实边界）

本模块算的是**静态上界**：它忽略视线遮挡（`make_generated_world_sensor` 会做 LOS），
也不知道执行体实际会走到哪些位置。所以 `frac_improved` 是"这次干预**最多**能推动多少
决策"的上界，**不是**对效应量的预测。它只用来**拒绝那些连上界都接近 0 的 episode**。

用法：

    python -m tools.stage_a.cue_field_contrast --selftest     # 合成自测，秒级

退出码 0 = 通过；2 = 自测失败。
"""

from __future__ import annotations

import argparse

import numpy as np

from .semantic_prior import FUNCTIONAL_GROUPS, group_of
from .semantic_policy import Affinity, NEIGHBORHOOD_M


def observed_groups(objects, p_xz, radius_m, exclude_category=None):
    """`p` 半径内出现过的功能组集合（与运行期传感器同口径，但**不做视线判定**）。

    `exclude_category` 必须传目标类别 —— `make_generated_world_sensor` 会排除与目标
    同类别的物体（纪律 ①，防目标位置旁路）。闸门若不排同一批，算出来的强度是假的。
    """
    gs = set()
    r2 = float(radius_m) ** 2
    for o in objects:
        cat = o.get("category")
        if exclude_category is not None and cat == exclude_category:
            continue
        g = group_of(cat)
        if g is None:
            continue
        xz = o.get("center_xz")
        if xz is None:
            continue
        if (float(xz[0]) - p_xz[0]) ** 2 + (float(xz[1]) - p_xz[1]) ** 2 <= r2:
            gs.add(g)
    return gs


def field_score(aff, target_group, objects, p_xz, radius_m, exclude_category=None):
    """某个位置上的语义乘子基底（= `Affinity.score`，max 聚合）。"""
    return float(aff.score(target_group,
                           observed_groups(objects, p_xz, radius_m, exclude_category)))


def group_present(objects, p_xz, group, radius_m, exclude_category=None):
    """`p` 半径内是否已经有该组的成员 —— **饱和判定**，用于选放置点。"""
    return group in observed_groups(objects, p_xz, radius_m, exclude_category)


def sample_positions(free, origin, cell, n, rng):
    """在可走格里均匀采 n 个世界坐标 (x, z)。"""
    idx = np.argwhere(free)
    if len(idx) == 0:
        return np.zeros((0, 2), dtype=float)
    k = idx[rng.randint(0, len(idx), size=min(n, len(idx)))]
    return np.stack([origin[0] + k[:, 0] * cell, origin[1] + k[:, 1] * cell], axis=1)


def contrast(aff, target_group, objects_c, objects_b, positions, radius_m,
             exclude_category=None, eps=1e-9):
    """B 臂相对 C 臂，在采样位置上把语义场推高了多少。

    返回 `frac_improved`（严格变高的位置占比）、`mean_delta`、`max_delta`。
    **`frac_improved` 就是闸门量**。
    """
    if len(positions) == 0:
        return {"frac_improved": 0.0, "mean_delta": 0.0, "max_delta": 0.0,
                "n_positions": 0}
    sc = np.array([field_score(aff, target_group, objects_c, p, radius_m, exclude_category)
                   for p in positions], dtype=float)
    sb = np.array([field_score(aff, target_group, objects_b, p, radius_m, exclude_category)
                   for p in positions], dtype=float)
    d = sb - sc
    return {"frac_improved": float((d > eps).mean()),
            "mean_delta": float(d.mean()),
            "max_delta": float(d.max()),
            "n_positions": int(len(positions))}


def pick_unsaturated_positions(ex, target_xz, group, k, lo_m, hi_m, rng,
                               radius_m=NEIGHBORHOOD_M, exclude_category=None,
                               tries=400):
    """在目标周围 [lo, hi] m 内挑 k 个**该组尚未出现**的可走位置，且尽量分散。

    这是 v1 缺的那一步：v1 只按距离挑位置，于是提示物经常落在"同组物体已经在场"
    的地方 ⇒ max 不变 ⇒ 干预空转。
    """
    free, o, c = ex["free"], ex["origin"], ex["cell"]
    idx = np.argwhere(free)
    if len(idx) == 0:
        return []
    w = np.stack([o[0] + idx[:, 0] * c, o[1] + idx[:, 1] * c], axis=1)
    d = np.hypot(w[:, 0] - target_xz[0], w[:, 1] - target_xz[1])
    cand = w[(d >= lo_m) & (d <= hi_m)]
    if len(cand) == 0:
        return []
    order = rng.permutation(len(cand))[:tries]
    fresh = [tuple(map(float, cand[i])) for i in order
             if not group_present(ex["objects"], cand[i], group, radius_m,
                                  exclude_category)]
    if not fresh:
        return []
    picks = [fresh[0]]
    for _ in range(k - 1):                       # 贪心最远点，尽量铺开
        if len(picks) >= len(fresh):
            break
        arr = np.asarray(fresh, dtype=float)
        dd = np.min([np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1]) for p in picks],
                    axis=0)
        picks.append(fresh[int(np.argmax(dd))])
    return picks[:k]


# ---------------------------------------------------------------------------
def _obj(cat, x, z):
    return {"category": cat, "center_xz": (float(x), float(z)), "id": cat}


def selftest():
    """三个场景，第二个就是卡 14B 里让 T3b 空转的那个。"""
    aff = Affinity.load()
    ok = True
    R = NEIGHBORHOOD_M
    tg = "bathroom"                       # 目标组
    hi_cat = None
    for m in sorted(FUNCTIONAL_GROUPS[tg]):
        if group_of(m) == tg:
            hi_cat = m
            break
    neu_g = min((g for g in FUNCTIONAL_GROUPS if g != tg),
                key=lambda g: abs(aff.lift_of(tg, g) - 1.0))
    neu_cat = next(m for m in sorted(FUNCTIONAL_GROUPS[neu_g]) if group_of(m) == neu_g)
    lift_hi, lift_neu = aff.lift_of(tg, tg), aff.lift_of(tg, neu_g)
    print("目标组 %s ｜ 高 lift 提示 %r(%.2f) ｜ 中性提示 %r(%.2f) ｜ 半径 %.1f m"
          % (tg, hi_cat, lift_hi, neu_cat, lift_neu, R))

    P = [(0.0, 0.0)]                      # 只在一个采样点上看
    base = [_obj("sofa", 20.0, 20.0)]     # 远处一件无关物体

    # ① 空场 + 高 lift 提示 ⇒ 分数应从 1.0 抬到 lift_hi
    c1 = contrast(aff, tg, base, base + [_obj(hi_cat, 1.0, 0.0)], P, R)
    # ② 同组物体**已经在场** + 再加一件同组 ⇒ max 不变，delta 必须是 0
    sat = base + [_obj(hi_cat, -1.0, 0.0)]
    c2 = contrast(aff, tg, sat, sat + [_obj(hi_cat, 1.0, 0.0)], P, R)
    # ③ 中性提示 ⇒ 抬升很小
    c3 = contrast(aff, tg, base, base + [_obj(neu_cat, 1.0, 0.0)], P, R)
    # ④ 提示放在半径之外 ⇒ 完全无效
    c4 = contrast(aff, tg, base, base + [_obj(hi_cat, R + 2.0, 0.0)], P, R)
    # ⑤ 饱和判定本身
    s_yes = group_present(sat, (0.0, 0.0), tg, R)
    s_no = group_present(base, (0.0, 0.0), tg, R)

    checks = [
        ("空场 + 高lift ⇒ 抬升 = lift_hi−1",
         abs(c1["mean_delta"] - (lift_hi - 1.0)) < 1e-9, round(c1["mean_delta"], 4)),
        ("空场 + 高lift ⇒ frac_improved = 1", c1["frac_improved"] == 1.0,
         c1["frac_improved"]),
        ("★ 同组已在场 + 再加同组 ⇒ 抬升恰好 0（= T3b 空转的根因）",
         c2["mean_delta"] == 0.0 and c2["frac_improved"] == 0.0,
         (c2["mean_delta"], c2["frac_improved"])),
        ("中性提示抬升远小于高lift", 0.0 < c3["mean_delta"] < 0.5 * (lift_hi - 1.0),
         round(c3["mean_delta"], 4)),
        ("提示在半径外 ⇒ 抬升 0", c4["mean_delta"] == 0.0, c4["mean_delta"]),
        ("饱和判定：同组在场=True / 不在场=False", s_yes and not s_no, (s_yes, s_no)),
    ]

    # ⑥ pick_unsaturated_positions 真的避开饱和区
    rng = np.random.RandomState(0)
    free = np.ones((200, 200), dtype=bool)
    ex = {"free": free, "origin": (0.0, 0.0), "cell": 0.05,
          "objects": [_obj(hi_cat, 2.0, 2.0)]}          # 饱和源在 (2,2)
    pos = pick_unsaturated_positions(ex, (5.0, 5.0), tg, 3, 1.0, 4.0, rng,
                                     radius_m=R)
    far_enough = bool(pos) and all(
        np.hypot(p[0] - 2.0, p[1] - 2.0) > R - 1e-9 for p in pos)
    checks.append(("挑位置会避开已饱和区域", far_enough,
                   [(round(p[0], 2), round(p[1], 2)) for p in pos]))

    for lab, good, got in checks:
        print("[%s] %-46s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    ap.error("目前只提供 --selftest；本模块供 knob_semantic_cue 调用")


if __name__ == "__main__":
    raise SystemExit(main())
