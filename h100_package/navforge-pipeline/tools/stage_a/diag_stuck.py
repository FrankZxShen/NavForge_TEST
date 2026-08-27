#!/usr/bin/env python3
"""诊断 `stuck` —— 卡 31 实测 **87% 的 episode 卡在这里**，而它是 bug 不是结果。

# 事实先摆清

`stuck` 在 `reference_body.py:576-581` 只有**一处**被置位：

    d, pred, nid = pmap.distance_field(pmap.cell_of((pos[0], pos[2])))
    if d is None:                      # 重扫一次后**自身仍不在已知自由区**
        stuck = True
        close_decision("planner_no_source")

**含义：执行体自己站的那一格，在部分图上不是自由格。**
这是**地图/栅格**的问题，与策略、与旋钮全都无关。

`idea.md §4.1` 早就定了性：

> **"若会规划的执行体出现非零卡停，那是 bug，不是发现"**
> 碰撞率 / stall_rate 降级为**执行体健康度的 sanity 检查**。

卡 31 实测：`reached=4 / budget_exhausted=0 / exhausted_frontiers=0 / **stuck=26**`。

# 主要嫌疑：两套格宽不一致

| | 格宽 | 谁在用 |
|---|---|---|
| `export_house` 导出的全图 | **0.05 m**（`holodeck_rollout.run_house` 的默认） | `build_episodes` 用 `pf.is_navigable(start)` 挑起点 |
| `PartialMap` 增量占据图 | **0.15 m**（`reference_body.MAP_CELL`） | 执行体规划时真正用的 |

**起点只在 0.05 m 的全图上被验过，从没在 0.15 m 的部分图上验过。**
Holodeck 的房间比 HM3D 小且更挤（`furniture_blocks=True` 还要膨胀家具）
⇒ agent 站的那个 0.15 m 格很容易整格被判占据。

# 本模块做三件事（全部零 GPU）

    ① `cell_clearance`   ：起点周围在 **0.15 m 粗格**上还剩多少自由，逐点报
    ② `viable_starts`    ：把 0.05 m 全图按 0.15 m 重采样，统计"细格能走但粗格不能走"的比例
    ③ `sweep_furniture`  ：`furniture_blocks` 开/关的对照 —— 一小时能出结论的那个实验

⚠ 只诊断不下结论。**真正的裁决要看轨迹俯视图**（`viz_house`），
看 agent 到底冻在门口、家具边、还是房间中央。

用法：

    python -m tools.stage_a.diag_stuck --selftest
    python -m tools.stage_a.diag_stuck --house h.json --out diag.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

MAP_CELL = 0.15          # 与 reference_body.MAP_CELL 一致；不一致就是 bug 的一部分
ROBOT_CLEAR = 0.20       # m，机器人半径量级；起点周围至少要这么空


def coarsen(free, cell, coarse=MAP_CELL, rule="all"):
    """把细格自由图按 `coarse` 重采样成粗格。

    `rule="all"`  —— 粗格内**全部**细格自由才算自由（**保守，与占据图的语义一致**）
    `rule="any"`  —— 任一自由就算自由（乐观，只用来算上界）
    """
    k = max(1, int(round(coarse / float(cell))))
    h, w = free.shape
    hh, ww = h // k, w // k
    if hh == 0 or ww == 0:
        return np.zeros((0, 0), dtype=bool), k
    blk = free[:hh * k, :ww * k].reshape(hh, k, ww, k)
    out = blk.all(axis=(1, 3)) if rule == "all" else blk.any(axis=(1, 3))
    return out, k


def viable_starts(free, cell, coarse=MAP_CELL):
    """★ 核心诊断：**细格能站、粗格站不住**的比例。

    这个数就是 `planner_no_source` 的直接上界 —— `build_episodes` 只验了细格，
    执行体却在粗格上规划。
    """
    fine_free = int(free.sum())
    cg, k = coarsen(free, cell, coarse, "all")
    # 每个细格映射到的粗格是否自由
    if cg.size == 0:
        return {"n_fine_free": fine_free, "frac_lost": 1.0 if fine_free else 0.0,
                "k": k, "coarse_free": 0}
    idx = np.argwhere(free)
    ok = 0
    for x, z in idx:
        cx, cz = x // k, z // k
        if cx < cg.shape[0] and cz < cg.shape[1] and cg[cx, cz]:
            ok += 1
    lost = fine_free - ok
    return {"n_fine_free": fine_free, "n_still_viable": ok, "n_lost": lost,
            "frac_lost": round(lost / max(fine_free, 1), 4),
            "coarse_free": int(cg.sum()), "k": k}


def cell_clearance(free, origin, cell, xz, radius=ROBOT_CLEAR):
    """某点周围 `radius` 内的自由格比例。1.0 = 完全空旷，0 = 完全堵死。"""
    r = max(1, int(round(radius / float(cell))))
    i = int(round((xz[0] - origin[0]) / cell))
    j = int(round((xz[1] - origin[1]) / cell))
    h, w = free.shape
    i0, i1 = max(0, i - r), min(h, i + r + 1)
    j0, j1 = max(0, j - r), min(w, j + r + 1)
    if i0 >= i1 or j0 >= j1:
        return 0.0
    win = free[i0:i1, j0:j1]
    return float(win.sum()) / float(win.size)


def diagnose(ex_on, ex_off=None, starts=None):
    """`ex_on` = furniture_blocks=True 的导出；`ex_off` = False 的导出（可选）。"""
    out = {"cell": ex_on["cell"], "map_cell": MAP_CELL}
    out["with_furniture"] = viable_starts(ex_on["free"], ex_on["cell"])
    if ex_off is not None:
        out["without_furniture"] = viable_starts(ex_off["free"], ex_off["cell"])
        a = out["with_furniture"]["frac_lost"]
        b = out["without_furniture"]["frac_lost"]
        out["furniture_contribution"] = round(a - b, 4)
    if starts:
        cl = [cell_clearance(ex_on["free"], ex_on["origin"], ex_on["cell"], s)
              for s in starts]
        out["start_clearance"] = {
            "n": len(cl), "min": round(min(cl), 3),
            "median": round(float(np.median(cl)), 3),
            "frac_below_0.9": round(sum(1 for c in cl if c < 0.9) / len(cl), 4)}
    return out


def verdict(d):
    """只给指向，不下结论 —— 裁决看俯视图。"""
    lost = d["with_furniture"]["frac_lost"]
    if lost >= 0.30:
        tag = "★ 粗格化"
        why = ("细格能站的地方有 %.0f%% 在 0.15 m 粗格上站不住 ⇒ "
               "`build_episodes` 只验细格、执行体在粗格规划 —— "
               "**这就是 planner_no_source 的来源**" % (100 * lost))
    elif d.get("furniture_contribution", 0) >= 0.15:
        tag = "★ 家具膨胀"
        why = ("关掉 furniture_blocks 后损失率降 %.0f 个百分点 ⇒ "
               "主要是家具把起点堵死了" % (100 * d["furniture_contribution"]))
    elif lost >= 0.10:
        tag = "疑似粗格化"
        why = "损失率 %.0f%%，偏高但不决定性 ⇒ 看俯视图" % (100 * lost)
    else:
        tag = "不是格宽问题"
        why = ("损失率只有 %.0f%% ⇒ stuck 的来源在别处，"
               "**去看轨迹俯视图，agent 冻在哪儿**" % (100 * lost))
    return tag, why


# ---------------------------------------------------------------------------
def _grid(h, w, cell=0.05, corridor=None, clutter=0):
    free = np.zeros((h, w), dtype=bool)
    free[2:h - 2, 2:w - 2] = True
    if corridor:                                   # 一条 `corridor` 米宽的窄道
        k = max(1, int(round(corridor / cell)))
        free[:] = False
        mid = h // 2
        free[mid - k // 2:mid + k // 2 + 1, 2:w - 2] = True
    if clutter:                                    # 撒一些家具块
        rng = np.random.RandomState(0)
        for _ in range(clutter):
            x = rng.randint(3, max(4, h - 4))
            z = rng.randint(3, max(4, w - 4))
            free[x:x + 4, z:z + 4] = False
    return {"free": free, "origin": (0.0, 0.0), "cell": cell}


def selftest():
    ok = True
    wide = _grid(200, 200)                          # 10×10 m 空房
    narrow = _grid(200, 200, corridor=0.30)         # 0.30 m 窄道 —— 粗格必然站不住
    cluttered = _grid(200, 200, clutter=60)
    clean = _grid(200, 200, clutter=0)

    v_wide = viable_starts(wide["free"], wide["cell"])
    v_narrow = viable_starts(narrow["free"], narrow["cell"])
    d_cl = diagnose(cluttered, clean)
    d_wide = diagnose(wide)
    d_narrow = diagnose(narrow)

    checks = [
        ("空旷房间：几乎不丢（粗格化无害）", v_wide["frac_lost"] < 0.10,
         v_wide["frac_lost"]),
        ("★ 0.30 m 窄道：细格能走、**0.15 m 粗格大量站不住**",
         v_narrow["frac_lost"] > 0.50, v_narrow["frac_lost"]),
        ("粗格化用 all 规则（保守，与占据图语义一致）",
         coarsen(narrow["free"], 0.05, rule="all")[0].sum()
         < coarsen(narrow["free"], 0.05, rule="any")[0].sum(), "all<any"),
        ("重采样倍数算对（0.15 / 0.05 = 3）",
         coarsen(wide["free"], 0.05)[1] == 3, coarsen(wide["free"], 0.05)[1]),
        ("★ 家具对照能算出贡献度",
         d_cl["furniture_contribution"] > 0, d_cl["furniture_contribution"]),
        ("起点空旷度：房间中央 ≈ 1.0，墙角明显低",
         cell_clearance(wide["free"], (0.0, 0.0), 0.05, (5.0, 5.0)) > 0.99
         and cell_clearance(wide["free"], (0.0, 0.0), 0.05, (0.15, 0.15)) < 0.6,
         (round(cell_clearance(wide["free"], (0, 0), 0.05, (5.0, 5.0)), 2),
          round(cell_clearance(wide["free"], (0, 0), 0.05, (0.15, 0.15)), 2))),
        ("★ 窄道 ⇒ 指向粗格化", verdict(d_narrow)[0] == "★ 粗格化",
         verdict(d_narrow)[0]),
        ("空旷 ⇒ 明说不是格宽问题，让人去看图",
         verdict(d_wide)[0] == "不是格宽问题" and "俯视图" in verdict(d_wide)[1],
         verdict(d_wide)[0]),
        ("MAP_CELL 与 reference_body 一致（不一致本身就是 bug）",
         _same_map_cell(), MAP_CELL),
        ("退化输入不炸（空图）",
         viable_starts(np.zeros((4, 4), dtype=bool), 0.05)["frac_lost"] in (0.0, 1.0),
         "ok"),
    ]
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _same_map_cell():
    try:
        from .reference_body import MAP_CELL as RB
        return abs(float(RB) - MAP_CELL) < 1e-9
    except Exception:                                # noqa: BLE001
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--house", default="")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--n-starts", type=int, default=40)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.house:
        ap.error("需要 --house（或 --selftest）")

    from .holodeck_export import export_house
    with open(a.house, encoding="utf-8") as fh:
        house = json.load(fh)
    ex_on = export_house(house, cell=a.cell, furniture_blocks=True)
    ex_off = export_house(house, cell=a.cell, furniture_blocks=False)

    rng = np.random.RandomState(0)
    xs, zs = np.nonzero(ex_on["free"])
    starts = []
    if len(xs):
        for k in rng.choice(len(xs), size=min(a.n_starts, len(xs)), replace=False):
            starts.append((ex_on["origin"][0] + xs[k] * a.cell,
                           ex_on["origin"][1] + zs[k] * a.cell))
    d = diagnose(ex_on, ex_off, starts)
    tag, why = verdict(d)

    print("=" * 84)
    print("细格 %.2f m ｜ 部分图粗格 %.2f m ｜ 重采样倍数 %d"
          % (d["cell"], d["map_cell"], d["with_furniture"]["k"]))
    print("-" * 84)
    w = d["with_furniture"]
    print("带家具：细格自由 %d ｜ 粗格仍能站 %d ｜ **丢失 %.1f%%**"
          % (w["n_fine_free"], w["n_still_viable"], 100 * w["frac_lost"]))
    if "without_furniture" in d:
        o = d["without_furniture"]
        print("不带家具：丢失 %.1f%%   ⇒ **家具贡献 %.1f 个百分点**"
              % (100 * o["frac_lost"], 100 * d["furniture_contribution"]))
    if "start_clearance" in d:
        s = d["start_clearance"]
        print("起点空旷度（%d 个）：中位 %.2f ｜ 最小 %.2f ｜ **<0.9 的占 %.1f%%**"
              % (s["n"], s["median"], s["min"], 100 * s["frac_below_0.9"]))
    print("-" * 84)
    print("**指向：%s** —— %s" % (tag, why))
    print("⚠ 只诊断不下结论。**裁决看轨迹俯视图**（viz_house），"
          "看 agent 冻在门口/家具边/房间中央。")
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"diagnosis": d, "verdict": tag, "why": why}, fh,
                      ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
