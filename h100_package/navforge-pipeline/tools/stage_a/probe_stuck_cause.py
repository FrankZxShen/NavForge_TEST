#!/usr/bin/env python3
"""证实或推翻 `stuck` 的 sticky 假设 —— **只观测，不改冻结执行体**。

# 假设从哪来（源码，不是猜的）

`stuck` 只有一处被置位（`reference_body.py:576-581`）：

    d, pred, nid = pmap.distance_field(pmap.cell_of((pos[0], pos[2])))
    if d is None:
        pmap.integrate_scan(gate, pos, ...)          # ← 重扫
        d, pred, nid = pmap.distance_field(...)
    if d is None:
        stuck = True                                  # planner_no_source

而 `PartialMap.set` 的 docstring 自己写着（`:162-165`）：

    sticky=True 记为碰撞证据；此后**只有 force 能改写它**。
    `force` 只有一个合法用途：**本体自身所在的格必定可站**（比碰撞证据更强的直接证据）。

**作者预见了这个情况并留了 `force` —— 但 `d is None` 那一支只重扫，从不 force。**

⇒ 假设：agent 蹭墙时把某格标成 sticky 碰撞证据；后来位置连续漂移进那一格；
`integrate_scan` **改不动 sticky** ⇒ 自己站在自己认定的障碍格上 ⇒ `planner_no_source`。

为什么 HM3D 上不犯：那段逻辑的注释说它当初修好了 130 次卡停 —— **是在 HM3D 上调的**。
Holodeck 的墙更薄、门洞按固定 pad 挖，蹭墙频率不同。

# 本模块怎么验（关键：不碰冻结执行体）

用**猴子补丁**从外部包住 `PartialMap.set` / `distance_field`：

    · `set(..., sticky=True)`  → 记下哪一格、第几步被标成碰撞证据
    · `distance_field(cell)` 返回 None → 记下**那一格在不在 sticky 集合里**

`reference_body.py` **一个字节都不改** —— 这一点很要紧：`FrontierBody` 是冻结的，
改它会让卡 1–19 的全部结论失去可比性。补丁是可选、可撤、只读的。

判读：

    sticky 命中率 ≥ 0.5  ⇒ **假设成立**，修法就是 `force` 的既定用途（一行）
    sticky 命中率 ≤ 0.1  ⇒ 假设推翻，去查 `integrate_scan` 为什么没把自己那格标自由

用法：

    python -m tools.stage_a.probe_stuck_cause --selftest
    python -m tools.stage_a.probe_stuck_cause --house h.json --n-eps 8 \\
      --target toilet --out probe.json
"""

from __future__ import annotations

import argparse
import json


class StickyProbe(object):
    """包住 `PartialMap`，记录 sticky 写入与 `distance_field` 的失败点。

    ⚠ **只读**：不改变任何返回值、不改变任何状态。装上和不装，rollout 结果逐位相同。
    """

    def __init__(self):
        self.sticky_writes = []      # (ix, iz)
        self.df_fail = []            # {"cell":(ix,iz), "own_is_sticky":bool}
        self._installed = None

    # -- 安装 / 卸载 --------------------------------------------------------
    def install(self, partialmap_cls):
        if self._installed is not None:
            raise RuntimeError("已经装过了")
        probe = self
        orig_set = partialmap_cls.set
        orig_df = partialmap_cls.distance_field

        def set_(self, ix, iz, v, sticky=False, force=False):
            if sticky:
                probe.sticky_writes.append((int(ix), int(iz)))
            return orig_set(self, ix, iz, v, sticky=sticky, force=force)

        def df_(self, cell, *a, **kw):
            out = orig_df(self, cell, *a, **kw)
            d = out[0] if isinstance(out, tuple) else out
            if d is None:
                probe.df_fail.append({
                    "cell": (int(cell[0]), int(cell[1])),
                    "own_is_sticky": (int(cell[0]), int(cell[1]))
                    in getattr(self, "_sticky", set())})
            return out

        partialmap_cls.set = set_
        partialmap_cls.distance_field = df_
        self._installed = (partialmap_cls, orig_set, orig_df)
        return self

    def uninstall(self):
        if self._installed is None:
            return
        cls, s, d = self._installed
        cls.set, cls.distance_field = s, d
        self._installed = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.uninstall()
        return False

    # -- 汇总 ---------------------------------------------------------------
    def summary(self):
        n = len(self.df_fail)
        hit = sum(1 for f in self.df_fail if f["own_is_sticky"])
        return {"n_sticky_writes": len(self.sticky_writes),
                "n_distinct_sticky_cells": len(set(self.sticky_writes)),
                "n_df_fail": n, "n_df_fail_own_sticky": hit,
                "sticky_hit_rate": round(hit / n, 4) if n else None}


MIN_FAILS = 5      # 少于这么多次规划失败，不下任何结论


def verdict(s, min_fails=MIN_FAILS):
    r = s.get("sticky_hit_rate")
    n = s["n_df_fail"]
    if n == 0:
        return "无 stuck", ("这批 episode 没触发 planner_no_source —— "
                           "**换到真出 stuck 的那批房子再测**（卡 33 跑错了总体："
                           "87% stuck 在 c30_houses，实际跑的是 holodeck_scene_*）")
    # ★ 卡 34 补：原来 n=1 且 0 命中就直接判"假设推翻" —— n=1 下不了结论。
    #   卡 33 的回执正是把 n=0 报成了"假设推翻"。
    if n < min_fails:
        return "样本不足", ("只有 %d 次规划失败（需 ≥%d 次才下结论）—— "
                           "**不是推翻，是没测到**" % (n, min_fails))
    if r is None:
        return "无数据", ""
    if r >= 0.5:
        return "★ 假设成立", (
            "%.0f%% 的规划失败发生在**自己那一格被标成碰撞证据**时。"
            "修法就是 `set` 文档里写的 `force` 的既定用途：在 `d is None` 分支里先 "
            "`pmap.set(own, FREE, force=True)` 再重规划。**一行。**"
            "⚠ 但它改的是冻结执行体 —— **须 PI 拍板**" % (100 * r))
    if r <= 0.1:
        return "假设推翻", (
            "只有 %.0f%% 的失败与 sticky 有关 ⇒ 去查 `integrate_scan` "
            "为什么重扫之后自己那一格仍不是自由格" % (100 * r))
    return "说不清", "命中率 %.0f%%，介于两者之间 ⇒ 加大样本" % (100 * r)


# ---------------------------------------------------------------------------
class _FakeMap(object):
    """最小的 PartialMap 替身：只实现探针要包的两个方法。"""

    def __init__(self):
        self._sticky = set()
        self.free = set()

    def set(self, ix, iz, v, sticky=False, force=False):
        if (ix, iz) in self._sticky and not force:
            return
        if sticky:
            self._sticky.add((ix, iz))
        if v:
            self.free.add((ix, iz))
        else:
            self.free.discard((ix, iz))

    def distance_field(self, cell, *a, **kw):
        if tuple(cell) in self.free:
            return (1.0, None, None)
        return (None, None, None)


def selftest():
    ok = True

    # ① 探针只读：装上前后行为逐位相同
    m0 = _FakeMap()
    m0.set(1, 1, True)
    before = (sorted(m0.free), sorted(m0._sticky), m0.distance_field((1, 1))[0])
    with StickyProbe().install(_FakeMap):
        m1 = _FakeMap()
        m1.set(1, 1, True)
        after = (sorted(m1.free), sorted(m1._sticky), m1.distance_field((1, 1))[0])

    # ② 复刻假设：先把 (2,2) 标成 sticky 障碍，然后从那一格规划
    p = StickyProbe().install(_FakeMap)
    m = _FakeMap()
    m.set(2, 2, False, sticky=True)          # 蹭墙 → 碰撞证据
    m.set(2, 2, True)                        # 重扫想标自由 —— sticky 挡住
    m.distance_field((2, 2))                 # 站在自己认定的障碍上 → 失败
    m.set(9, 9, True)
    m.distance_field((9, 9))                 # 正常格 → 成功
    m.distance_field((7, 7))                 # 没走过的格 → 失败，但与 sticky 无关
    s = p.summary()
    p.uninstall()

    # ③ 对照：全部失败都与 sticky 无关
    p2 = StickyProbe().install(_FakeMap)
    m2 = _FakeMap()
    for c in ((3, 3), (4, 4), (5, 5)):
        m2.distance_field(c)
    s2 = p2.summary()
    p2.uninstall()

    checks = [
        ("★ 探针只读：装上前后行为逐位相同（冻结执行体不受影响）",
         before == after, (before, after)),
        ("★ 复刻假设：重扫改不动 sticky 格（这就是机制）",
         (2, 2) not in m.free and (2, 2) in m._sticky, "blocked-by-sticky"),
        ("记下 sticky 写入", s["n_sticky_writes"] == 1, s["n_sticky_writes"]),
        ("记下 distance_field 的失败点", s["n_df_fail"] == 2, s["n_df_fail"]),
        ("★ 区分「失败且自己那格是 sticky」与「失败但无关」",
         s["n_df_fail_own_sticky"] == 1 and s["sticky_hit_rate"] == 0.5,
         (s["n_df_fail_own_sticky"], s["sticky_hit_rate"])),
        ("★ 全无关且样本够 ⇒ 判假设推翻",
         verdict({"n_df_fail": 20, "sticky_hit_rate": 0.0})[0] == "假设推翻",
         verdict({"n_df_fail": 20, "sticky_hit_rate": 0.0})[0]),
        # ★ 卡 34：卡 33 把 n=0 报成了"假设推翻" —— 样本不足不是推翻
        ("★ 规划失败只有 3 次 ⇒ 判「样本不足」，不许说推翻",
         verdict({"n_df_fail": 3, "sticky_hit_rate": 0.0})[0] == "样本不足",
         verdict({"n_df_fail": 3, "sticky_hit_rate": 0.0})[0]),
        ("★ 一次都没触发 ⇒ 明确提示跑错了总体",
         "c30_houses" in verdict({"n_df_fail": 0, "sticky_hit_rate": None})[1],
         "points to right houses"),
        ("命中率高 ⇒ 判假设成立，并指出修法是 force 的既定用途",
         verdict({"n_df_fail": 10, "sticky_hit_rate": 0.8})[0] == "★ 假设成立"
         and "force" in verdict({"n_df_fail": 10, "sticky_hit_rate": 0.8})[1],
         "force"),
        ("★ 判成立时明写「改的是冻结执行体，须 PI 拍板」",
         "PI" in verdict({"n_df_fail": 10, "sticky_hit_rate": 0.8})[1], "gated"),
        ("中间地带明说说不清，不硬下结论",
         verdict({"n_df_fail": 10, "sticky_hit_rate": 0.3})[0] == "说不清", "honest"),
        ("没触发 stuck 时明说换房子，不报 0/0",
         verdict({"n_df_fail": 0, "sticky_hit_rate": None})[0] == "无 stuck", "ok"),
        ("能卸载，不留残留", _clean_after_uninstall(), "restored"),
    ]
    for lab, good, got in checks:
        print("[%s] %-56s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _clean_after_uninstall():
    orig = _FakeMap.set
    p = StickyProbe().install(_FakeMap)
    p.uninstall()
    return _FakeMap.set is orig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--house", default="")
    ap.add_argument("--target", default="toilet")
    ap.add_argument("--n-eps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--furniture-blocks", type=lambda s: s.lower() in ("true", "1", "yes"),
                    default=True, help="家具占格（默认 True）；False = 纯建筑导航")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.house:
        ap.error("需要 --house（或 --selftest）")

    from . import reference_body as rb
    from .holodeck_export import export_house
    from .holodeck_rollout import build_episodes, to_pathfinder
    from .semantic_task import make_detector

    with open(a.house, encoding="utf-8") as fh:
        house = json.load(fh)
    ex = export_house(house, furniture_blocks=a.furniture_blocks)
    pf = to_pathfinder(ex, seed=a.seed)
    eps = build_episodes(ex, pf, n_per_house=a.n_eps, seed=a.seed,
                         only_category=a.target)
    if not eps:
        print("[FAIL] 没造出 %r 的 episode —— 先查目标类别（category_names）" % a.target)
        return 2

    import numpy as np
    rows = []
    with StickyProbe().install(rb.PartialMap) as probe:
        for ep in eps:
            body = rb.FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
            rb.assert_executor_contract(body)
            det = make_detector(pf, ep["targets"])
            res = body.rollout(np.asarray(ep["start"], dtype=np.float32),
                               np.asarray(ep["nearest_target"], dtype=np.float32),
                               detector=det)
            rows.append({k: res.get(k) for k in
                         ("reached", "stuck", "budget_exhausted",
                          "exhausted_frontiers", "n_stuck_events")})
        s = probe.summary()
    tag, why = verdict(s)

    n = len(rows)
    print("=" * 88)
    print("episode %d ｜ reached %d ｜ stuck %d ｜ budget %d ｜ frontier %d"
          % (n, sum(1 for r in rows if r["reached"]),
             sum(1 for r in rows if r["stuck"]),
             sum(1 for r in rows if r["budget_exhausted"]),
             sum(1 for r in rows if r["exhausted_frontiers"])))
    print("-" * 88)
    print("碰撞证据写入 %d 次（%d 个不同格）｜ 规划失败 %d 次 ｜ "
          "**其中自己那格是 sticky 的：%d（%.0f%%）**"
          % (s["n_sticky_writes"], s["n_distinct_sticky_cells"], s["n_df_fail"],
             s["n_df_fail_own_sticky"],
             100 * (s["sticky_hit_rate"] or 0.0)))
    print("-" * 88)
    print("**判读：%s** —— %s" % (tag, why))
    print("⚠ 探针只读，`reference_body.py` 一个字节都没改。")
    print("=" * 88)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "verdict": tag, "why": why,
                       "episodes": rows}, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
