#!/usr/bin/env python3
# stage_a/selftest_dsl.py — world_dsl 的离线自测
#
# 为什么必须有这个文件：v8 试跑里生成器一连暴露 3 个**不报错、只污染统计**的缺陷——
#   ① 墙厚 0.30m < 3×执行体地图格(0.15m) → 部分图上墙是通的；
#   ② `_rect_cells` 用区间制、`GridPathfinder` 用中心制，差半格 → 家具边缘长出
#      1 格宽的自由细条 → frontier 永不消解、反复卡停（单条 episode 灌进 300+ 次决策，
#      直接主导了汇总统计）；
#   ③ 语义实例用几何中心 → 视线永远被家具自身挡住 → "已看见的类别"恒为空。
# 三个都只表现为"结果怪"，不表现为异常。所以判据必须写死在测试里。

from __future__ import print_function

import os

import numpy as np

from . import world_dsl as W

HERE = os.path.dirname(os.path.abspath(__file__))
S1 = os.path.join(HERE, "specs", "S1_deadend_distractor.json")
S2 = os.path.join(HERE, "specs", "S2_livingroom_anchor.json")


class _R(object):
    def __init__(self):
        self.n = self.bad = 0

    def check(self, name, cond, detail=""):
        self.n += 1
        ok = bool(cond)
        if not ok:
            self.bad += 1
        print("  [%s] %-52s %s" % ("PASS" if ok else "FAIL", name, detail))
        return ok


def main():
    r = _R()
    print("=== T1 词表闭合：非法 spec 必须被拒 ===")
    base = W.load_spec(S1)
    for name, mut in [
        ("未知 role", lambda s: s["layout"]["rooms"][0].__setitem__("role", "kitchen")),
        ("未知 relation", lambda s: s["objects"][0]["relations"].append({"type": "on_top_of"})),
        ("未知家具", lambda s: s["objects"][0].__setitem__("category", "spaceship")),
        ("词表外字段", lambda s: s["layout"]["rooms"][0].__setitem__("trap_frequency", 0.5)),
        ("不相邻的门", lambda s: s["layout"]["connections"].append(
            {"a": "R_start", "b": "R_targ", "door_width_m": [0.8, 1.0]})),
        ("对照改了两处", lambda s: s["control_condition"]["add"].append(
            {"a": "R_mid", "b": "R_targ", "door_width_m": [0.8, 1.0]})),
    ]:
        import copy
        s = copy.deepcopy(base)
        mut(s)
        try:
            W.validate_spec(s)
            r.check("拒收 " + name, False, "← 没有拒收")
        except W.SpecError as e:
            r.check("拒收 " + name, True, str(e)[:44])

    print("\n=== T2 配对：除一处外逐格相同 ===")
    for spec_path, expect in ((S1, "connections"), (S2, "objects")):
        sp = W.load_spec(spec_path)
        pairs = W.generate_pairs(sp, 8, seed0=100)
        r.check("%s 生成到 8 对" % sp["spec_id"], len(pairs) == 8, "n=%d" % len(pairs))
        diffs, sames = [], []
        for p in pairs:
            t, c = p["treatment"], p["control"]
            sames.append(t["start_xz"] == c["start_xz"])
            diffs.append(int((t["free"] != c["free"]).sum()))
        r.check("%s 起点完全相同" % sp["spec_id"], all(sames))
        # 差异必须存在（否则干预是空的），且必须很小（否则不是"只改一处"）
        r.check("%s 两臂确有差异" % sp["spec_id"], min(diffs) > 0, "min=%d 格" % min(diffs))
        tot = float(pairs[0]["treatment"]["free"].sum())
        # ⚠ 这个比例本身是要报告的量：干预有多"大"。改一扇门 ≈ 1%，
        #   拿掉一组沙发 ≈ 10%（家具确实占地）。后者的"零效应期望"因此不是严格的 0——
        #   它顺带改了可通行面积，这一点必须写进结论，不能当成纯语义干预。
        frac = 100 * max(diffs) / tot
        r.check("%s 干预幅度 <20%% 可通行格" % sp["spec_id"], frac < 20.0,
                "占可通行格 %.1f%%（这是干预的规模，需在结论中声明）" % frac)

    print("\n=== T3 几何自洽（这三条对应踩过的三个坑）===")
    sp = W.load_spec(S1)
    pairs = W.generate_pairs(sp, 10, seed0=200)
    r.check("墙厚 >= 3 × 执行体地图格(0.15m)", W.WALL >= 0.45, "WALL=%.2f" % W.WALL)

    # 坐标约定：free 数组与 GridPathfinder.is_navigable 必须逐格一致
    mism = 0
    for p in pairs[:4]:
        w = p["treatment"]; free = w["free"]; pf = w["pf"]; c = w["cell"]
        idx = np.argwhere(np.ones_like(free))[::37]
        for i, j in idx:
            if bool(free[i, j]) != pf.is_navigable((i * c, 0.0, j * c)):
                mism += 1
    r.check("free 栅格与 pathfinder 逐格一致（中心制）", mism == 0, "不一致 %d 格" % mism)

    # 无孤立自由区（事后修复应当已经填掉）
    from scipy import ndimage
    ncomp = []
    for p in pairs:
        for tag in ("treatment", "control"):
            lbl, n = ndimage.label(p[tag]["free"], structure=np.ones((3, 3), bool))
            ncomp.append(n)
    r.check("每个世界只有 1 个连通自由区", max(ncomp) == 1, "max=%d" % max(ncomp))

    print("\n=== T4 目标可见 & 语义实例可见（对应坑 ③）===")
    from .semantic_task import line_of_sight
    from .exp_intervention import _instances
    vis_ok = vis_tot = 0
    for p in pairs:
        w = p["treatment"]; pf = w["pf"]
        for o in _instances(w):
            cen = np.asarray(o["center"], dtype=float)
            # 至少存在**一个**方向、在 1.5–2.5m 外能看见它（贴墙家具只能从屋里那侧看）
            seen = False
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                for d in (1.5, 2.0, 2.5):
                    q = np.array([cen[0] + d * np.cos(ang), 0.0, cen[2] + d * np.sin(ang)],
                                 dtype=float)
                    if pf.is_navigable(q) and line_of_sight(pf, q, cen):
                        seen = True
                        break
                if seen:
                    break
            vis_tot += 1
            vis_ok += int(seen)
    r.check("每个语义实例都存在可见方位（1.5–2.5m）",
            vis_tot > 0 and vis_ok / float(vis_tot) >= 0.95,
            "%d/%d = %.0f%%" % (vis_ok, vis_tot, 100.0 * vis_ok / max(vis_tot, 1)))

    print("\n=== T5 执行体健康度（不是结论，是 sanity）===")
    from .exp_intervention import run_world
    nd, reached = [], []
    for p in pairs:
        for tag in ("treatment", "control"):
            e, _ = run_world(p[tag])
            nd.append(e["n_decisions"]); reached.append(e["reached"])
    r.check("找到率 >= 70%", np.mean(reached) >= 0.70, "%.0f%%" % (100 * np.mean(reached)))
    r.check("无 episode 决策数 > 60（卡停打转的指纹）",
            max(nd) <= 60, "max=%d, 中位=%.0f" % (max(nd), np.median(nd)))

    print("\n%d 项检查，%d 项失败" % (r.n, r.bad))
    return r.bad


if __name__ == "__main__":
    raise SystemExit(main())
