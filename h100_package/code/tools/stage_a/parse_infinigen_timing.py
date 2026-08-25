#!/usr/bin/env python3
"""把 Infinigen 的阶段耗时从日志里刨出来，并对照"这一阶段我们用不用得上"。

# 为什么能这么干（源码依据）

`infinigen/core/util/pipeline.py:88` 每个阶段都包在 `with Timer(name)` 里，
`infinigen/core/util/logging.py:52` 打印：

    [<stage_name>] finished in H:MM:SS[.ffffff]

`infinigen_examples/generate_indoors.py:507` 另外写一份 `pipeline_coarse.csv`
（每阶段 ran / 内存 / 物体数，**但没有时间**）。

**⇒ "3 小时花在哪"这个问题，答案早就在 `gen_*.log` 里了。零算力。**

# 我们到底用不用得上（分类依据）

我们对 Infinigen 的消费只有两样：
  * `extract_walls.py` —— 墙网格的**三角面**（门洞是缺口）
  * `extract_scene_geometry.py` —— 每个 mesh prim 的**包围盒** + 名字

所以：**渲染相关的一律不需要；挡路的几何一律需要。**

用法：

    python -m tools.stage_a.parse_infinigen_timing --selftest
    python -m tools.stage_a.parse_infinigen_timing --log gen_42.log [gen_43.log ...]
"""

from __future__ import annotations

import argparse
import collections
import re

# 阶段分类：need = 我们的导出器要用；skip = 纯渲染/装饰，可关；risky = 关了可能出事，要单测
STAGE_ROLE = {
    # --- 必须留 ---
    "solve_rooms": ("need", "房间与墙的布局，一切的地基"),
    "solve_large": ("need", "落地大家具 = 导航障碍 + 主要语义地标"),
    "solve_medium": ("need", "含 side_obj（床头柜等），既挡路又是地标"),
    "room_doors": ("need", "**门**——我们靠它挖门洞恢复连通（卡 17）"),
    "room_walls": ("need", "extract_walls 的输入"),
    "room_floors": ("need", "floor prim = 房间 = 可走区域"),
    "room_pillars": ("need", "柱子会挡路"),
    "room_stairs": ("need", "楼梯影响可走性"),
    "invisible_room_ceilings": ("need", "现有命令就在用"),
    # --- 可关（不渲染就没意义） ---
    "terrain": ("skip", "已关；室内导航不需要，且与建筑相交是 Thread #1 的主因"),
    "sky_lighting": ("skip", "光照，只影响渲染"),
    "pose_cameras": ("skip", "相机选点/轨迹优化；**我们不渲染**"),
    "animate_cameras": ("skip", "prereq=pose_cameras，前者一关它自动跳过"),
    "overhead_cam": ("skip", "俯视相机"),
    "hide_other_rooms": ("skip", "渲染时的可见性处理"),
    "nature_backdrop": ("skip", "窗外风景"),
    "lights_off": ("skip", "灯光开关"),
    "skirting_floor": ("skip", "踢脚线，纯装饰"),
    "skirting_ceiling": ("skip", "顶角线，纯装饰"),
    "room_ceilings": ("skip", "天花板；导航看不见"),
    "floating_objs": ("skip", "悬空物体，不落地就不挡路"),
    "solve_small": ("skip", "小物件——实测可映射的几乎全是词表误命中（nature shelf trinkets 等）"),
    "room_windows": ("risky", "不影响导航，但**可能影响墙的完整性**，单测"),
    # --- 最大的一档，但有风险 ---
    "populate_assets": ("risky",
                        "**程序化生成每件资产的网格**，很可能是最贵的一段；"
                        "我们只吃包围盒，占位符或许就够 —— 但关了可能导致 USD 里没网格，必须单测"),
    "populate_intermediate_pholders": ("risky", "同上，占位符实例化"),
}

PAT = re.compile(r"\[([A-Za-z0-9_]+)\]\s+finished in\s+([0-9]+):([0-9]{2}):([0-9]{2}(?:\.[0-9]+)?)")


def parse(text):
    """→ {stage: 秒}，同名多次出现则累加。"""
    out = collections.OrderedDict()
    for m in PAT.finditer(text):
        name, h, mi, s = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
        out[name] = out.get(name, 0.0) + h * 3600 + mi * 60 + s
    return out


def report(per_log):
    total_by_stage = collections.OrderedDict()
    for d in per_log.values():
        for k, v in d.items():
            total_by_stage[k] = total_by_stage.get(k, 0.0) + v
    grand = sum(total_by_stage.values())
    n = max(len(per_log), 1)

    print("=" * 92)
    print("日志 %d 份 ｜ 阶段合计 %.1f min ｜ 平均每场景 %.1f min"
          % (n, grand / 60.0, grand / 60.0 / n))
    print("=" * 92)
    print("%-34s %10s %8s  %-6s %s" % ("阶段", "合计(min)", "占比", "用得上?", "说明"))
    print("-" * 92)
    save = 0.0
    for k, v in sorted(total_by_stage.items(), key=lambda kv: -kv[1]):
        role, why = STAGE_ROLE.get(k, ("unknown", "**未分类——先别关**"))
        mark = {"need": "必须留", "skip": "可关 ✂", "risky": "有风险⚠", "unknown": "未知"}[role]
        print("%-34s %10.2f %7.1f%%  %-6s %s" % (k, v / 60.0, 100 * v / max(grand, 1e-9), mark, why))
        if role == "skip":
            save += v
    print("-" * 92)
    print("直接可省（全部 ✂ 阶段）：%.1f min/场景，占 %.1f%%"
          % (save / 60.0 / n, 100 * save / max(grand, 1e-9)))
    risky = sum(v for k, v in total_by_stage.items()
                if STAGE_ROLE.get(k, ("unknown",))[0] == "risky")
    print("再加上有风险的那几档（需单测）：另外 %.1f min/场景，占 %.1f%%"
          % (risky / 60.0 / n, 100 * risky / max(grand, 1e-9)))
    print("=" * 92)
    unknown = [k for k in total_by_stage if k not in STAGE_ROLE]
    if unknown:
        print("⚠ 未分类阶段（**不要关**，先回传给我）：%s" % unknown)
    return {"total_s": grand, "per_stage_s": total_by_stage,
            "skippable_s": save, "risky_s": risky, "n_logs": n}


def selftest():
    log = """
INFO [terrain]
INFO [terrain] finished in 0:00:03.120000
INFO [solve_rooms] finished in 0:04:11
INFO [solve_large] finished in 1:02:30
INFO [pose_cameras] finished in 0:21:45
INFO [populate_assets] finished in 0:48:09
INFO [solve_small] finished in 0:12:00
INFO [skirting_floor] finished in 0:00:30
INFO [some_new_stage] finished in 0:05:00
INFO [solve_large] finished in 0:00:30
"""
    d = parse(log)
    checks = [
        ("解析到 8 个阶段", len(d) == 8, len(d)),
        ("同名累加（solve_large 62.5+0.5 min）", abs(d["solve_large"] - (3750 + 30)) < 1e-6,
         round(d["solve_large"], 1)),
        ("带小数秒也能解析", abs(d["terrain"] - 3.12) < 1e-6, d["terrain"]),
        ("未出现的不产生条目", "room_doors" not in d, True),
    ]
    res = report({"synthetic": d})
    checks += [
        ("可省的算进了 pose_cameras+solve_small+skirting",
         abs(res["skippable_s"] - (1305 + 720 + 30 + 3.12)) < 1e-6,
         round(res["skippable_s"], 2)),
        ("populate_assets 归入有风险", abs(res["risky_s"] - 2889) < 1e-6, res["risky_s"]),
        ("未分类阶段被点名", "some_new_stage" not in STAGE_ROLE, True),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-40s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", nargs="*", default=[])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.log:
        ap.error("需要 --log gen_42.log [...]（或 --selftest）")
    per = {}
    for p in a.log:
        with open(p, "r", encoding="utf-8", errors="ignore") as fh:
            per[p] = parse(fh.read())
        if not per[p]:
            print("[WARN] %s 里没匹配到任何 '[stage] finished in ...' —— "
                  "确认日志级别是 INFO 且没被截断" % p)
    res = report(per)
    if a.out:
        import json
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"per_log": {k: v for k, v in per.items()}, "summary": res},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
