#!/usr/bin/env python3
"""跑前体检：`--n-per-house 50` 到底能不能真的拿到 50 条 episode。

为什么需要这个（卡 14B PART 0）：

  G3-v2 的功效完全押在**每栋 episode 数**上（ICC≈0.010，建筑内方差 430.95 /
  建筑间 4.48 ⇒ 加房子几乎没用）。但 50 条不是保证值 ——
  `holodeck_rollout.build_episodes` 的重试上限是 `n_per_house * 20`，
  且要过 `MIN_GEODESIC` 过滤。若实际中位数只有 30，半宽从 0.341 退到 0.409，
  已经**大于**待测效应 0.372，8 小时白烧。

本脚本**只调 `build_episodes`，不跑任何 rollout**，因此几分钟就出结果。
它不产生任何策略/结果指标，**不构成对预注册数据的窥视**。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.precheck_episodes \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 30 --n-per-house 50 \\
      --min-area-m2 100 --house-offset 0

退出码 0 = 中位数达标；2 = 不达标（**停下报告，不要启动 8 小时的正式跑**）。
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .holodeck_export import export_house, is_fully_connected, to_pathfinder
from .holodeck_rollout import build_episodes

MIN_MEDIAN = 45          # 卡 14B 预注册要求：中位数 >= 45 条/栋


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=30,
                    help="体检多少栋**可用**房子（过滤后）")
    ap.add_argument("--n-per-house", type=int, default=50)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--house-offset", type=int, default=0,
                    help="默认 0 = 用已烧过的旧房子体检，不碰预注册的新池子")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-scan", type=int, default=600,
                    help="最多扫多少个文件（通过率约 10%%，30 栋约需 300 个）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    files = [f for f in sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
             if os.path.basename(f) != "manifest.json"]
    print("目录内文件数 = %d ｜ house_offset = %d" % (len(files), a.house_offset))
    files = files[a.house_offset:a.house_offset + a.max_scan]

    rows, n_scan, n_reject_conn, n_reject_area = [], 0, 0, 0
    for f in files:
        if len(rows) >= a.n_houses:
            break
        n_scan += 1
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            n_reject_conn += 1
            continue
        ex = export_house(house, cell=a.cell, furniture_blocks=True)
        area = float(ex["free"].sum()) * a.cell ** 2
        if area < a.min_area_m2:
            n_reject_area += 1
            continue
        pf = to_pathfinder(ex, seed=a.seed)
        eps = build_episodes(ex, pf, n_per_house=a.n_per_house, seed=a.seed)
        rows.append({"house": os.path.basename(f), "area_m2": round(area, 1),
                     "n_episodes": len(eps)})
        if len(rows) <= 3 or len(rows) % 10 == 0:
            print("  [%2d] %-20s %6.1f m²  episodes=%d"
                  % (len(rows), rows[-1]["house"], area, len(eps)))

    if not rows:
        print("[FAIL] 扫了 %d 个文件一栋可用房子都没有 —— 先查 --houses-dir / --min-area-m2"
              % n_scan)
        return 2

    n = np.array([r["n_episodes"] for r in rows], dtype=float)
    med = float(np.median(n))
    ok = med >= MIN_MEDIAN
    print("=" * 74)
    print("扫描 %d 个文件 ｜ 连通被拒 %d ｜ 面积被拒 %d ｜ 可用 %d 栋（通过率 %.1f%%）"
          % (n_scan, n_reject_conn, n_reject_area, len(rows), 100.0 * len(rows) / max(n_scan, 1)))
    print("每栋 episode 数：中位数 %.1f ｜ 均值 %.1f ｜ p10 %.1f ｜ 最小 %d ｜ 满 %d 条的占比 %.0f%%"
          % (med, n.mean(), np.percentile(n, 10), int(n.min()),
             a.n_per_house, 100.0 * (n >= a.n_per_house).mean()))

    # 功效换算（ICC 口径来自卡 13B：建筑内 430.95 / 建筑间 4.48）
    within, between = 430.95, 4.48
    for H in (480, 512):
        hw = 1.96 * np.sqrt(within / (H * med) + between / H)
        print("  → %d 栋 × %.0f 条 ⇒ 95%% CI 半宽 ≈ %.3f %s（待测效应 0.372）"
              % (H, med, hw, "✅" if hw < 0.372 else "❌"))
    print("判定：中位数 %.1f %s 门槛 %d ⇒ %s"
          % (med, ">=" if ok else "<", MIN_MEDIAN, "通过" if ok else "**不通过，停下报告**"))
    print("=" * 74)

    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"rows": rows, "median": med, "n_scanned": n_scan,
                       "pass_rate": len(rows) / max(n_scan, 1),
                       "min_median": MIN_MEDIAN, "ok": bool(ok)},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
