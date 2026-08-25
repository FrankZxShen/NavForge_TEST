#!/usr/bin/env python3
"""复现 ISSUE-2026-07-31-A：Holodeck house JSON 的物体类别在导出时被毁掉。

只读、不写任何产物、不改任何现有模块。直接调用仓库里正在用的两个函数
（`holodeck_export.object_category` 与 `semantic_prior.group_of`），
所以它的结论不会随文档漂移 —— 代码改了，这个脚本的输出就跟着变。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \
      python -m tools.stage_a.repro_holodeck_category \
      --houses-dir "$HOLODECK_ONE_DIR"

    # 对照组：同一段代码跑 ProcTHOR 图纸，应当不报 FAIL
    conda run --no-capture-output -n sagenav \
      python -m tools.stage_a.repro_holodeck_category \
      --houses-dir "$PROCTHOR_HOUSES" --limit 50

退出码 0 = 未复现；1 = 复现了缺陷；2 = 没找到可读的 house JSON。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from .holodeck_export import object_category, _detect_house_format
from .semantic_prior import group_of


# 判据阈值。都是"结构性"判据，不是从某一栋房子调出来的数：
#   - 一个类别只对应一个物体 ⇒ ObjectNav 退化成 PointNav，没有"类别"可言
#   - 同一 assetId 被拆进多个类别 ⇒ 分组信号用反了
#   - 绝大多数类别映射不到功能组 ⇒ 语义 π 会静默退化成 FBE
MIN_OBJECTS_PER_CATEGORY = 1.5
MIN_GROUP_COVERAGE = 0.5
# ⚠ 2026-07-31 修正：初版把这里定成 0.0，判错了一次。
#   Holodeck **合法地**让同一个资产担两个语义角色 —— 冒烟场景里
#   `577431a070b1…` 同时是 `coffee table` 和 `side table`，两者都对。
#   要抓的是"实例序号进了类别名"那种系统性拆分（修复前 25%），
#   不是这种个位数的角色复用。阈值放到 10%，并把具体例子打出来供人判。
MAX_SPLIT_RATE = 0.10


def load_houses(houses_dir, limit):
    out = []
    for p in sorted(glob.glob(os.path.join(houses_dir, "*.json")))[: limit * 4]:
        if os.path.basename(p) == "manifest.json":
            continue
        try:
            with open(p, "r") as fh:
                h = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(h, dict) and isinstance(h.get("objects"), list) and h["objects"]:
            out.append((p, h))
        if len(out) >= limit:
            break
    return out


def analyse(houses):
    n_obj = 0
    cats = set()
    cat_to_assets = defaultdict(set)
    asset_to_cats = defaultdict(set)
    examples_split, examples_merge = [], []

    for path, h in houses:
        scene = os.path.basename(path)
        # house 级判别 ProcTHOR / Holodeck schema，与 export_house 走同一条路径
        fmt = _detect_house_format(h)
        for o in h["objects"]:
            n_obj += 1
            c = object_category(o, fmt)
            a = str(o.get("assetId") or "")
            cats.add(c)
            if a:
                cat_to_assets[c].add(a)
                asset_to_cats[a].add(c)
                if len(asset_to_cats[a]) == 2 and len(examples_split) < 5:
                    examples_split.append((scene, a, sorted(asset_to_cats[a])))
                if len(cat_to_assets[c]) == 2 and len(examples_merge) < 5:
                    examples_merge.append((scene, c, len(cat_to_assets[c])))

    grouped = {c: group_of(c) for c in cats}
    n_grouped = sum(1 for g in grouped.values() if g)

    # **仅诊断，不是修法**：把下划线也当作分词符后，覆盖率会变成多少。
    # 用来定位"覆盖率低"到底是词表缺词，还是分词规则漏了一种连写形式。
    n_grouped_us = sum(1 for c in cats if group_of(str(c).replace("_", " ")))

    n_split = sum(1 for a, cs in asset_to_cats.items() if len(cs) > 1)
    n_merge = sum(1 for c, aset in cat_to_assets.items() if len(aset) > 1)

    return {
        "n_houses": len(houses),
        "n_objects": n_obj,
        "n_categories": len(cats),
        "objects_per_category": (float(n_obj) / len(cats)) if cats else float("nan"),
        "n_assets": len(asset_to_cats),
        "n_assets_split_across_categories": n_split,
        "split_rate": (float(n_split) / len(asset_to_cats)) if asset_to_cats else 0.0,
        "n_categories_covering_multiple_assets": n_merge,
        "group_coverage": (float(n_grouped) / len(cats)) if cats else 0.0,
        "group_coverage_if_underscore_split": (
            (float(n_grouped_us) / len(cats)) if cats else 0.0),
        "examples_same_asset_different_category": examples_split,
        "examples_same_category_different_assets": examples_merge,
        "grouped": grouped,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--show-categories", action="store_true",
                    help="逐条打印 类别 -> 功能组 映射")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    houses = load_houses(a.houses_dir, a.limit)
    if not houses:
        print("[SKIP] %s 下没有可读的 house JSON" % a.houses_dir)
        return 2

    r = analyse(houses)

    print("=" * 72)
    print("ISSUE-2026-07-31-A 复现：物体类别导出")
    print("=" * 72)
    print("houses=%d  objects=%d  伪类别=%d  assetId=%d"
          % (r["n_houses"], r["n_objects"], r["n_categories"], r["n_assets"]))
    print("-" * 72)
    print("① 每类别物体数            = %.2f   (判据 >= %.1f)"
          % (r["objects_per_category"], MIN_OBJECTS_PER_CATEGORY))
    print("② 同一 assetId 被拆成多类  = %d / %d  (拆分率 %.1f%%, 判据 <= %.0f%%)"
          % (r["n_assets_split_across_categories"], r["n_assets"],
             100 * r["split_rate"], 100 * MAX_SPLIT_RATE))
    print("③ 同一类别横跨多个 assetId = %d 个类别" % r["n_categories_covering_multiple_assets"])
    print("④ 可映射到功能组的类别占比 = %.1f%%  (判据 >= %.0f%%)"
          % (100 * r["group_coverage"], 100 * MIN_GROUP_COVERAGE))
    print("   └ 仅诊断：若分词也切下划线 → %.1f%%"
          % (100 * r["group_coverage_if_underscore_split"]))

    if r["examples_same_asset_different_category"]:
        print("-" * 72)
        print("同一 assetId 却被当成不同类别（分组被拆开）：")
        for scene, asset, cs in r["examples_same_asset_different_category"]:
            print("  [%s] assetId=%s…" % (scene, asset[:12]))
            for c in cs:
                print("      -> %s" % c)
    if r["examples_same_category_different_assets"]:
        print("-" * 72)
        print("同一类别却横跨不同 assetId（分组被并错）：")
        for scene, cat, n in r["examples_same_category_different_assets"]:
            print("  [%s] %-40s 覆盖 %d 个 assetId" % (scene, cat, n))

    if a.show_categories:
        print("-" * 72)
        for c in sorted(r["grouped"]):
            print("  %-44s -> %s" % (c, r["grouped"][c]))

    fails = []
    if r["objects_per_category"] < MIN_OBJECTS_PER_CATEGORY:
        fails.append("① 类别退化成实例：每类别只有 %.2f 个物体"
                     % r["objects_per_category"])
    if r["split_rate"] > MAX_SPLIT_RATE:
        fails.append("② 分组信号用反：%.1f%% 的 assetId 被拆进多个类别（阈值 %.0f%%）"
                     % (100 * r["split_rate"], 100 * MAX_SPLIT_RATE))
    if r["group_coverage"] < MIN_GROUP_COVERAGE:
        fails.append("④ 语义通道会哑：只有 %.1f%% 的类别能映射到功能组，"
                     "其余在 SemanticScorer 里返回 multiplier=1.0"
                     % (100 * r["group_coverage"]))

    print("=" * 72)
    if fails:
        for f in fails:
            print("[FAIL] %s" % f)
        print("→ 缺陷已复现。详见 ISSUE_HOLODECK_CATEGORY_2026-07-31.md")
    else:
        print("[PASS] 未复现本 issue 的三条判据")

    if a.json_out:
        r.pop("grouped", None)
        with open(a.json_out, "w") as fh:
            json.dump(r, fh, ensure_ascii=False, indent=2)
        print("saved: %s" % a.json_out)

    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
