#!/usr/bin/env python3
"""闸门 B3 · 每条配方都必须真的产出房子。★ 数字全部从 ledger 实算。

# 为什么需要这一条

round3 实测：一次 DNS 抖动让 20 次生成连续失败，窗口正好盖住 D6 整条配方，
**该机制（第二大，10 场景 / 37 成员）在课程里贡献 0 栋房子**。

现有闸门没有一道能发现它：

    栋数闸门    只看两臂总栋数 ≥14、两臂差 ≤20%   → 50 栋，过
    尺度闸门    只看 n_rooms / n_objects 的分布   → 只是少了一个峰，过
    arm_filter  只做健康筛和裁齐                  → 不看配方来源

⇒ 缺失会一路静默到训练结束，然后我们拿一个缺了一整个机制的课程
  去论证「诊断驱动有效」。这与 EXP-046「报告两组没差别之前，
  必须先证明处理组真的被处理了」是同一类错误。

# 用法

    python -m tools.stage_a.check_recipe_coverage \
        --ledger ~/navforge_work/round3/ledger_D.jsonl \
        --clusters ~/navforge_work/round3/clusters_D.json --min-per-recipe 1
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

SCHEMA = "navforge.recipe_coverage.v1"
DONE = ("generated", "existing", "ok")


def _rows(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def coverage(ledger_path, clusters_path):
    recipes = [c.get("scene_recipe", "") for c in
               json.load(open(clusters_path, encoding="utf-8")).get("clusters", [])]
    # 同一 job_id 可能被重试多次，只算唯一成功的
    ok = {}
    fail = collections.Counter()
    for r in _rows(ledger_path):
        if r.get("kind") != "generation":
            continue
        if r.get("status") in DONE:
            ok[r.get("job_id")] = r
        elif r.get("status") == "failed":
            fail[r.get("query", "")] += 1
    built = collections.Counter(r.get("query", "") for r in ok.values())
    return recipes, built, fail, len(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--min-per-recipe", type=int, default=1,
                    help="每条配方至少要产出几栋（默认 1：只拦「整条归零」）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    recipes, built, fail, n_ok = coverage(a.ledger, a.clusters)
    rows, bad = [], 0
    print("=" * 72)
    for i, rec in enumerate(recipes, 1):
        n, nf = built.get(rec, 0), fail.get(rec, 0)
        good = n >= a.min_per_recipe
        bad += (not good)
        rows.append({"idx": i, "n_built": n, "n_failed": nf,
                     "ok": bool(good), "scene_recipe": rec})
        print("  [%s] 配方 %d  产出 %2d 栋（失败 %2d 次）  %s"
              % ("OK  " if good else "FAIL", i, n, nf, rec[:46]))
    print("=" * 72)
    print("  成功栋数合计 %d ｜ 配方 %d 条 ｜ 判据 每条 ≥ %d 栋"
          % (n_ok, len(recipes), a.min_per_recipe))
    res = {"schema": SCHEMA, "kind": "recipe_coverage", "derived": True,
           "ledger": os.path.basename(a.ledger), "n_recipes": len(recipes),
           "n_built_total": n_ok, "min_per_recipe": a.min_per_recipe,
           "recipes": rows, "n_empty": bad, "pass": bad == 0}
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("  → %s" % a.out)
    print("★ 配方覆盖：%s" % ("PASS" if bad == 0 else
                             "FAIL —— %d 条配方一栋都没造出来，"
                             "先补齐再往下，不许带着缺失训练" % bad))
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
