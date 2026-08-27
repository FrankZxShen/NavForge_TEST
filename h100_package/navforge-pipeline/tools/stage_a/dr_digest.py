#!/usr/bin/env python3
"""D/R 双臂结果摘要 —— 压成可直接粘贴的几十行，不用传原始产物。

输出里保留了做**配对 McNemar** 和**建筑级 cluster bootstrap** 所需的全部信息：
每个场景的 n、两臂各自成功数、以及 both/Donly/Ronly/neither 四格。
只有汇总均值是不够的 —— 那算不出显著性，也算不出 CI。

用法（在 A100 上）：

    python -m tools.stage_a.dr_digest \\
        --d runs/r3/eval/piD_discovery/records/episodes.jsonl \\
        --r runs/r3/eval/piR_discovery/records/episodes.jsonl \\
        --run r3 --note "discovery+heldout"

多个分片就把路径都列出来：`--d a.jsonl b.jsonl`
"""
from __future__ import annotations

import argparse
import collections
import json
import os

SCHEMA = "navforge.dr_digest.v1"
METRICS = ("success_by_snapshot", "success_by_distance")


def load(paths):
    out = {}
    for p in paths:
        if not os.path.isfile(p):
            raise SystemExit("找不到 %s" % p)
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[r["subtask_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", nargs="+", required=True, help="D 臂 episodes.jsonl（可多个分片）")
    ap.add_argument("--r", nargs="+", required=True, help="R 臂 episodes.jsonl")
    ap.add_argument("--run", default="?")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    D, R = load(a.d), load(a.r)
    keys = sorted(set(D) & set(R))
    ab = lambda e: str(e.get("outcome", "")).startswith("abort")
    clean = [k for k in keys if not ab(D[k]) and not ab(R[k])]

    print("### NAVFORGE D/R DIGEST %s" % SCHEMA)
    print("run=%s  note=%s" % (a.run, a.note))
    print("subtask: D=%d R=%d 交集=%d ｜ 干净配对=%d"
          % (len(D), len(R), len(keys), len(clean)))
    print("abort:   D=%d R=%d  (两臂删失率不同则必须用干净配对)"
          % (sum(1 for k in keys if ab(D[k])), sum(1 for k in keys if ab(R[k]))))
    print("scenes:  %d" % len({D[k].get("scene_id") for k in clean}))
    # 行为量：解释差异时要用
    for tag, S in (("D", D), ("R", R)):
        g = [S[k] for k in clean]
        f = lambda key: sum(x.get(key) or 0 for x in g) / max(1, len(g))
        print("behav_%s: decisions=%.2f steps=%.2f snapshots=%.2f"
              % (tag, f("n_decisions"), f("n_steps"), f("n_snapshots")))

    for M in METRICS:
        nd = sum(1 for k in clean if D[k].get(M))
        nr = sum(1 for k in clean if R[k].get(M))
        b01 = sum(1 for k in clean if D[k].get(M) and not R[k].get(M))   # D 赢
        b10 = sum(1 for k in clean if R[k].get(M) and not D[k].get(M))   # R 赢
        print("\n[%s]  D=%.2f%%  R=%.2f%%  delta=%+.2f pt  ｜ D赢%d R赢%d"
              % (M, 100 * nd / len(clean), 100 * nr / len(clean),
                 100 * (nd - nr) / len(clean), b01, b10))
        per = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
        for k in clean:
            s = D[k].get("scene_id")
            d_ok, r_ok = bool(D[k].get(M)), bool(R[k].get(M))
            v = per[s]
            v[0] += 1
            v[1] += d_ok
            v[2] += r_ok
            v[3] += (d_ok and not r_ok)
            v[4] += (r_ok and not d_ok)
        print("scene,n,D_succ,R_succ,D_win,R_win")
        for s in sorted(per):
            v = per[s]
            print("%s,%d,%d,%d,%d,%d" % (str(s)[:14], v[0], v[1], v[2], v[3], v[4]))
    print("### END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
