#!/usr/bin/env python3
"""把不该进训练包的 episode 挪走：**旧数据** 和 **轨迹数不足**的房子。

用法：prune_short_eps.py <PAPER 目录> <houseid_<臂>.tsv> <臂>
环境变量 MIN_TRAJ（默认 10）= 每栋至少要渲成几条轨迹。

# 为什么要这两条

**旧数据**：渲染产物按 `eps_<臂>_<house_id>` 存，而源场景会被健康筛剔除、
被裁齐移出、或在换轮时删掉。产物目录不会跟着消失，于是上一轮的 episode
会安静地留在数据集里。r2c 实测：65 个 eps 里 **37 个的源场景已不在本轮**，
其中 36 个还是改 SEEDS 之前渲的、每栋只有 2 条轨迹。

**轨迹数不足**：有些房子结构上就产不出合格任务 —— Holodeck 会把物体塞进
柜子或墙缝，实测「一栋房子 50 个候选物体，只有 12 个（24%）从任何地方看得见」。
这种房子重试多少次都补不满，**只能换一栋新的**。

⚠ 一律 `move` 到 `_evicted_/`，**从不删除** —— 被剔的东西要能事后复查。
"""
import collections
import glob
import os
import shutil
import sys


def main():
    if len(sys.argv) < 4:
        print("用法: prune_short_eps.py <PAPER> <houseid_X.tsv> <arm>")
        return 2
    P, mapf, arm = sys.argv[1], sys.argv[2], sys.argv[3]
    MIN = int(os.environ.get("MIN_TRAJ", "10"))
    if not os.path.isfile(mapf):
        print("  缺 %s" % mapf)
        return 0
    cur = {l.split("\t")[0] for l in open(mapf, encoding="utf-8") if l.strip()}
    ev = os.path.join(P, "_evicted_")

    stale, short, keep = [], [], []
    for d in sorted(glob.glob(os.path.join(P, "CG-DATA-HD-%s-*" % arm, "eps_*"))):
        hid = os.path.basename(d)[len("eps_%s_" % arm):]
        n = len(glob.glob(os.path.join(d, "seed_*")))
        if hid not in cur:
            stale.append((d, hid, n))
        elif n < MIN:
            short.append((d, hid, n))
        else:
            keep.append((d, hid, n))

    for tag, lst in (("旧数据（源场景已不在本轮）", stale),
                     ("轨迹不足 %d 条" % MIN, short)):
        if not lst:
            continue
        dis = collections.Counter(n for _, _, n in lst)
        print("  %s: %d 个 ｜ 轨迹分布 %s"
              % (tag, len(lst), dict(sorted(dis.items()))))
        for d, hid, n in lst[:5]:
            print("     %s  %d 条" % (hid[:16], n))
        for d, hid, n in lst:
            dst = os.path.join(ev, os.path.basename(os.path.dirname(d)),
                               os.path.basename(d))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.move(d, dst)

    n_traj = sum(n for _, _, n in keep)
    print("  ✅ 保留 %d 栋 ｜ 合计 %d 条轨迹（每栋 >=%d）｜ 挪走 %d 栋 → %s"
          % (len(keep), n_traj, MIN, len(stale) + len(short),
             os.path.relpath(ev, P)))

    need = len(cur) - len(keep)
    if need > 0:
        print("  ★ 本轮源场景 %d 栋，只有 %d 栋渲够 ⇒ **还需补 %d 栋**"
              % (len(cur), len(keep), need))
        print("     补法：先 ./run_round.sh generate 造新房子，再重跑渲染")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
