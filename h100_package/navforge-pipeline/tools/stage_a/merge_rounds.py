#!/usr/bin/env python3
"""把多轮的 CG-DATA 合成一份**累积**训练集（自扩展：语料随轮次累积）。

用法：
    merge_rounds.py --rounds-dir <paper/rounds> --arm D \\
        --rounds r1b r2c --out <paper/cumulative/r2c> [--copy]

默认用**硬链接**（同盘、秒级、不占额外空间）；跨盘或要独立副本时加 `--copy`。

# 为什么要累积

`bin/train.sh` 每轮都从同一个 `$BASE_MODEL` 重训（不是接着上一轮），
所以老轮次的数据对新的 π_0 依然全是新的 —— **累积语料是真累积**。
④（自扩展 / 跨轮复利）要测的正是「课程累积起来是否复利」，
所以每轮的训练集必须是「本轮 + 此前所有轮」。

# 三道必须的检查（都不许静默跳过）

1. **渲染指纹**：只有影响像素的参数（fov / 分辨率 / label_mode / step_m /
   grid_size / max_poses / n_scan / THOR commit / 相机常量 / 资产库）一致才允许合并。
   `renderer_sha256` 不同**不算**冲突 —— 它会因为无关的源码编辑而变
   （实测 r1/r1b/r2c 三轮 sha256 各不相同，但上述参数逐项相同）。
2. **house_id 去重**：同一栋房子在两轮里都出现时只取**较新**那轮，
   否则同一栋房子进两遍。实测 r1 与 r1b 是同一批 37 栋的两次渲染，
   **完全重叠**，合并时必须只留一份。
3. **轨迹数**：分两档，这是刻意的。

   `--min-traj`（默认 10）只对**最新那一轮**生效。它的目的是在生成期
   抓出「结构上产不出合格任务」的房子（Holodeck 把物体塞进柜子/墙缝，
   实测一栋房子 50 个候选物体只有 24% 从任何地方看得见）——
   这种房子重试多少次都补不满，只能换一栋。

   `--min-traj-history`（默认 1）对**历史轮次**生效。历史数据是在
   `SEEDS="0 1"` 时代渲的，每栋约 2 条；拿 10 条去量会把 r1/r1b
   **整批排除**，「累积」就退化成「只有本轮」（实测：74 个房子全被跳过）。
   而一栋只有 2 条轨迹的老房子并不是坏房子，只是采样少 —— 它的每条轨迹
   依然是合格样本。⇒ 历史数据按原密度进，不倒扣。

产物里带 `merge_manifest.json`，记清每个 episode 来自哪一轮。
"""
import argparse
import glob
import json
import os
import shutil
import sys

PIXEL_KEYS = ("fov", "width", "height", "label_mode", "step_m", "grid_size",
              "max_poses", "n_scan", "thor_commit", "asset_root_tail",
              "renderer_constants")


def _fp(round_dir, arm, split):
    p = os.path.join(round_dir, "CG-DATA-HD-%s-%s" % (arm, split),
                     ".render_fingerprint.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def check_fingerprints(base, rounds, arm):
    """只比会改变像素的字段。返回 (ok, 差异说明)。"""
    ref = None
    for r in rounds:
        f = _fp(os.path.join(base, r), arm, "train")
        if f is None:
            return False, "%s 没有 .render_fingerprint.json" % r
        cur = {k: f.get(k) for k in PIXEL_KEYS}
        if ref is None:
            ref, ref_r = cur, r
        elif cur != ref:
            d = [k for k in PIXEL_KEYS if cur.get(k) != ref.get(k)]
            return False, "%s 与 %s 的像素相关参数不同: %s" % (r, ref_r, d)
    return True, "像素相关参数逐项一致（renderer_sha256 不同不算冲突）"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds-dir", required=True)
    ap.add_argument("--arm", default="D")
    ap.add_argument("--rounds", nargs="+", required=True,
                    help="按时间从旧到新排列；house_id 冲突时取靠后的那一轮")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-traj", type=int, default=10,
                    help="最新一轮每栋至少几条轨迹（生成期质量闸门）")
    ap.add_argument("--min-traj-history", type=int, default=1,
                    help="历史轮次的下限。历史数据是 SEEDS=0 1 时代渲的（每栋约 2 条），"
                         "用 10 会把它们整批排除 —— 少采样不等于坏房子")
    ap.add_argument("--copy", action="store_true", help="真拷贝而不是硬链接")
    ap.add_argument("--force", action="store_true", help="指纹不一致也硬来（会记进 manifest）")
    a = ap.parse_args()

    ok, why = check_fingerprints(a.rounds_dir, a.rounds, a.arm)
    print("  渲染指纹: %s %s" % ("✅" if ok else "❌", why))
    if not ok and not a.force:
        print("  !! 不同渲染口径的数据混在一起训练是错的。确认无误加 --force。")
        return 3

    picked, manifest, skipped = {}, [], []
    newest = a.rounds[-1]
    for rnd in a.rounds:                      # 靠后的轮次覆盖靠前的
        floor = a.min_traj if rnd == newest else a.min_traj_history
        for split in ("train", "val"):
            root = os.path.join(a.rounds_dir, rnd, "CG-DATA-HD-%s-%s" % (a.arm, split))
            for d in sorted(glob.glob(os.path.join(root, "eps_*"))):
                hid = os.path.basename(d)[len("eps_%s_" % a.arm):]
                n = len(glob.glob(os.path.join(d, "seed_*")))
                if n < floor:
                    skipped.append((rnd, hid, n, floor))
                    continue
                if hid in picked:
                    manifest.append({"house_id": hid, "round": rnd, "replaces":
                                     picked[hid][0], "n_traj": n, "split": split})
                picked[hid] = (rnd, split, d, n)

    if skipped:
        import collections
        by = collections.Counter(r for r, _, _, _ in skipped)
        print("  轨迹不足下限、已跳过: %d 个 %s" % (len(skipped), dict(by)))
    dup = [m for m in manifest if m.get("replaces")]
    if dup:
        print("  house_id 重复（取较新轮次）: %d 个 —— 例 %s"
              % (len(dup), ", ".join(m["house_id"][:10] for m in dup[:3])))

    per_round = {}
    n_traj = 0
    for hid, (rnd, split, src, n) in sorted(picked.items()):
        dst = os.path.join(a.out, "CG-DATA-HD-%s-%s" % (a.arm, split),
                           os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        if a.copy:
            shutil.copytree(src, dst)
        else:
            shutil.copytree(src, dst, copy_function=os.link)
        per_round[rnd] = per_round.get(rnd, 0) + 1
        n_traj += n

    # 指纹随之落到产物上，下游 check 才有据可依
    for split in ("train", "val"):
        srcfp = os.path.join(a.rounds_dir, a.rounds[-1],
                             "CG-DATA-HD-%s-%s" % (a.arm, split),
                             ".render_fingerprint.json")
        dstd = os.path.join(a.out, "CG-DATA-HD-%s-%s" % (a.arm, split))
        if os.path.isfile(srcfp) and os.path.isdir(dstd):
            shutil.copy2(srcfp, os.path.join(dstd, ".render_fingerprint.json"))

    out_man = {"schema": "navforge.merge_rounds.v1", "derived": True,
               "arm": a.arm, "rounds": a.rounds, "min_traj": a.min_traj,
               "newest_round": a.rounds[-1],
               "fingerprint_ok": ok, "fingerprint_note": why,
               "n_houses": len(picked), "n_trajectories": n_traj,
               "per_round_houses": per_round,
               "duplicates_resolved": dup,
               "min_traj_history": a.min_traj_history,
               "skipped_short": [{"round": r, "house_id": h, "n_traj": n,
                                  "floor": fl} for r, h, n, fl in skipped]}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out_man, open(os.path.join(a.out, "merge_manifest.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("  ✅ 累积数据集: %d 栋 ｜ %d 条轨迹 ｜ 各轮贡献 %s"
          % (len(picked), n_traj, per_round))
    print("     → %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
