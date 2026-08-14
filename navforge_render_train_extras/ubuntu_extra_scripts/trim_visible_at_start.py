#!/usr/bin/env python3
"""把 goal_visible_at_start=true 的 seed 目录挪到 trimmed_visible_at_start/ 保留，
不删除，只是不再进 CG-DATA-HD-train/val 参与训练。"""
import json
import os
import shutil
import sys

WORK = os.environ["WORK"]
HOLD = os.path.join(WORK, "trimmed_visible_at_start")

roots = [os.path.join(WORK, "CG-DATA-HD-train"), os.path.join(WORK, "CG-DATA-HD-val")]

n_moved = 0
n_kept = 0
for root in roots:
    if not os.path.isdir(root):
        continue
    for eps_dir in sorted(os.listdir(root)):
        eps_path = os.path.join(root, eps_dir)
        if not os.path.isdir(eps_path):
            continue
        for seed_dir in sorted(os.listdir(eps_path)):
            seed_path = os.path.join(eps_path, seed_dir)
            json_path = os.path.join(seed_path, seed_dir + ".json")
            if not os.path.isfile(json_path):
                continue
            with open(json_path, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("goal_visible_at_start"):
                dest_dir = os.path.join(HOLD, os.path.basename(root), eps_dir)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.move(seed_path, os.path.join(dest_dir, seed_dir))
                n_moved += 1
            else:
                n_kept += 1
        # 清理空的 eps 目录
        if not os.listdir(eps_path):
            os.rmdir(eps_path)

print(f"moved={n_moved} kept={n_kept}")
