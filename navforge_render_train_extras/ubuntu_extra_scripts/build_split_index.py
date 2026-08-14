#!/usr/bin/env python3
"""从已渲染的 CG-DATA-HD-train / CG-DATA-HD-val 里的 seed_*.json 汇总出
derive_facts split 要的 split_index.jsonl：{"split","house_id","objectgoal"}。
"""
import json
import os
import sys

WORK = os.environ["WORK"]
OUT_ROOTS = [("train", os.path.join(WORK, "CG-DATA-HD-train")),
             ("val", os.path.join(WORK, "CG-DATA-HD-val"))]

rows = []
for split, root in OUT_ROOTS:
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
            rows.append({"split": split, "house_id": d.get("house_id"),
                         "objectgoal": d.get("objectgoal"),
                         "eps_dir": eps_path})

out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WORK, "split_index.jsonl")
with open(out_path, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"wrote {len(rows)} rows -> {out_path}")
n_train = sum(1 for r in rows if r["split"] == "train")
n_val = sum(1 for r in rows if r["split"] == "val")
print(f"train={n_train} val={n_val}")
