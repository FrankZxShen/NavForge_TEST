#!/usr/bin/env python3
"""直接用打了 choice_index 补丁的 NavDataset 采样，核对 ground_truth 里的
全局候选索引分布是否接近均匀（不需要真跑模型）。"""
import collections
import os
import random
import re
import sys

from verl.utils.nav_dataset import NavDataset
from transformers import AutoProcessor, AutoTokenizer

data_root = sys.argv[1]
n_draws = int(sys.argv[2]) if len(sys.argv) > 2 else 400
model_path = "/mnt/data/joey_tr/zhixuan/models/Qwen3-VL-2B-Instruct"

processor = AutoProcessor.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

ds = NavDataset(data_root, tokenizer=tokenizer, processor=processor, split="train", val_ratio=0.0)
print(f"n_samples={len(ds)}")

hist = collections.Counter()
kind_hist = collections.Counter()
n_ok = 0
random.seed(0)
idxs = [random.randrange(len(ds)) for _ in range(min(n_draws, len(ds) * 3))]
for i in idxs:
    if n_ok >= n_draws:
        break
    item = ds[i]
    gt = item.get("ground_truth", "")
    m = re.match(r"(Frontier|Memory) Image (\d+)", gt)
    if not m:
        continue
    kind, idx = m.group(1), int(m.group(2))
    hist[idx] += 1
    kind_hist[kind] += 1
    n_ok += 1

print("n_ok:", n_ok)
print("kind_hist:", dict(kind_hist))
print("gt_index_hist:", dict(sorted(hist.items())))
total = sum(hist.values())
if total:
    top = max(hist.values())
    print(f"top_index_share: {top/total:.4f}  (uniform expect ~{1/len(hist):.4f} over {len(hist)} indices)")
