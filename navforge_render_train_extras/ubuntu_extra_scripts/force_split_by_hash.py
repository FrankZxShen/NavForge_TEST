#!/usr/bin/env python3
"""不改 SAGE：给 CG-DATA-HD-train / CG-DATA-HD-val 的 eps 目录改名，
让 NavDataset 内部按 md5(eps_dir) 算出的 hash 落在同一个共享 val_ratio
阈值的正确一侧——train 目录全部落 train 侧，val 目录全部落 val 侧。

nav_dataset.py 的判据（原样抄）：
    hash_val = int(hashlib.md5(eps_dir.encode()).hexdigest(), 16)
    is_val = (hash_val % 10000)/10000.0 < val_ratio
    split=='train' 保留 not is_val；split=='val' 保留 is_val
"""
import hashlib
import os
import sys

WORK = os.environ["WORK"]
THRESHOLD = 0.5  # 与训练时 data.val_ratio=0.5 配套


def norm_hash(name):
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    return (h % 10000) / 10000.0


def force(root, want_is_val):
    n_renamed = 0
    n_ok = 0
    for eps_dir in sorted(os.listdir(root)):
        path = os.path.join(root, eps_dir)
        if not os.path.isdir(path):
            continue
        name = eps_dir
        tries = 0
        while (norm_hash(name) < THRESHOLD) != want_is_val:
            tries += 1
            name = f"{eps_dir}__r{tries}"
            if tries > 10000:
                raise RuntimeError(f"couldn't satisfy hash condition for {eps_dir}")
        if name != eps_dir:
            os.rename(path, os.path.join(root, name))
            n_renamed += 1
        n_ok += 1
    return n_ok, n_renamed


train_root = os.path.join(WORK, "CG-DATA-HD-train")
val_root = os.path.join(WORK, "CG-DATA-HD-val")

# train 目录：要 is_val=False（hash >= THRESHOLD）才会被 split='train' 保留
n_ok, n_ren = force(train_root, want_is_val=False)
print(f"train: {n_ok} eps, renamed {n_ren}")

# val 目录：要 is_val=True（hash < THRESHOLD）才会被 split='val' 保留
n_ok, n_ren = force(val_root, want_is_val=True)
print(f"val: {n_ok} eps, renamed {n_ren}")
