#!/usr/bin/env python3
"""量 `NavDataset` 这个任务**自带**多少标签噪声 —— 决定准确率的天花板。

# 问题在哪

`nav_dataset.py:310-316` 抽干扰项的方式是：

    pool = [img for img in all_images if img["path"] != gt["path"]]
    sampled = random.sample(pool, 3)

`all_images` 是**整条轨迹的所有图**（`nav_dataset.py:309`，来自 `metadata_map`）。
所以干扰项**可以抽到比 Y 更靠后的点** —— 而轨迹是朝目标走的，
**更靠后 = 离目标更近**。那张图被标成"错"，正确答案却是更远的 `point_Y.png`。

`classify()`（`nav_dataset.py:360-372`）还会把 `p_idx > y_idx` 的正前视角
标成 **Memory Image**（前三个分支都不匹配，落到最后的兜底），
于是模型看到的是："这张明显更接近目标的图，是 Memory，而且是错的。"

**这不是 bug，是 SAGE 的设计。** 我们照抄它，但必须知道**噪声有多大** ——
它决定了"选对率"能到多少，也决定了 `lift_over_constant` 该拿多少当及格线。

# 怎么量（闭式，不用跑模型、不用读图）

对每个样本（seed + Y），
`n_pool` = 该 seed 的图总数 − 1，`n_late` = 属于 `p_idx > Y` 的图数，
则至少抽到一张「更靠后」的概率是超几何补：

    P(≥1 late) = 1 − C(n_pool − n_late, 3) / C(n_pool, 3)

再单独算**正前视角**的那一支（`late_center`）—— 那是最刺眼的一类：
沿专家路更靠前一步的正面照，被标成错。

# 用法

    python -m tools.stage_a.nav_label_noise --selftest --sage-root <SAGE>
    python -m tools.stage_a.nav_label_noise --sage-root <SAGE> \\
      --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --out noise.json

退出码恒 0 —— **这是体检不是闸门**，报数就行，不拦路。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys


def _import_navdataset(sage_root):
    """按文件路径加载 `nav_dataset.py`，绕开 `verl/__init__.py`（要 yaml/ray 一整套）。"""
    path = os.path.join(sage_root, "Evolution", "verl", "utils", "nav_dataset.py")
    if not os.path.isfile(path):
        raise RuntimeError("找不到 %s —— --sage-root 指对了吗？" % path)
    spec = importlib.util.spec_from_file_location("sage_nav_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sage_nav_dataset"] = mod
    spec.loader.exec_module(mod)
    return mod.NavDataset


def _comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def p_at_least_one(n_pool, n_bad, k=3):
    """从 n_pool 里不放回抽 k 个，至少抽到 1 个「坏」的概率。"""
    if n_pool <= 0 or n_bad <= 0:
        return 0.0
    if k >= n_pool:
        return 1.0
    return 1.0 - _comb(n_pool - n_bad, k) / _comb(n_pool, k)


def sample_noise(sample, k=3):
    """单个 NavDataset 样本的噪声概率。只用 `metadata_map` 的键，不碰图。"""
    y = sample["y_idx"]
    keys = list(sample["metadata_map"].keys())          # [(point_idx, filename), ...]
    gt_name = sample["y_images"]["center"]["name"]
    pool = [(p, f) for (p, f) in keys if not (p == y and f == gt_name)]
    n_pool = len(pool)
    n_late = sum(1 for p, _f in pool if p > y)
    # 正前视角 = 文件名里没有 _120 / _-120 / _left / _right
    n_late_center = sum(1 for p, f in pool
                        if p > y and not any(t in f for t in
                                             ("_120.png", "_-120.png",
                                              "_left.png", "_right.png")))
    return {"n_pool": n_pool, "n_late": n_late, "n_late_center": n_late_center,
            "p_late": p_at_least_one(n_pool, n_late, k),
            "p_late_center": p_at_least_one(n_pool, n_late_center, k),
            "y_idx": y, "target_idx": sample.get("target_idx", -1),
            "is_target": y == sample.get("target_idx", -1)}


def summarize(samples, k=3):
    rows = [sample_noise(s, k) for s in samples]
    n = len(rows)
    if not n:
        return {"n_samples": 0}
    mean = lambda key: round(sum(r[key] for r in rows) / n, 4)   # noqa: E731
    nz = [r for r in rows if r["n_late"] > 0]
    return {"n_samples": n,
            "mean_p_late": mean("p_late"),
            "mean_p_late_center": mean("p_late_center"),
            "frac_samples_with_any_late": round(len(nz) / n, 4),
            "mean_pool_size": mean("n_pool"),
            "mean_n_late": mean("n_late"),
            "frac_target_samples": round(
                sum(1 for r in rows if r["is_target"]) / n, 4)}


# ---------------------------------------------------------------------------
def _fake_sample(n_points, y, n_views=3):
    """造一个 metadata_map 与真实同构的假样本（键就是 (point_idx, filename)）。"""
    mm = {}
    for p in range(n_points):
        for suf in ("", "_120", "_-120")[:n_views]:
            mm[(p, "point_%d%s.png" % (p, suf))] = {"labels": "", "scene_graph": ""}
    return {"y_idx": y, "target_idx": n_points - 1, "metadata_map": mm,
            "y_images": {"center": {"name": "point_%d.png" % y}}}


def selftest(sage_root):
    ok = True
    NavDataset = _import_navdataset(sage_root)           # 确认能加载（与真读取器同源）

    first = sample_noise(_fake_sample(10, 1))            # Y=1：后面 8 个点全是「更靠后」
    last = sample_noise(_fake_sample(10, 9))             # Y=9（终点）：后面没有点
    mid = sample_noise(_fake_sample(10, 5))
    tiny = sample_noise(_fake_sample(2, 1))              # 只有 2 点：池子只剩 5 张

    checks = [
        ("NavDataset 能加载（与验收工具同源）", NavDataset is not None, "ok"),
        ("★ 终点样本没有「更靠后」的干扰项 ⇒ 噪声 0",
         last["n_late"] == 0 and last["p_late"] == 0.0, last["p_late"]),
        ("★ 轨迹早期样本几乎必然抽到更靠后的图",
         first["p_late"] > 0.95, first["p_late"]),
        ("中段样本介于两者之间",
         last["p_late"] < mid["p_late"] < first["p_late"], mid["p_late"]),
        ("正前视角那一支单独算且更小",
         0 < mid["p_late_center"] < mid["p_late"],
         (mid["p_late_center"], mid["p_late"])),
        ("池子大小 = 总图数 − 1", first["n_pool"] == 10 * 3 - 1, first["n_pool"]),
        ("k ≥ 池子大小时概率为 1", p_at_least_one(3, 1, 3) == 1.0, 1.0),
        ("没有坏图时概率为 0", p_at_least_one(29, 0, 3) == 0.0, 0.0),
        ("小轨迹也算得出来", tiny["n_pool"] == 5, tiny["n_pool"]),
        ("汇总不炸且字段齐",
         summarize([_fake_sample(10, i) for i in range(1, 10)])["n_samples"] == 9,
         summarize([_fake_sample(10, i) for i in range(1, 10)])["mean_p_late"]),
    ]
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sage-root", default=os.environ.get("SAGE_ROOT", ""))
    ap.add_argument("--data-root", default="")
    ap.add_argument("--k", type=int, default=3, help="干扰项个数（nav_dataset 里是 3）")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.sage_root:
        ap.error("需要 --sage-root（或设 SAGE_ROOT）")
    if a.selftest:
        return selftest(a.sage_root)
    if not a.data_root:
        ap.error("需要 --data-root（或 --selftest）")

    NavDataset = _import_navdataset(a.sage_root)
    out = {}
    for split in ("train", "val"):
        ds = NavDataset(a.data_root, tokenizer=None, processor=None, split=split)
        out[split] = summarize(ds.samples, a.k)
    print("=" * 84)
    print("任务自带标签噪声（干扰项抽到「沿专家路更靠后」的图的概率）")
    print("-" * 84)
    for split, r in out.items():
        if not r.get("n_samples"):
            print("  %-5s 无样本" % split)
            continue
        print("  %-5s 样本 %d ｜ **P(至少一个更靠后) = %.3f** ｜ 其中正前视角 %.3f"
              % (split, r["n_samples"], r["mean_p_late"], r["mean_p_late_center"]))
        print("        候选池均值 %.1f ｜ 更靠后的图均值 %.1f ｜ 目标点样本占比 %.3f"
              % (r["mean_pool_size"], r["mean_n_late"], r["frac_target_samples"]))
    print("-" * 84)
    ml = max((r.get("mean_p_late", 0.0) for r in out.values()), default=0.0)
    print("读法：这个概率越高，「正确答案其实不是最优图」的样本越多 ⇒ **选对率天花板越低**。")
    print("      它不是我们的 bug（`nav_dataset.py:310-316` 就是这么抽的），")
    print("      但 `lift_over_constant` 的及格线要按它来定，别拿 1.0 当目标。")
    if ml >= 0.8:
        print("⚠ 噪声很高（%.2f）：多数样本都含「更靠后」的干扰项。"
              "考虑把 `--step-m` 调大让轨迹变短，或向 PI 报备这是任务固有上限。" % ml)
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
