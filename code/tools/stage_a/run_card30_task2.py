#!/usr/bin/env python3
"""卡 30 Task 2 驱动：造 2×2 各 3 栋 → 验收（拒绝采样 near/far）→ 冻结 `_d13_v2safe` → 报 SPL。

用法（szxnzero，code/ 目录）：
    python -m tools.stage_a.run_card30_task2 --work /tmp/c30_work \
      --n-per-cell 3 [--n-draw 8] [--workers 8] [--seed 0]
    python -m tools.stage_a.run_card30_task2 --emit-queries

流程：
  1. 造房 —— 8-16 路并发生成（ThreadPoolExecutor），每条语义 query × 几何臂
             调 Holodeck main.py。Holodeck 内置 room 生成重试（红线已由 PI 解除）。
  2. 验收 —— 串行（numpy/sage 不友好线程），geo + verify_on_product
  3. 冻结 π —— `_d13_v2safe`（FROZEN）跑 SPL
  4. 统计 —— 建筑级 cluster bootstrap
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .exp_knob_policy_2x3 import load_affinity, run_policy
from .holodeck_export import export_house, to_pathfinder
from .holodeck_rollout import build_episodes
from .knob_dsl_semantic import (SPEC, _norm_room_type, compile_to_holodeck_query,
                                derive_placebo, load_frozen_prior, rooms_of,
                                validate_spec, verify_on_product, verdict)
from .knob_geo import make_geo

HOLODECK_ROOT = "/workdir/szx/navforge_work/Holodeck"
HOLODECK_MAIN = os.path.join(HOLODECK_ROOT, "ai2holodeck/main.py")
HOLODECK_PYTHON = "/workdir/anaconda3/envs/holodeck/bin/python"
OBJAVERSE_ASSETS_DIR = "/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets"
CRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "credentials.json")

ARMS = {"treatment": "toilet", "placebo": "cabinet"}


def _ensure_llm_env():
    """保证 Holodeck 子进程拿到 DeepSeek 环境变量。"""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        path = os.path.normpath(CRED_FILE)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    prov = (json.load(fh).get("providers") or {}).get("deepseek") or {}
                v = (prov.get("api_key") or "").strip()
                if v and v != "__PASTE_KEY_HERE__":
                    os.environ["DEEPSEEK_API_KEY"] = v
            except Exception as e:                              # noqa: BLE001
                print("[c30] 读 credentials.json 失败: %s" % e)
    os.environ.setdefault("HOLODECK_LLM_BACKEND", "deepseek")
    os.environ.setdefault("HOLODECK_LLM_MODEL", "deepseek-chat")
    os.environ.setdefault("HOLODECK_LLM_TEMPERATURE", "0.3")
    # PyTorch 默认开满核线程，Holodeck 子进程会撑到 262 线程 → futex 死锁
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("[c30] 没有 DEEPSEEK_API_KEY", file=sys.stderr)


def treatment_query():
    return compile_to_holodeck_query(validate_spec(SPEC, None))


def placebo_query():
    prior = load_frozen_prior(["toilet", "cabinet"], ["bathroom", "bedroom"])
    spec = validate_spec(SPEC, prior)
    return compile_to_holodeck_query(derive_placebo(spec, "cabinet", prior))


# ---------------------------------------------------------------------------
# 生成（Holodeck 内置 room 重试，驱动不再重试）
# ---------------------------------------------------------------------------
def _build_env():
    env = dict(os.environ)
    env.setdefault("OBJAVERSE_ASSETS_DIR", OBJAVERSE_ASSETS_DIR)
    env["PYTHONPATH"] = HOLODECK_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return env


def generate_one(query, save_dir, arm, seed, n):
    """调 Holodeck 生成一栋（Holodeck 内部已含 room 生成重试），返回 (house_path, ok) 或 (None, False)。

    ⚠ stdout/stderr 写文件而非 PIPE：Holodeck 输出大量日志，PIPE 缓冲区（64KB）满会死锁。
    """
    out_dir = os.path.join(save_dir, "gen_%s_%s_%02d" % (arm, seed, n))
    os.makedirs(out_dir, exist_ok=True)
    env = _build_env()
    log_file = os.path.join(out_dir, "_holodeck.log")
    cmd = [HOLODECK_PYTHON, HOLODECK_MAIN, "--mode", "generate_single_scene",
           "--query", query, "--save_dir", out_dir]
    try:
        with open(log_file, "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=1800)
    except subprocess.TimeoutExpired:
        print("  [%s/%s/%02d] timeout" % (arm, seed, n))
        return None, False
    if proc.returncode != 0:
        err = ""
        try:
            with open(log_file, "r", encoding="utf-8") as fh:
                err = fh.read()[-300:].replace("\n", " ")
        except Exception:                 # noqa: BLE001
            pass
        print("  [%s/%s/%02d] FAIL %s" % (arm, seed, n, err))
        return None, False
    hits = sorted(glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True))
    if hits:
        return hits[0], True
    err = ""
    try:
        with open(log_file, "r", encoding="utf-8") as fh:
            err = fh.read()[-300:].replace("\n", " ")
    except Exception:                     # noqa: BLE001
        pass
    print("  [%s/%s/%02d] empty %s" % (arm, seed, n, err))
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)
    return None, False


# ---------------------------------------------------------------------------
# 验收 & 策略
# ---------------------------------------------------------------------------
def verify_house(house_path, spec, seed=0, target="toilet"):
    with open(house_path, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    try:
        geo = make_geo(house, seed=seed, target_category=target)
    except Exception as e:                                      # noqa: BLE001
        return False, ["geo 失败: %s" % e], None, {}
    checks = verify_on_product(spec, house, geo)
    ok, bad = verdict(checks)
    gd = geo["geodesic_by_room"]
    rt = rooms_of(house)
    order = sorted(gd.items(), key=lambda kv: kv[1])
    rank = next((i for i, (rid, _d) in enumerate(order)
                 if _norm_room_type(rt.get(str(rid), "")) == "bathroom"), None)
    return ok, bad, rank, gd


def run_policy_house(house_path, target, seed=0, n_per_house=8):
    with open(house_path, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    affinity, _sha = load_affinity()
    ex = export_house(house)
    pf0 = to_pathfinder(ex, seed=seed)
    eps = build_episodes(ex, pf0, n_per_house=max(n_per_house * 30, 60), seed=seed)
    eps = [e for e in eps if e["category"] == target][:n_per_house]
    if not eps:
        return float("nan")
    spls = []
    for ep in eps:
        out = run_policy(pf0, ex, ep, float(ep["oracle_geodesic_m"]), "sem", affinity)
        if out.get("spl") is not None:
            spls.append(float(out["spl"]))
    return float(np.mean(spls)) if spls else float("nan")


def cluster_bootstrap(values_by_bld, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    blds = sorted(values_by_bld)
    vals = np.asarray([values_by_bld[b] for b in blds], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return float("nan"), (float("nan"), float("nan"))
    means = [np.mean(vals[rng.randint(len(vals), size=len(vals))])
             for _ in range(n_boot)]
    return float(np.mean(vals)), (float(np.percentile(means, 2.5)),
                                  float(np.percentile(means, 97.5)))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="/tmp/c30_work")
    ap.add_argument("--n-per-cell", type=int, default=3)
    ap.add_argument("--n-draw", type=int, default=8,
                    help="每臂（treatment/placebo）先造几栋再筛")
    ap.add_argument("--workers", type=int, default=8,
                    help="并发生成 worker 数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emit-queries", action="store_true")
    a = ap.parse_args()

    _ensure_llm_env()
    q_t, q_c = treatment_query(), placebo_query()
    if a.emit_queries:
        print("treatment:", q_t)
        print("placebo  :", q_c)
        return 0

    os.makedirs(a.work, exist_ok=True)
    print("treatment:", q_t)
    print("placebo  :", q_c)
    print("workers : %d ｜ n-draw : %d ｜ model : %s"
          % (a.workers, a.n_draw, os.environ.get("HOLODECK_LLM_MODEL", "?")))
    prior = load_frozen_prior(["toilet", "cabinet"], ["bathroom", "bedroom"])
    spec = validate_spec(SPEC, prior)

    # ---- 1 并发生成 ----
    t0 = time.monotonic()
    jobs = []
    for arm, target in ARMS.items():
        query = q_t if arm == "treatment" else q_c
        for n in range(a.n_draw):
            jobs.append((arm, target, query, n, a.seed + n))

    print("\n=== 并发生成 %d 栋（%d workers）===" % (len(jobs), a.workers))
    gen_results = {}  # (arm, n) → house_path
    n_ok = 0
    n_fail = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = {
            ex.submit(generate_one, q, a.work, arm, s, n): (arm, s, n)
            for arm, _target, q, n, s in jobs
        }
        for fut in as_completed(futures):
            arm, s, n = futures[fut]
            hp, ok = fut.result()
            if hp:
                gen_results[(arm, n)] = hp
                n_ok += 1
            else:
                n_fail += 1
    t_gen = time.monotonic() - t0
    print("\n生成完成：%d 成功 / %d 失败，耗时 %.0f 秒 (%.1f 分钟)"
          % (n_ok, n_fail, t_gen, t_gen / 60))

    # ---- 2 验收（串行）----
    print("\n=== 验收 ===")
    records = []
    cells = {}
    for (arm, n), hp in sorted(gen_results.items()):
        target = ARMS[arm]
        ok, bad, rank, gd = verify_house(hp, spec, a.seed, target)
        geo_arm = "near" if rank == 0 else (
            "far" if rank is not None and rank == len(gd) - 1 else "other")
        records.append({"house": os.path.basename(hp), "arm": arm,
                        "geo_arm": geo_arm, "rank": rank, "ok": ok,
                        "failed": bad})
        if ok and geo_arm in ("near", "far"):
            cells.setdefault((arm, geo_arm), []).append(hp)
        status = "PASS" if ok else ("FAIL:" + (bad[0] if bad else "?"))
        print("  [%s] %-9s %-5s rank=%s  %s"
              % (status, arm, geo_arm, rank, os.path.basename(hp)))

    for k in list(cells):
        cells[k] = cells[k][:a.n_per_cell]
    n_total = len(records)
    n_accepted = sum(len(v) for v in cells.values())
    print("\n造了 %d 栋，验收通过 %d 栋，拒绝率 %.0f%%"
          % (n_total, n_accepted, 100 * (1 - n_accepted / max(n_total, 1))))
    print("几何臂自然分布:", dict(Counter((r["arm"], r["geo_arm"]) for r in records)))
    fail_dist = Counter()
    for r in records:
        if not r["ok"] and r["failed"]:
            fail_dist[r["failed"][0]] += 1
    print("验收失败原因分布:", dict(fail_dist))

    # ---- 3 冻结 _d13_v2safe ----
    print("\n=== 冻结 _d13_v2safe ===")
    spl = {}
    for (arm, geo_arm), hps in sorted(cells.items()):
        for hp in hps:
            b = os.path.basename(hp)
            v = run_policy_house(hp, ARMS[arm], a.seed)
            spl[(arm, geo_arm, b)] = v
            print("  %-9s %-5s %-36s SPL=%.3f" % (arm, geo_arm, b, v))

    # ---- 4 统计 ----
    def bld_mean(arm, geo=None):
        return {k[2]: v for k, v in spl.items()
                if k[0] == arm and (geo is None or k[1] == geo)}

    print("\n=== 判据 ===")
    if len(spl) == 0:
        print("⚠ 没有足够数据做统计。")
        return 1

    for (arm, geo, b), v in sorted(spl.items()):
        print("  SPL %-9s %-5s %-36s %.3f" % (arm, geo, b, v))

    b_ci = cluster_bootstrap(bld_mean("treatment"))
    c_ci = cluster_bootstrap(bld_mean("placebo"))
    diff = {b: spl.get(("treatment", geo, b), float("nan")) -
            spl.get(("placebo", geo, b), float("nan"))
            for geo in ("near", "far") for b in
            {k[2] for k in spl if k[1] == geo}}
    m, ci = cluster_bootstrap(diff)
    print("\n判据① B−C：均值 %.3f ｜ 95%% CI [%.3f, %.3f]" % (m, ci[0], ci[1]))
    criterion1 = (ci[0] < 0 and ci[1] < 0) if not np.isnan(ci[0]) else None
    print("  ① 判定：%s（CI 不跨 0 且方向为负）" % (
        "✅ 过" if criterion1 else ("❌ 不过" if criterion1 is False else "⚠ 数据不足")))

    near_d = {b: spl[("treatment", "near", b)] - spl[("placebo", "near", b)]
              for b in {k[2] for k in spl if k[1] == "near"}
              if ("treatment", "near", b) in spl and ("placebo", "near", b) in spl}
    far_d = {b: spl[("treatment", "far", b)] - spl[("placebo", "far", b)]
             for b in {k[2] for k in spl if k[1] == "far"}
             if ("treatment", "far", b) in spl and ("placebo", "far", b) in spl}
    mn, cn = cluster_bootstrap(near_d)
    mf, cf = cluster_bootstrap(far_d)
    print("判据② far |B−C| = %.3f ｜ near |B−C| = %.3f" % (abs(mf), abs(mn)))
    criterion2 = (abs(mf) > abs(mn)) if not np.isnan(mf) else None
    print("  ② 判定：%s（far > near）" % (
        "✅ 过" if criterion2 else ("❌ 不过（几何臂可砍）" if criterion2 is False else "⚠ 数据不足")))

    print("\n⏸ 判据③ A−C 阴性对照：A 臂定义待 PI 拍板（本卡 2×2 表无 A 列）。")
    print("   改动必须发生在看数据之前，且按卡 5 披露时间。")

    t_total = time.monotonic() - t0
    print("\n总耗时 %.0f 秒 (%.1f 分钟)" % (t_total, t_total / 60))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
