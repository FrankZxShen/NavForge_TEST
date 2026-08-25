#!/usr/bin/env python3
"""卡 31 A2+A3 驱动：复用卡 30 的 16 栋 → 新 spec 验收 → 冻结执行体 → 统计。"""
import json, os, sys, glob, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.stage_a.knob_dsl_semantic import (
    SPEC, validate_spec, verify_on_product, verdict, rooms_of,
    pick_within_house_placebo, _norm_room_type, compile_to_holodeck_query,
    derive_placebo,
)
from tools.stage_a.knob_geo import make_geo
from tools.stage_a.category_names import canonical_category
from tools.stage_a.semantic_prior import group_of
from tools.stage_a.exp_knob_policy_2x3 import load_affinity, run_policy
from tools.stage_a.holodeck_export import export_house, to_pathfinder
from tools.stage_a.holodeck_rollout import build_episodes

HOUSE_DIRS = "/tmp/c30_work/gen_*/*/*.json"
WORK_DIR = "/tmp/c31_work"
os.makedirs(WORK_DIR, exist_ok=True)

# 加载冻结先验
TBL = json.load(open("tools/stage_a/data/semantic_affinity.json"))
LIFT = {}
for row in TBL.get("group_lift", []):
    LIFT[(row["T"], row["O"])] = row["lift"]

def load_prior(target_objects, rooms):
    """卡 30 的 load_frozen_prior 逻辑，适配 card 31 的 pick_within_house_placebo。"""
    out = {}
    for obj in set(target_objects):
        tg = group_of(obj)
        for room in set(rooms):
            rg = LIFT.get((room, tg))  # room→group lookup
            if rg is None:
                # 试试反向
                for (t, o), v in LIFT.items():
                    if o == tg:
                        out[(canonical_category(obj), canonical_category(room))] = v
            out[(canonical_category(obj), canonical_category(room))] = \
                LIFT.get((canonical_category(room), group_of(canonical_category(obj))),
                         LIFT.get((canonical_category(room), tg), 1.0))
    return out

# 简化：直接用语义亲近度
# prior[(obj_cat, room_cat)] = lift值
prior = {}
for (t, o), v in LIFT.items():
    prior[(t, o)] = v

# 读 spec
spec = dict(SPEC, geometry_arm="record")

# ===== A2: 验收 =====
print("=" * 60)
print("A2: 复用卡 30 的 16 栋，重跑验收（geometry_arm=record）")
print("=" * 60)

house_files = sorted(glob.glob(HOUSE_DIRS))
print(f"找到 {len(house_files)} 栋房子\n")

records = []
for hp in house_files:
    bname = os.path.basename(os.path.dirname(os.path.dirname(hp)))
    try:
        house = json.load(open(hp))
    except Exception:
        continue
    try:
        geo = make_geo(house, seed=0, target_category=spec["target_object"])
    except Exception as e:
        records.append({"house": bname, "ok": False, "failed": [f"geo: {e}"], "rank": None, "n_rooms": 0})
        continue

    checks = verify_on_product(spec, house, geo)
    ok, bad = verdict(checks)
    rt = rooms_of(house)
    gd = geo.get("geodesic_by_room", {})
    order = sorted(gd.items(), key=lambda kv: kv[1])
    rank = next((i for i, (rid, _d) in enumerate(order)
                 if _norm_room_type(rt.get(str(rid), "")) == "bathroom"), None)
    n_rooms = len(gd)

    # 同栋挑安慰剂
    placebo_obj, placebo_diag = pick_within_house_placebo(
        house, prior, spec["correct_room"], spec["distractor_room"],
        spec["target_object"])

    records.append({
        "house": bname, "ok": ok, "failed": bad, "rank": rank, "n_rooms": n_rooms,
        "placebo": placebo_obj, "placebo_diag": placebo_diag,
        "geo": geo, "house_path": hp,
    })

# 统计
n_ok = sum(1 for r in records if r["ok"])
n_total = len(records)
print(f"验收通过: {n_ok}/{n_total} ({100*n_ok//n_total}%)")
print(f"卡 30 通过率: 2/16 (12%)")
print()

fail_dist = collections.Counter()
for r in records:
    if not r["ok"] and r["failed"]:
        fail_dist[r["failed"][0]] += 1
print("失败原因分布:")
for k, v in fail_dist.most_common():
    print(f"  {k}: {v}")
print()

print("每栋 rank 与房间数:")
rank_dist = collections.Counter()
for r in records:
    if r["rank"] is not None:
        rank_dist[(r["rank"], r["n_rooms"])] += 1
        plac = r.get("placebo") or "-"
        status = "PASS" if r["ok"] else f"FAIL:{r['failed'][0] if r['failed'] else '?'}"
        print(f"  [{status}] rank={r['rank']}/{r['n_rooms']}  placebo={plac}  {r['house']}")

placebo_stats = collections.Counter()
for r in records:
    if r.get("placebo"):
        placebo_stats[r["placebo"]] += 1
print(f"\n同栋安慰剂分布（前10）:")
for k, v in placebo_stats.most_common(10):
    print(f"  {k}: {v} 栋")

# ===== A3: 冻结执行体 =====
print("\n" + "=" * 60)
print("A3: 冻结 _d13_v2safe，报四个计数")
print("=" * 60)

affinity, _sha = load_affinity()
all_results = []

for r in records:
    if not r["ok"]:
        continue
    hp = r["house_path"]
    house = json.load(open(hp))
    ex = export_house(house)
    pf0 = to_pathfinder(ex, seed=0)

    # Treatment: toilet
    eps_t = build_episodes(ex, pf0, n_per_house=240, seed=0)
    eps_t = [e for e in eps_t if canonical_category(e["category"]) == "toilet"][:8]

    # Placebo: within-house neutral object
    plac_obj = r.get("placebo")
    eps_p = []
    if plac_obj:
        eps_p = build_episodes(ex, pf0, n_per_house=240, seed=1)
        eps_p = [e for e in eps_p if canonical_category(e["category"]) == plac_obj][:8]

    def run_eps(eps, label):
        reached = budget_exhausted = exhausted_frontiers = stuck = 0
        spls = []
        steps_used = []
        for ep in eps:
            out = run_policy(pf0, ex, ep, float(ep["oracle_geodesic_m"]), "sem", affinity)
            # extract termination reason
            reason = out.get("terminal_reason", out.get("stop_reason", ""))
            if "reached" in str(reason).lower() or out.get("reached"):
                reached += 1
            elif "budget" in str(reason).lower():
                budget_exhausted += 1
            elif "frontier" in str(reason).lower() or "exhausted" in str(reason).lower():
                exhausted_frontiers += 1
            else:
                stuck += 1
            if out.get("spl") is not None:
                spls.append(float(out["spl"]))
            if out.get("steps") is not None:
                steps_used.append(float(out["steps"]))
        return {
            "label": label, "n_eps": len(eps),
            "reached": reached, "budget_exhausted": budget_exhausted,
            "exhausted_frontiers": exhausted_frontiers, "stuck": stuck,
            "spl_mean": float(np.mean(spls)) if spls else float("nan"),
            "spl_median": float(np.median(spls)) if spls else float("nan"),
            "spl_list": spls,
            "steps_median": float(np.median(steps_used)) if steps_used else float("nan"),
            "steps_ratio": float(np.median(steps_used) / 400) if steps_used else float("nan"),
        }

    t_stats = run_eps(eps_t, f"treatment(toilet)")
    p_stats = run_eps(eps_p, f"placebo({plac_obj})") if eps_p else None

    all_results.append({"house": r["house"], "rank": r["rank"], "n_rooms": r["n_rooms"],
                        "treatment": t_stats, "placebo": p_stats})

    print(f"\n{r['house']} (rank={r['rank']}/{r['n_rooms']})")
    for s in [t_stats] + ([p_stats] if p_stats else []):
        print(f"  {s['label']}: n={s['n_eps']} reached={s['reached']} "
              f"budget={s['budget_exhausted']} frontier={s['exhausted_frontiers']} "
              f"stuck={s['stuck']} SPL={s['spl_mean']:.3f} steps/400={s['steps_ratio']:.2f}")

# ===== 统计 =====
print("\n" + "=" * 60)
print("判据")
print("=" * 60)

if n_ok == 0 or all(r["treatment"]["n_eps"] == 0 for r in all_results):
    print("⚠ 没有足够数据。若 reached 接近 0，地板效应，停下回传。")
else:
    # cluster_bootstrap inline（避免 import run_card30_task2 时触发旧 API 依赖）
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

    # ① 同栋配对 B−C
    diffs = {}
    for r in all_results:
        b = r["house"]
        t_spl = r["treatment"]["spl_mean"]
        if r["placebo"] and not np.isnan(t_spl):
            p_spl = r["placebo"]["spl_mean"]
            if not np.isnan(p_spl):
                diffs[b] = t_spl - p_spl

    if len(diffs) >= 2:
        m, ci = cluster_bootstrap(diffs)
        print(f"判据① B−C (toilet − placebo): {m:.3f}  95%CI [{ci[0]:.3f}, {ci[1]:.3f}]")
        print(f"  ① 判定: {'✅ 过' if ci[0] < 0 and ci[1] < 0 else '❌ 不过'}")
    else:
        print(f"判据① B−C: 只有 {len(diffs)} 对有效配对，数据不足")

    # ② B−C 随 rank 增大
    ranks = []
    diffs_by_rank = []
    for r in all_results:
        b = r["house"]
        if b in diffs and r["rank"] is not None:
            ranks.append(r["rank"])
            diffs_by_rank.append(diffs[b])
    if len(ranks) >= 3:
        from numpy.polynomial import polynomial as P
        coef, _stats = P.polyfit(ranks, diffs_by_rank, 1, full=True)
        slope = coef[1] if len(coef) > 1 else float("nan")
        rng = np.random.RandomState(0)
        slopes = []
        for _ in range(2000):
            idx = rng.randint(len(ranks), size=len(ranks))
            try:
                c, _ = P.polyfit([ranks[i] for i in idx], [diffs_by_rank[i] for i in idx], 1, full=True)
                slopes.append(c[1] if len(c) > 1 else 0)
            except Exception:
                pass
        slope_ci = (np.percentile(slopes, 2.5), np.percentile(slopes, 97.5))
        print(f"判据② rank 回归斜率: {slope:.4f}  95%CI [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}]")
        print(f"  ② 判定: {'✅ 斜率>0 (rank越大效果越强)' if slope > 0 and slope_ci[0] > 0 else '⚠'}")
    else:
        print(f"判据②: 只有 {len(ranks)} 个 rank 数据点，数据不足")

    print("\n⏸ 判据③ A−C 阴性对照：A 臂定义待 PI 拍板")

print(f"\n总通过: {n_ok}/{n_total}")
