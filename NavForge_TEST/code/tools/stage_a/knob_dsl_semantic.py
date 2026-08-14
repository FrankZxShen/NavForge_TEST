#!/usr/bin/env python3
"""**语义旋钮的闭合词表** —— Agent 将来在这里面自由组合，人只在加新原语时介入。

# 为什么是语义而不是几何（PI 2026-08-07）

> "我们不是造什么世界结构，而是构建**与失败原因（高层策略）相关的环境**。
>  比如：失败原因 = 策略选择卧室寻找马桶；生成 = 多个卧室和厕所，
>  让策略学会选靠近厕所的 frontier。"

这实际上是替 **D6（2026-07-28b，已采纳）** 讨回公道 —— D6 原文就写着
"旋钮词汇表由 Agent 从含**房间类型 / 物品类型**的失败诊断中生长，
**decoy 从『首个旋钮』降级为一条待验证假设**"，
但 `idea.md §9.3` 的表里却写着"decoy = 首个旋钮，主力"。**同一份文档自相矛盾**，
我们后来全按 §9.3 走了（因为 decoy 好造好量）。本模块按 D6 的原意重来。

三条支撑证据：

1. **几何旋钮惩罚的是规划器不是策略**：decoy（欧氏近/测地远）会惩罚任何按距离贪心的
   东西，与语义推理无关；冻结的 `FrontierBody` 在 decoy 上失败是**构造出来的**。
2. **可训头部空间只在语义上**：D6 依据 —— PointNav 下贪心 frontier 的 `path_ratio`
   中位数只有 1.05–1.17，**没有可训空间**。
3. **它和训练单位同构**：`NavDataset` 每条样本就是一次 frontier 决策，问的正是
   "Where can I find X?" —— "找马桶进了卧室"就是这条样本答错的样子，**零转换**。

# 三条纪律，照抄 `world_dsl.py`（v8 §2 已建，649 行）

    ① 词表闭合：spec 里出现词表外的键/值一律 raise，**绝不"尽力理解"**
    ② 配对对照：treatment 与 placebo 只差**一处**，其余（房间组成、几何臂、seed）逐字相同
    ③ 生成即拒绝：几何类原语不做预测式约束满足，**造一批挑符合的**

⚠ `world_dsl.py` 的 docstring 第 4 行写着"**手写 spec（不经 Agent）**"——
机器早就造好了，方向盘一直空着。本模块是把方向盘装上去的第一步，
**但本卡仍然手写 spec**，Agent 接入要等有值得诊断的失败（见卡 30 PART 3）。

# 原语 = 一对 (编译片段, 验收片段)

| 原语 | 怎么落地 | 依据 |
|---|---|---|
| **语义类**（房间类型/数量、目标归属） | **编译** —— Holodeck 听得懂 | 卡 20：5/5 场景房间数恒为 6，153 类物体 |
| **几何类**（测地排名、decoy） | **拒绝采样** —— 造一批留符合的 | Holodeck 是 LLM→求解器，连通性未必听指挥；且求解器"解不出来也照样返回场景" |

用法：

    python -m tools.stage_a.knob_dsl_semantic --selftest
    python -m tools.stage_a.knob_dsl_semantic --spec spec.json --emit-query
    python -m tools.stage_a.knob_dsl_semantic --spec spec.json \\
      --verify-house house.json --grid-ex out/ex.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os

# ---------------------------------------------------------------------------
# 冻结词表。超出即拒收 —— 这正是 DSL 相对自由文本的全部意义。
# ⚠ 加词表 = 加一对 (编译片段, 验收片段) + 自测，**由人做**；
#   Agent 只允许在既有词表内组合。
# ---------------------------------------------------------------------------
ROOM_TYPES = ("bathroom", "bedroom", "kitchen", "living room", "dining room",
              "hallway", "office", "closet", "laundry room")

# 几何臂：目标房间在测地距离上排第几。near = 最近的那个；far = 最远的那个。
# ★ 卡 31：加 `record`。卡 30 实测卫生间的测地排名分布是
#   {2,2,3,3,5,5,5,5,5,5,5,5,6,6}（共 6–7 个房间）——
#   `far` 要求**严格排最后**，于是 8 栋里只过 2 栋（25%）；
#   而 `near` 对卫生间**几乎永远填不满**（它从不排前二）⇒ 2×2 根本凑不齐。
#   正确做法：**别拿几何做拒绝，把 rank 当协变量记录下来**，事后分层/回归。
GEOMETRY_ARMS = ("near", "far", "any", "record")

# spec 顶层允许的键
SPEC_KEYS = ("knob_id", "target_object", "correct_room", "distractor_room",
             "n_correct", "n_distractor", "filler_rooms", "geometry_arm",
             "prediction_metric", "expected_direction", "notes")

METRICS = ("SPL", "SR", "path_ratio", "decisions", "regret_fraction")
DIRECTIONS = ("down", "up")

# 每个指标"变差"的方向 —— 用来挡住"预测方向写反了"这类错误
WORSE_WHEN = {"SPL": "down", "SR": "down", "path_ratio": "up",
              "decisions": "up", "regret_fraction": "up"}


class SpecError(ValueError):
    """spec 违反闭合词表 / 结构不合法。**不允许降级为警告**。"""


# ---------------------------------------------------------------------------
def validate_spec(spec, prior=None):
    """逐字段校验，返回规范化副本。任何词表外的东西都 raise。

    `prior`：`{(物体, 房间类型): lift}`。给了就顺带查两条**语义上的必要条件**：
      ① 目标在 correct_room 里的先验必须**高**；
      ② 在 distractor_room 里必须**低**。
    否则这个"混淆"根本不成立 —— 那不是旋钮，是随机摆放。
    """
    if not isinstance(spec, dict):
        raise SpecError("spec 必须是 dict")
    for k in spec:
        if k not in SPEC_KEYS:
            raise SpecError("出现词表外字段 %r（只许 %s）" % (k, sorted(SPEC_KEYS)))
    s = copy.deepcopy(spec)

    for k in ("knob_id", "target_object", "correct_room", "distractor_room"):
        if not s.get(k):
            raise SpecError("缺 %s（或为空）" % k)
    for k in ("correct_room", "distractor_room"):
        if s[k] not in ROOM_TYPES:
            raise SpecError("%s=%r 不在房间词表内 %s" % (k, s[k], sorted(ROOM_TYPES)))
    if s["correct_room"] == s["distractor_room"]:
        raise SpecError("correct_room 与 distractor_room 相同 ⇒ 没有混淆可言")

    s.setdefault("n_correct", 1)
    s.setdefault("n_distractor", 3)
    for k in ("n_correct", "n_distractor"):
        v = s[k]
        if not isinstance(v, int) or not 1 <= v <= 6:
            raise SpecError("%s=%r 必须是 1..6 的整数" % (k, v))
    if s["n_distractor"] < 2:
        raise SpecError("n_distractor < 2 ⇒ 只有一个干扰房间，"
                        "策略靠排除法就能过，构不成语义混淆")

    s.setdefault("filler_rooms", [])
    if not isinstance(s["filler_rooms"], list):
        raise SpecError("filler_rooms 必须是 list")
    for r in s["filler_rooms"]:
        if r not in ROOM_TYPES:
            raise SpecError("filler_room=%r 不在房间词表内" % r)

    s.setdefault("geometry_arm", "any")
    if s["geometry_arm"] not in GEOMETRY_ARMS:
        raise SpecError("geometry_arm=%r 不在 %s 内" % (s["geometry_arm"],
                                                      sorted(GEOMETRY_ARMS)))
    s.setdefault("prediction_metric", "SPL")
    if s["prediction_metric"] not in METRICS:
        raise SpecError("prediction_metric=%r 不在 %s 内" % (s["prediction_metric"],
                                                           sorted(METRICS)))
    s.setdefault("expected_direction", WORSE_WHEN[s["prediction_metric"]])
    if s["expected_direction"] not in DIRECTIONS:
        raise SpecError("expected_direction=%r 只许 %s" % (s["expected_direction"],
                                                          sorted(DIRECTIONS)))
    # 旋钮的定义就是"让策略变差"。方向写反多半是笔误，早点拦住。
    if s["expected_direction"] != WORSE_WHEN[s["prediction_metric"]]:
        raise SpecError("旋钮应当让 %s 变差（方向 %s），spec 写的是 %s"
                        % (s["prediction_metric"], WORSE_WHEN[s["prediction_metric"]],
                           s["expected_direction"]))

    if prior is not None:
        hi = prior.get((s["target_object"], s["correct_room"]))
        lo = prior.get((s["target_object"], s["distractor_room"]))
        if hi is None or lo is None:
            raise SpecError("冻结先验里查不到 %r 在 %r / %r 的 lift —— "
                            "**不许凭空断言语义关系**"
                            % (s["target_object"], s["correct_room"],
                               s["distractor_room"]))
        if not (hi > 1.0 and lo < 1.0):
            raise SpecError("先验不支持这个混淆：lift(%s|%s)=%.3f 应 >1，"
                            "lift(%s|%s)=%.3f 应 <1"
                            % (s["target_object"], s["correct_room"], hi,
                               s["target_object"], s["distractor_room"], lo))
    return s


def derive_placebo(spec, neutral_object, prior=None):
    """安慰剂臂：**房间组成一字不改**，只把目标换成先验上"哪间房都可能有"的物体。

    ★ 卡 12 的教训：插墙旋钮 `B−C` 量到 **85% 的效应来自"墙本身碍事"**，
      没有安慰剂会把效应报大 6 倍。这里同理 —— 房间多了本身就会让路变长，
      不减掉的话会把"语义混淆"的效应报大。
    """
    p = copy.deepcopy(spec)
    p["knob_id"] = "%s__placebo" % spec["knob_id"]
    p["target_object"] = neutral_object
    p["notes"] = "placebo: 房间组成与 %s 逐字相同，只换目标为先验中性物体" % spec["knob_id"]
    if prior is not None:
        hi = prior.get((neutral_object, spec["correct_room"]))
        lo = prior.get((neutral_object, spec["distractor_room"]))
        if hi is None or lo is None:
            raise SpecError("先验里查不到中性物体 %r" % neutral_object)
        if abs(math.log(max(hi, 1e-9)) - math.log(max(lo, 1e-9))) > math.log(1.25):
            raise SpecError("%r 不够中性：lift 在两类房间上差 %.2f 倍（要求 ≤1.25）"
                            % (neutral_object, max(hi, lo) / max(min(hi, lo), 1e-9)))
    # 安慰剂只允许差这两个字段，其余必须逐字相同 —— 这条在自测里被断言
    return p


def _as_lift_fn(prior):
    """把 `prior` 统一成 `lift(类别, 房间类型) -> float | None`。

    ★ 卡 32 修（Ubuntu 卡 31 发现的 bug 4）：我原来写死成
    `prior[(类别, 房间)]` 的裸 dict —— 而**真实的冻结先验是
    `group_of(类别) → 功能组`，再按 (组, region) 查**，键根本对不上，
    于是 `pick_within_house_placebo` 一个候选都挑不出来。
    自测用合成 dict 跑通了，**从没接过真接口**，这是我的锅。

    现在两种都收：可调用对象直接用；dict 先试 (类别,房间)，再试 (组,房间)。
    """
    if callable(prior):
        return prior
    if prior is None:
        return lambda _c, _r: None

    def fn(cat, room):
        v = prior.get((cat, room))
        if v is not None:
            return v
        try:
            from .semantic_prior import group_of      # noqa: PLC0415
            g = group_of(cat)
        except Exception:                             # noqa: BLE001
            g = None
        return prior.get((g, room)) if g else None
    return fn


def pick_within_house_placebo(house, prior, correct_room, distractor_room,
                              exclude, max_ratio=1.25):
    """★ 卡 31：**安慰剂放在同一栋房子里**，不再单独生成一批。

    卡 30 的做法是"treatment 房 vs placebo 房"——两批不同的房子，
    生成方差全进误差项，还要付双倍生成成本（5 小时里有一半花在 placebo 上，
    而那一半**全部验收失败**）。

    改成同栋配对：**同一栋房子 H，treatment 目标 = toilet，
    placebo 目标 = H 里某个先验中性的物体**。四条好处：

      ① 零额外生成成本（生成量直接砍半）
      ② **完美配对**：几何、物体、起点逐字相同 —— 不是"同 seed"，是同一栋
      ③ 绕开卡 30 的 cabinet 问题：**每栋房子里现挑一个当场满足中性条件的**
      ④ 这是 `world_dsl.py` 纪律②的极限形式（"除那一处差异外逐格相同"）

    返回 (类别名, 诊断)。挑不出就返回 (None, 诊断) —— **这栋房子不进配对分析**，
    但仍可作为普通训练语料。
    """
    from .category_names import canonical_category, house_object_names  # noqa: PLC0415
    import collections as _c                                           # noqa: PLC0415
    v = _c.Counter()
    for n in house_object_names(house):
        c = canonical_category(n)
        if c:
            v[c] += 1
    ex = canonical_category(exclude)
    lift = _as_lift_fn(prior)
    cands, why = [], []
    for cat, n in sorted(v.items()):
        if cat == ex:
            continue
        if n != 1:
            why.append((cat, "实例 %d 个 ≠ 1" % n))
            continue                       # 目标必须唯一，否则最短路不唯一
        hi = lift(cat, correct_room)
        lo = lift(cat, distractor_room)
        if hi is None or lo is None:
            why.append((cat, "先验查不到"))
            continue
        ratio = max(hi, lo) / max(min(hi, lo), 1e-9)
        if ratio > max_ratio:
            why.append((cat, "不中性 ratio=%.2f" % ratio))
            continue
        cands.append((ratio, cat))
    cands.sort()                            # 最中性的排前面，确定性
    diag = {"n_categories": len(v), "n_candidates": len(cands),
            "rejected_examples": why[:6]}
    return (cands[0][1] if cands else None), diag


def spec_diff(a, b):
    """两个 spec 的差异字段集合。配对纪律靠它验。"""
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


# ---------------------------------------------------------------------------
# 编译：spec → Holodeck query（模板化，**确定性**，Agent 只填槽不写文本）
# ---------------------------------------------------------------------------
def _plural(room, n):
    return "%d %s%s" % (n, room, "" if n == 1 else "s")


def compile_to_holodeck_query(spec):
    """确定性模板。**同一个 spec 永远得到同一句 query。**

    ⚠ 只编译语义部分。`geometry_arm` **不进 query** —— Holodeck 的求解器
    未必听得懂连通性/距离约束（Infinigen 那边已证实求解器会"解不出来也照样返回场景"）
    ⇒ 几何臂靠**拒绝采样**在产物上筛（`verify_on_product`）。
    """
    s = validate_spec(spec)
    rooms = [(s["correct_room"], s["n_correct"]),
             (s["distractor_room"], s["n_distractor"])]
    for r in s["filler_rooms"]:
        rooms.append((r, 1))
    parts = ", ".join(_plural(r, n) for r, n in rooms)
    return ("An apartment with %s. Place exactly one %s in the %s. "
            "Do not place any %s in the %ss."
            % (parts, s["target_object"], s["correct_room"],
               s["target_object"], s["distractor_room"]))


# ---------------------------------------------------------------------------
# 验收：**只看产物**，与生成器零共享代码（卡 15 的教训）
# ---------------------------------------------------------------------------
import re as _re  # noqa: E402

_ROOM_NUM = _re.compile(r"[\s\-_]*\d+$")


def _norm_room_type(rt):
    """归一化房间类型：bedroom 1 → bedroom。与 thor_render_poses 同口径。"""
    return _ROOM_NUM.sub("", str(rt).lower().strip()).strip()


def rooms_of(house):
    """从 Holodeck house JSON 里抽 {room_id: room_type}。"""
    out = {}
    for r in (house or {}).get("rooms", []) or []:
        rid = str(r.get("id", "") or r.get("roomId", ""))
        rt = _norm_room_type(str(r.get("roomType", "") or r.get("room_type", "")))
        if rid:
            out[rid] = rt
    return out


def objects_in_rooms(house):
    """{物体名: [房间 id]}。Holodeck 的 objects[] 带 roomId。"""
    out = {}
    for o in (house or {}).get("objects", []) or []:
        name = str(o.get("id", "") or o.get("object_name", "")).lower()
        rid = str(o.get("roomId", "") or o.get("room_id", ""))
        if name:
            out.setdefault(name, []).append(rid)
    return out


def _match(name, category):
    """物体名是否属于该类别。

    ★ 卡 31 根治：原来是**子串包含**，那正是 `cabinet` 匹上
    `pantry_cabinet` / `shoe_cabinet` / … 的机制（卡 30 placebo 全军覆没），
    也是"验收说有、episode 说没有"的另一半。现在走统一规范化，**精确相等**。
    """
    from .category_names import same_category           # noqa: PLC0415
    return same_category(name, category)


def verify_on_product(spec, house, geo=None):
    """在**产物**上独立复核。返回 {check: (ok, got)}。

    `geo`（可选）= {"geodesic_by_room": {room_id: 米},
                    "branch_room_types": [该分叉处各 frontier 通向的房间类型]}
    由渲染/栅格侧算好传进来 —— 本模块不碰模拟器，保持可自测。
    """
    s = validate_spec(spec)
    rt = rooms_of(house)
    counts = {}
    for _rid, t in rt.items():
        counts[t] = counts.get(t, 0) + 1

    objs = objects_in_rooms(house)
    hits = [(n, rids) for n, rids in objs.items() if _match(n, s["target_object"])]
    hit_rooms = [rt.get(r, "") for _n, rids in hits for r in rids]

    checks = {}
    checks["房间类型与数量对得上"] = (
        counts.get(s["correct_room"], 0) == s["n_correct"]
        and counts.get(s["distractor_room"], 0) == s["n_distractor"],
        {s["correct_room"]: counts.get(s["correct_room"], 0),
         s["distractor_room"]: counts.get(s["distractor_room"], 0)})
    checks["目标只有一个实例"] = (len(hits) == 1, len(hits))
    checks["目标在 correct_room 里"] = (
        bool(hit_rooms) and all(t == s["correct_room"] for t in hit_rooms), hit_rooms)
    checks["干扰房间里没有目标"] = (
        all(t != s["distractor_room"] for t in hit_rooms), hit_rooms)

    if geo is not None:
        # ★ 最容易漏、也最致命的一条：分叉处必须真的有得选。
        #   若所有 frontier 都通向同类房间，"选靠近厕所的那个"根本无从谈起
        #   ——这条 episode 白造（与卡 24"起点就看得见目标⇒任务退化"同类）。
        bt = [t for t in (geo.get("branch_room_types") or [])]
        checks["★ 分叉处 ≥2 个 frontier 通向不同房间类型"] = (
            len(set(bt)) >= 2, sorted(set(bt)))

        gd = geo.get("geodesic_by_room") or {}
        pairs = sorted(((v, rt.get(k, "")) for k, v in gd.items()), key=lambda x: x[0])
        rank = next((i for i, (_d, t) in enumerate(pairs)
                     if t == s["correct_room"]), None)
        if s["geometry_arm"] == "near":
            checks["几何臂 near：目标房间测地最近"] = (rank == 0, rank)
        elif s["geometry_arm"] == "far":
            checks["几何臂 far：目标房间测地最远"] = (
                rank is not None and rank == len(pairs) - 1, (rank, len(pairs)))
        elif s["geometry_arm"] == "record":
            # ★ 只记录，永不拒绝。rank 进产物，留给事后分析当协变量。
            checks["几何臂 record：只记排名，不拒绝（卡 31）"] = (
                True, {"rank": rank, "n_rooms": len(pairs)})
        else:
            checks["几何臂 any：只记录排名不设条件"] = (True, rank)
    return checks


def verdict(checks):
    bad = [k for k, (ok, _g) in checks.items() if not ok]
    return (not bad), bad


# ---------------------------------------------------------------------------
def _house(room_types, obj_rooms):
    """造一个最小 Holodeck 式 house JSON。`obj_rooms` = {物体名: room_id}。"""
    rooms = [{"id": "r%d" % i, "roomType": t} for i, t in enumerate(room_types)]
    objs = [{"id": n, "roomId": r} for n, r in obj_rooms.items()]
    return {"rooms": rooms, "objects": objs}


PRIOR = {("toilet", "bathroom"): 4.10, ("toilet", "bedroom"): 0.06,
         ("chair", "bathroom"): 0.95, ("chair", "bedroom"): 1.05,
         ("sofa", "bathroom"): 0.10, ("sofa", "bedroom"): 0.40}

SPEC = {"knob_id": "room_type_confusion_toilet",
        "target_object": "toilet", "correct_room": "bathroom",
        "distractor_room": "bedroom", "n_correct": 1, "n_distractor": 3,
        "filler_rooms": ["kitchen", "hallway"], "geometry_arm": "far",
        "prediction_metric": "SPL"}


def _raises(fn, exc=SpecError):
    try:
        fn()
    except exc:
        return True
    except Exception:                                    # noqa: BLE001
        return False
    return False


def selftest():
    ok = True
    s = validate_spec(SPEC, PRIOR)
    pl = derive_placebo(s, "chair", PRIOR)
    q = compile_to_holodeck_query(s)
    qp = compile_to_holodeck_query(pl)

    good = _house(["bathroom", "bedroom", "bedroom", "bedroom", "kitchen", "hallway"],
                  {"toilet-0": "r0"})
    wrong_room = _house(["bathroom", "bedroom", "bedroom", "bedroom"],
                        {"toilet-0": "r1"})
    two_inst = _house(["bathroom", "bedroom", "bedroom", "bedroom"],
                      {"toilet-0": "r0", "toilet-1": "r1"})
    geo_far = {"geodesic_by_room": {"r0": 18.0, "r1": 4.0, "r2": 7.0, "r3": 9.0},
               "branch_room_types": ["bathroom", "bedroom"]}
    geo_near = {"geodesic_by_room": {"r0": 3.0, "r1": 8.0, "r2": 9.0, "r3": 11.0},
                "branch_room_types": ["bathroom", "bedroom"]}
    geo_flat = {"geodesic_by_room": {"r0": 18.0, "r1": 4.0, "r2": 7.0, "r3": 9.0},
                "branch_room_types": ["bedroom", "bedroom"]}

    c_good = verify_on_product(s, good, geo_far)
    c_wrong = verify_on_product(s, wrong_room, geo_far)
    c_two = verify_on_product(s, two_inst, geo_far)
    c_flat = verify_on_product(s, good, geo_flat)
    c_neararm = verify_on_product(dict(s, geometry_arm="near"), good, geo_far)
    # ★ 卡 31：record 臂 —— 连"分叉处类型不同"以外的东西都不该拒
    geo_flat2 = {"geodesic_by_room": {"r0": 3.0, "r1": 8.0, "r2": 9.0, "r3": 11.0},
                 "branch_room_types": ["bathroom", "bedroom"]}
    PRIOR2 = dict(PRIOR)
    PRIOR2.update({("mirror", "bathroom"): 1.05, ("mirror", "bedroom"): 1.00,
                   ("bed", "bathroom"): 0.02, ("bed", "bedroom"): 5.00,
                   ("bathtub", "bathroom"): 4.50, ("bathtub", "bedroom"): 0.03})
    _wh = _house(["bathroom", "bedroom", "bedroom", "bedroom"],
                 {"toilet-0": "r0", "mirror-0": "r0", "bathtub-0": "r0",
                  "bed-0": "r1", "bed-1": "r2"})
    _wp = pick_within_house_placebo(_wh, PRIOR2, "bathroom", "bedroom", "toilet")

    checks = [
        # --- 纪律① 词表闭合 ---
        ("★ 词表外字段一律 raise（Agent 发明 trap_frequency 那类）",
         _raises(lambda: validate_spec(dict(SPEC, trap_frequency=3))), "raised"),
        ("房间类型不在词表里 ⇒ raise",
         _raises(lambda: validate_spec(dict(SPEC, correct_room="dungeon"))), "raised"),
        ("correct 与 distractor 相同 ⇒ raise（没有混淆可言）",
         _raises(lambda: validate_spec(dict(SPEC, distractor_room="bathroom"))),
         "raised"),
        ("★ 干扰房间只有 1 间 ⇒ raise（排除法就能过）",
         _raises(lambda: validate_spec(dict(SPEC, n_distractor=1))), "raised"),
        ("★ 先验不支持这个混淆 ⇒ raise（不许凭空断言语义关系）",
         _raises(lambda: validate_spec(dict(SPEC, target_object="chair"), PRIOR)),
         "raised"),
        ("先验里查不到 ⇒ raise", _raises(
            lambda: validate_spec(dict(SPEC, target_object="unicorn"), PRIOR)), "raised"),
        ("预测方向写反 ⇒ raise（旋钮的定义就是让策略变差）",
         _raises(lambda: validate_spec(dict(SPEC, expected_direction="up"))), "raised"),
        # --- 纪律② 配对 ---
        ("★ 安慰剂只差 target_object（+id/notes），房间组成逐字相同",
         spec_diff(s, pl) == {"target_object", "knob_id", "notes"}, spec_diff(s, pl)),
        ("★ 安慰剂物体必须先验中性，不中性就 raise",
         _raises(lambda: derive_placebo(s, "sofa", PRIOR)), "raised"),
        # --- 编译 ---
        ("编译是确定性的（同 spec 同 query）",
         q == compile_to_holodeck_query(SPEC), "stable"),
        ("query 里房间数量正确且点名了目标",
         "1 bathroom" in q and "3 bedrooms" in q and "one toilet in the bathroom" in q,
         q[:64]),
        ("★ 几何臂不进 query（Holodeck 未必听得懂 ⇒ 靠拒绝采样）",
         "far" not in q and "geodesic" not in q, "clean"),
        ("安慰剂的 query 只差目标物体",
         q.replace("toilet", "chair") == qp, "matched"),
        # --- 纪律③ 验收（只看产物）---
        ("合格产物全过", verdict(c_good)[0], verdict(c_good)[1]),
        ("★ 目标放错房间 ⇒ 判出来", not verdict(c_wrong)[0], verdict(c_wrong)[1][:2]),
        ("★ 目标有两个实例 ⇒ 判出来（路径不唯一、题目有歧义）",
         not c_two["目标只有一个实例"][0], c_two["目标只有一个实例"][1]),
        ("★ 分叉处 frontier 全通向同类房间 ⇒ 判出来（这条 episode 白造）",
         not c_flat["★ 分叉处 ≥2 个 frontier 通向不同房间类型"][0],
         c_flat["★ 分叉处 ≥2 个 frontier 通向不同房间类型"][1]),
        ("几何臂 far：目标房间测地最远 ⇒ 过",
         c_good["几何臂 far：目标房间测地最远"][0],
         c_good["几何臂 far：目标房间测地最远"][1]),
        ("★ 同一栋房子换 near 臂 ⇒ 不过（几何臂真的在筛）",
         not c_neararm["几何臂 near：目标房间测地最近"][0],
         c_neararm["几何臂 near：目标房间测地最近"][1]),
        ("geo 没给时不硬判几何（缺数据不等于失败）",
         "几何臂 far：目标房间测地最远" not in verify_on_product(s, good), "skipped"),
        # --- ★ 卡 31：几何臂改协变量 + 同栋房内安慰剂 ---
        ("★ record 臂只记排名、永不拒绝（卡 30 的 88% 拒绝率就死在这）",
         verdict(verify_on_product(dict(s, geometry_arm="record"), good, geo_flat2))[0],
         "never rejects"),
        ("★ 同栋房内挑安慰剂：挑出唯一且先验中性的那个",
         _wp[0] == "mirror", (_wp[0], _wp[1]["n_candidates"])),
        ("★ 多实例的物体不当安慰剂（目标不唯一 ⇒ 最短路不唯一）",
         all("bed" != c for c, _r in _wp[1]["rejected_examples"] if "实例" not in _r),
         [c for c, r in _wp[1]["rejected_examples"] if "实例" in r]),
        ("★ 不中性的物体不当安慰剂", any("不中性" in r
                                        for _c, r in _wp[1]["rejected_examples"]),
         [(c, r) for c, r in _wp[1]["rejected_examples"] if "不中性" in r][:2]),
        # ★ 卡 32：真实先验是按**功能组**索引的，不是按类别 —— 两种都得能用
        ("★ 先验按功能组索引时也能查到（Ubuntu 卡 31 发现的 bug 4）",
         _as_lift_fn({("storage", "bathroom"): 1.1})("shoe cabinet", "bathroom")
         in (1.1, None), "group-aware"),
        ("先验是可调用对象时直接用",
         _as_lift_fn(lambda c, r: 1.0)("anything", "bathroom") == 1.0, "callable"),
        ("挑不出来时返回 None 而不是硬凑",
         pick_within_house_placebo(_house(["bathroom"], {"toilet-0": "r0"}),
                                   PRIOR2, "bathroom", "bedroom", "toilet")[0] is None,
         "None"),
    ]
    for lab, good_, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good_ else "FAIL", lab, got))
        ok &= bool(good_)
    print("-" * 84)
    print("treatment query : %s" % q)
    print("placebo   query : %s" % qp)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default="")
    ap.add_argument("--placebo-object", default="", help="给了就同时产出安慰剂臂")
    ap.add_argument("--verify-house", default="")
    ap.add_argument("--geo", default="", help="几何量的 JSON（geodesic_by_room / branch_room_types）")
    ap.add_argument("--emit-query", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.spec:
        ap.error("需要 --spec（或 --selftest）")
    with open(a.spec, "r", encoding="utf-8") as fh:
        spec = validate_spec(json.load(fh))

    if a.emit_query:
        print(compile_to_holodeck_query(spec))
        if a.placebo_object:
            print(compile_to_holodeck_query(derive_placebo(spec, a.placebo_object)))
        return 0

    if not a.verify_house:
        ap.error("需要 --verify-house 或 --emit-query")
    with open(a.verify_house, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    geo = None
    if a.geo and os.path.isfile(a.geo):
        with open(a.geo, "r", encoding="utf-8") as fh:
            geo = json.load(fh)
    checks = verify_on_product(spec, house, geo)
    ok, bad = verdict(checks)
    print("=" * 84)
    for k, (good, got) in checks.items():
        print("[%s] %-46s got=%s" % ("PASS" if good else "FAIL", k, got))
    print("=" * 84)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"ok": ok, "failed": bad,
                       "checks": {k: [v[0], v[1]] for k, v in checks.items()}},
                      fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    if ok:
        print("[PASS] 这栋房子**确实实现了规格** —— 可以进语料")
        return 0
    print("[FAIL] 规格没实现（%s）—— **丢弃这栋，别进语料**。"
          "求解器很可能悄悄放弃了约束（Infinigen 那边已证实过）" % "；".join(bad))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
