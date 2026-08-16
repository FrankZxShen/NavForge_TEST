#!/usr/bin/env python3
"""三种目标类型的任务描述 —— **逐字复刻评测端的措辞**。

# 为什么单独一个模块

第 1 轮的训练数据 100% 是 object 类，而 GOAT-Bench 评测是 object/description/image
三类均分。PI 2026-08-16 决定第 2 轮**只训 description + image，停掉 object** ——
object 恰是裸模型已经答得最好的一类（held-out 40–47%），最没有可训空间；
停掉之后它自动变成一个干净的**未训练对照类**。

题面必须和评测端一字不差，否则又是一次"训练和评测在解不同格式的题"。
出处 `SAGE/src/logger_goatbench.py:517-525`：

    object       f"Can you find the {goal_category}?"
    description  f"Could you find the object exactly described as the "
                 f"'{subtask_goal[0]['lang_desc']}'?"
    image        固定句 + 一张目标图（`image_goal.png`）

⚠ `nav_dataset.py` 自己拼的是 `f"Where can I find {objectgoal}?"` —— **和评测不一样**。
本模块生成的题面写进 `generated_question`，`NavDataset` 优先读它（`nav_dataset.py:86`），
从而绕开那条不一致的路径。

# description 的文本从哪来

★ 不是我们编的，也不是让 Agent 看图说话（那会让 Agent 判断变成真值，违反红线）。
用 **objathor 资产库自带的标注**：`annotations.json.gz[assetId]["description"]`，
例如 `"A greyish-white unopened clam shell."`。这是资产本身的属性，
和我们的实验结果无关，形态也正是 GOAT 的 `lang_desc`。

⚠ **为什么不用 Holodeck 的 `object_selection_plan`**（先试过，行不通）：
那份规格只覆盖 floor / wall 物体，而 THOR 的 `instance_detections2D`
在 Holodeck 房子上**只报小物件**（kinematic 家具一个都不报）。第 1 轮 147 条
实际选中的目标 100% 是小物件，与规格表的交集为 **0**。
—— 顺带解释了已知缺陷「`scene_graph_text` 覆盖率 ~45%」：整条 episode 的
标签词表常常只有 4–5 个名字。

**唯一性闸门**：描述必须在整栋房子里唯一指向一个物体，否则任务本身病态
（说"找那个黄铜烛台"而房里有三个）。判据：

    1. 该 assetId 在这栋房子里只出现一次
    2. 没有别的 assetId 带着同一条描述
    3. 描述非空、且不是 `description_auto` 那种占位（优先 description）
    不满足就换下一个候选目标；全都不满足则这条 episode 不产出（记进排除账）。

# 用法

    python -m tools.stage_a.goal_specs --selftest
    python -m tools.stage_a.goal_specs describe --house <house.json> [--top 20]
"""

from __future__ import annotations

import argparse
import json
import os
import re

SCHEMA = "navforge.goal_specs.v1"
FORMATS = ("objectgoal", "description", "imagegoal")

# 逐字来自 SAGE/src/logger_goatbench.py:517-525 —— 改这里等于改评测口径，别改。
Q_OBJECT = "Can you find the %s?"
Q_DESCRIPTION = "Could you find the object exactly described as the '%s'?"
Q_IMAGE = ("Could you find the exact object captured at the center of the "
           "following image? You need to pay attention to the environment and "
           "find the exact object.")

# `sectional_sofa-0 (living room)` / `sectional_sofa-0` → `sectional_sofa`
# ★ 与 thor_render_poses._INST_SUFFIX 逐字相同 —— 两边必须切出同一个名字，
#   否则 display_name 与 object_selection_plan 的键对不上，描述一个都取不到。
_INST = re.compile(r"[-_]\d+$")


def base_name(obj_name):
    """实例名 → 展示名。**必须与 `thor_render_poses.display_name` 切出同一个字符串**。

    那边是 `_INST_SUFFIX.sub("", oid.split("|")[0]).strip()`，所以这里也要
    先按 `|` 砍（小物件的 id 形如 `vintage globe-0|bookshelf`，`|` 后面是它
    所在的承载物），再去掉 ` (房间)` 后缀，最后削实例号。
    """
    s = str(obj_name or "").strip()
    s = s.split("|")[0].strip()
    s = s.split(" (")[0].strip()
    return _INST.sub("", s)


def pretty(name):
    """规格名 → 人话。`sectional_sofa` → `sectional sofa`。"""
    return base_name(name).replace("_", " ").strip()


# ---------------------------------------------------------------- 资产标注

_ANNO_CACHE = {}


def load_annotations(assets_root):
    """读 objathor 的 `annotations.json.gz` → {assetId: description}。

    10 MB / 5 万条，读一次缓存住 —— 渲染是一栋一进程，但一个进程里会问很多次。
    """
    import gzip
    root = str(assets_root or "")
    if root in _ANNO_CACHE:
        return _ANNO_CACHE[root]
    for cand in (os.path.join(root, "annotations.json.gz"),
                 os.path.join(os.path.dirname(root.rstrip("/")), "annotations.json.gz")):
        if os.path.isfile(cand):
            raw = json.load(gzip.open(cand, "rt", encoding="utf-8"))
            out = {}
            for uid, rec in raw.items():
                if not isinstance(rec, dict):
                    continue
                d = str(rec.get("description") or "").strip()
                if d:
                    out[str(uid)] = d
            _ANNO_CACHE[root] = out
            return out
    raise RuntimeError("找不到 annotations.json.gz（找过 %s 及其上级）—— "
                       "description 目标需要它" % root)


def house_asset_rows(house):
    """房子里每个物体 → {id, base_name, room, assetId}。含 floor/wall/small。"""
    rows = []
    for o in (house or {}).get("objects") or []:
        aid = str(o.get("assetId") or "").strip()
        if not aid:
            continue
        rows.append({"id": str(o.get("id") or ""),
                     "base_name": base_name(o.get("object_name") or o.get("id")),
                     "room": str(o.get("roomId") or ""),
                     "asset_id": aid})
    return rows


def describe_by_asset(house, assets_root, annotations=None):
    """→ {base_name: {"description", "asset_id", "room"}}，**只留唯一的**。

    唯一性两道：assetId 在本栋只出现一次；该描述没有被别的 assetId 占用。
    再加一道：同一个 base_name 若对应多个实例，也不能用（题面按名字指不清）。
    """
    anno = load_annotations(assets_root) if annotations is None else annotations
    rows = house_asset_rows(house)

    n_by_asset, n_by_name = {}, {}
    for r in rows:
        n_by_asset[r["asset_id"]] = n_by_asset.get(r["asset_id"], 0) + 1
        n_by_name[r["base_name"]] = n_by_name.get(r["base_name"], 0) + 1

    desc_owners = {}
    for r in rows:
        d = anno.get(r["asset_id"])
        if d:
            desc_owners.setdefault(d, set()).add(r["asset_id"])

    out, rej = {}, {}
    for r in rows:
        d = anno.get(r["asset_id"])
        name = r["base_name"]
        if not d:
            rej[name] = "资产没有 description"
        elif n_by_asset[r["asset_id"]] > 1:
            rej[name] = "同一 assetId 在本栋出现 %d 次" % n_by_asset[r["asset_id"]]
        elif len(desc_owners.get(d, ())) > 1:
            rej[name] = "同一条描述被 %d 个 assetId 共用" % len(desc_owners[d])
        elif n_by_name[name] > 1:
            rej[name] = "同名物体 %d 个" % n_by_name[name]
        else:
            out[name] = {"description": d, "asset_id": r["asset_id"],
                         "room": r["room"], "question": Q_DESCRIPTION % d}
            continue
        out.pop(name, None)
    return out, rej


# ---------------------------------------------------------------- 规格表（旧源，仅留作对照）

def spec_table(house):
    """(room, base_name) → {description, quantity}。缺 plan 就返回空表。"""
    plan = (house or {}).get("object_selection_plan") or {}
    out = {}
    if not isinstance(plan, dict):
        return out
    for room, objs in plan.items():
        if not isinstance(objs, dict):
            continue
        for oname, spec in objs.items():
            if not isinstance(spec, dict):
                continue
            desc = str(spec.get("description") or "").strip()
            if not desc:
                continue
            try:
                qty = int(spec.get("quantity", 1))
            except (TypeError, ValueError):
                qty = 1
            out[(str(room), base_name(oname))] = {"description": desc, "quantity": qty}
    return out


def instance_counts(house):
    """场景里每个 (room, base_name) 实际落了几个实例。"""
    cnt = {}
    for o in (house or {}).get("objects") or []:
        key = (str(o.get("roomId") or ""), base_name(o.get("object_name") or o.get("id")))
        cnt[key] = cnt.get(key, 0) + 1
    return cnt


def describe_object(house, obj_name, room_id, table=None, counts=None):
    """给一个物体取唯一描述。

    返回 {"ok", "description", "question", "why"}；`ok=False` 时 `why` 说明卡在哪。
    """
    table = spec_table(house) if table is None else table
    counts = instance_counts(house) if counts is None else counts
    key = (str(room_id or ""), base_name(obj_name))

    spec = table.get(key)
    if not spec:
        return {"ok": False, "why": "object_selection_plan 里没有这个物体的规格"}

    desc = spec["description"]

    if spec["quantity"] != 1:
        return {"ok": False, "why": "规格 quantity=%d ≠ 1（描述会同时指向多个）"
                                    % spec["quantity"]}

    n_inst = counts.get(key, 0)
    if n_inst != 1:
        return {"ok": False, "why": "场景里落了 %d 个同名实例" % n_inst}

    same = [k for k, v in table.items() if v["description"] == desc]
    if len(same) > 1:
        return {"ok": False, "why": "同一条描述在 %d 处规格里重复" % len(same)}

    return {"ok": True, "description": desc, "question": Q_DESCRIPTION % desc,
            "why": ""}


def usable_description_goals(house):
    """整栋房子里所有能当 description 目标的 (room, base_name)。"""
    table, counts = spec_table(house), instance_counts(house)
    out = []
    for (room, name) in sorted(table):
        r = describe_object(house, name, room, table, counts)
        if r["ok"]:
            out.append({"room": room, "object_name": name,
                        "description": r["description"], "question": r["question"]})
    return out


# ---------------------------------------------------------------- 题面

def question_for(goal_format, goal_name=None, description=None):
    """按目标类型出题面。**唯一允许拼题面的地方。**"""
    if goal_format == "objectgoal":
        if not goal_name:
            raise ValueError("objectgoal 需要 goal_name")
        return Q_OBJECT % pretty(goal_name)
    if goal_format == "description":
        if not description:
            raise ValueError("description 需要 description 文本")
        return Q_DESCRIPTION % description
    if goal_format == "imagegoal":
        return Q_IMAGE
    raise ValueError("未知 goal_format：%r（可选 %s）" % (goal_format, list(FORMATS)))


def answer_for(goal_name, room_id=None):
    """Memory 题的答案句。评测要求"简单、直接、自然的一句话"。一律英文。"""
    name = pretty(goal_name)
    if room_id:
        return "The %s is in the %s." % (name, str(room_id).replace("_", " "))
    return "The %s is here." % name


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sd = sub.add_parser("describe")
    sd.add_argument("--house", required=True)
    sd.add_argument("--top", type=int, default=20)
    a = ap.parse_args()

    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    house = json.load(open(a.house, encoding="utf-8"))
    table, counts = spec_table(house), instance_counts(house)
    good = usable_description_goals(house)
    print("规格 %d 条 ｜ 可用 description 目标 %d 个" % (len(table), len(good)))
    for g in good[:a.top]:
        print("  %-22s [%s]  %s" % (g["object_name"], g["room"], g["description"]))
    bad = {}
    for (room, name) in sorted(table):
        r = describe_object(house, name, room, table, counts)
        if not r["ok"]:
            bad[r["why"].split("（")[0]] = bad.get(r["why"].split("（")[0], 0) + 1
    if bad:
        print("  被挡下的原因：")
        for k, v in sorted(bad.items(), key=lambda kv: -kv[1]):
            print("    %-40s %d" % (k, v))
    return 0


# ---------------------------------------------------------------- selftest

def _selftest():
    ok = fail = 0

    def check(name, cond, got=""):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s  got=%r" % (name, got))

    # --- 题面必须逐字等于评测端 ---
    check("★ object 题面", question_for("objectgoal", "sectional_sofa-0")
          == "Can you find the sectional sofa?",
          question_for("objectgoal", "sectional_sofa-0"))
    check("★ description 题面",
          question_for("description", description="a beige sofa")
          == "Could you find the object exactly described as the 'a beige sofa'?")
    check("★ image 题面开头",
          question_for("imagegoal").startswith(
              "Could you find the exact object captured at the center of the "
              "following image?"))
    check("★ image 题面结尾",
          question_for("imagegoal").endswith("find the exact object."))
    for bad_args in (("objectgoal", None, None), ("description", "x", None)):
        try:
            question_for(*bad_args); check("缺参数要报错 %s" % (bad_args,), False)
        except ValueError:
            ok += 1
    try:
        question_for("nope"); check("未知类型要报错", False)
    except ValueError as e:
        check("未知类型要报错", "未知 goal_format" in str(e))

    # --- 名字规范化 ---
    check("去实例号", base_name("sectional_sofa-0") == "sectional_sofa")
    check("去房间后缀", base_name("sectional_sofa-0 (living room)") == "sectional_sofa")
    check("人话名", pretty("coffee_table-12") == "coffee table")
    check("空值不炸", base_name(None) == "")

    # --- 唯一性判据 ---
    house = {
        "object_selection_plan": {
            "living room": {
                "sectional_sofa": {"description": "large beige fabric sofa",
                                   "quantity": 1},
                "throw_pillow": {"description": "small square pillow", "quantity": 4},
                "floor_lamp": {"description": "tall black metal lamp", "quantity": 1},
            },
            "bedroom": {
                "reading_lamp": {"description": "tall black metal lamp", "quantity": 1},
                "bed": {"description": "queen bed with white linen", "quantity": 1},
            },
        },
        "objects": [
            {"object_name": "sectional_sofa-0", "roomId": "living room"},
            {"object_name": "throw_pillow-0", "roomId": "living room"},
            {"object_name": "throw_pillow-1", "roomId": "living room"},
            {"object_name": "floor_lamp-0", "roomId": "living room"},
            {"object_name": "reading_lamp-0", "roomId": "bedroom"},
            {"object_name": "bed-0", "roomId": "bedroom"},
            {"object_name": "bed-1", "roomId": "bedroom"},
        ],
    }
    t, c = spec_table(house), instance_counts(house)
    check("规格表读全", len(t) == 5, len(t))
    r = describe_object(house, "sectional_sofa-0", "living room", t, c)
    check("正常物体通过", r["ok"] and r["description"] == "large beige fabric sofa", r)
    check("题面用的是规格描述",
          r["question"] == "Could you find the object exactly described as the "
                           "'large beige fabric sofa'?")
    r2 = describe_object(house, "throw_pillow-0", "living room", t, c)
    check("★ quantity=4 被挡", not r2["ok"] and "quantity" in r2["why"], r2)
    r3 = describe_object(house, "floor_lamp-0", "living room", t, c)
    check("★ 两处规格描述相同 ⇒ 被挡", not r3["ok"] and "重复" in r3["why"], r3)
    r4 = describe_object(house, "reading_lamp-0", "bedroom", t, c)
    check("★ 另一处同描述也被挡", not r4["ok"])
    r5 = describe_object(house, "bed-0", "bedroom", t, c)
    check("★ 落了 2 个实例 ⇒ 被挡", not r5["ok"] and "实例" in r5["why"], r5)
    r6 = describe_object(house, "nonexistent", "bedroom", t, c)
    check("没有规格 ⇒ 被挡", not r6["ok"] and "没有" in r6["why"])
    r7 = describe_object(house, "sectional_sofa-0", "bedroom", t, c)
    check("★ 房间对不上 ⇒ 被挡（不许跨房间乱认）", not r7["ok"])

    good = usable_description_goals(house)
    check("★ 5 个规格里只有 1 个可用", len(good) == 1, [g["object_name"] for g in good])
    check("可用的是沙发", good[0]["object_name"] == "sectional_sofa")

    # --- ★ 资产标注源（第 2 轮实际用的那条路）---
    anno = {"aaa": "A brass candle holder with three arms.",
            "bbb": "A globe of the world.",
            "ccc": "A globe of the world.",          # 与 bbb 撞描述
            "ddd": "A grey linen pillow.",
            "eee": ""}
    h2 = {"objects": [
        {"id": "candle holder-0|side_table", "object_name": "candle holder-0",
         "roomId": "living room", "assetId": "aaa"},
        {"id": "vintage globe-0|bookshelf", "object_name": "vintage globe-0",
         "roomId": "study", "assetId": "bbb"},
        {"id": "world globe-0|desk", "object_name": "world globe-0",
         "roomId": "study", "assetId": "ccc"},
        {"id": "pillow-0|bed", "object_name": "pillow-0",
         "roomId": "bedroom", "assetId": "ddd"},
        {"id": "pillow-1|bed", "object_name": "pillow-1",
         "roomId": "bedroom", "assetId": "ddd"},   # 同 assetId 两次
        {"id": "lamp-0", "object_name": "lamp-0", "roomId": "study", "assetId": "eee"},
        {"id": "nohash-0", "object_name": "nohash-0", "roomId": "study"},
    ]}
    good, rej = describe_by_asset(h2, "/unused", anno)
    check("★ 唯一资产 → 可用", "candle holder" in good, sorted(good))
    check("★ 名字与 display_name 同口径（按 | 砍）",
          base_name("vintage globe-0|bookshelf") == "vintage globe")
    check("★ 两个 assetId 撞同一条描述 ⇒ 都挡", "vintage globe" not in good
          and "world globe" not in good, sorted(good))
    check("★ 同 assetId 出现两次 ⇒ 挡", "pillow" not in good)
    check("★ 描述为空 ⇒ 挡", "lamp" not in good)
    check("没有 assetId 的物体直接跳过", "nohash" not in good and "nohash" not in rej)
    check("只剩烛台一个可用", sorted(good) == ["candle holder"], sorted(good))
    check("题面用资产描述",
          good["candle holder"]["question"]
          == "Could you find the object exactly described as the "
             "'A brass candle holder with three arms.'?")
    check("挡下原因可读", "共用" in rej.get("vintage globe", ""), rej.get("vintage globe"))
    check("空房子不炸", describe_by_asset({"objects": []}, "/unused", anno) == ({}, {}))

    check("没有 plan 的房子 ⇒ 空表", spec_table({"objects": []}) == {})
    check("没有 plan ⇒ 没有可用目标", usable_description_goals({"objects": []}) == [])
    check("plan 不是 dict 也不炸", spec_table({"object_selection_plan": []}) == {})

    # --- 答案句 ---
    check("答案句带房间",
          answer_for("coffee_table-0", "living room")
          == "The coffee table is in the living room.")
    check("答案句无房间", answer_for("coffee_table-0") == "The coffee table is here.")
    check("答案句是英文（红线）",
          all(ord(ch) < 128 for ch in answer_for("bed-0", "bedroom")))

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
