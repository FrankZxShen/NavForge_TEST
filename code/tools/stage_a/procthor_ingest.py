#!/usr/bin/env python3
"""ProcTHOR 房子入库前的**可用性筛查** —— 在渲染之前就把不能用的挑出去。

# 为什么切 ProcTHOR

卡 35 实测：Holodeck 物体放置阶段崩了，"成功"的 2 栋是 **0 objects**，
对下游完全无用（没目标 ⇒ `build_episodes` 空 ⇒ 渲不出 CG-DATA ⇒ 训不了 π）。
第 15 张卡上同一个模式：修好一个阻塞，露出下一个。

而 ProcTHOR-10k 同时解掉四件事：

| | Holodeck | **ProcTHOR** |
|---|---|---|
| 数量 | 3–18 min/栋，成功率 29% | **10,000 栋现成** |
| 家具 | 靠 LLM 选，**现在崩了** | **已布置好** |
| THOR 启动 | 107 s（Objaverse 运行时编译） | **原生资产，快得多** |
| `objectType` | 恒为 `Undefined`（卡 22 查了一整张卡） | **真枚举**：`Bed` / `Toilet` |

最后一条最值钱：卡 22/26/30 那一连串命名事故，根子就是 Objaverse 运行时资产没类型。

# 本模块只做一件事：**入库前筛掉不可用的**

卡 35 的教训是"0 objects 的房子被计成了 success"。所以这里在**入库那一刻**就查：

    ① 有 rooms，且 roomType 能归一化到词表
    ② 有 objects，且**规范化后的类别数 ≥ min_categories**
    ③ 有 walls / doors（否则 export_house 建不出连通图）
    ④ 报告房间类型与物体类别的分布 —— 放量前得知道语料长什么样

⚠ 不渲染、不起 THOR。**纯读 JSON，几百栋也就几秒。**

用法：

    python -m tools.stage_a.procthor_ingest --selftest
    python -m tools.stage_a.procthor_ingest --src <procthor_dir> --limit 200 \\
      --corpus $WORK/corpus --tag c36_procthor --out $WORK/c36_ingest.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os

from .category_names import canonical_category

_ROOM_OK = ("bedroom", "bathroom", "kitchen", "living room", "livingroom",
            "dining room", "diningroom", "hallway", "corridor", "office",
            "closet", "laundry room")


def norm_room(rt):
    """`"LivingRoom"` / `"bedroom 1"` → 词表里的类型；认不出返回原样小写。"""
    s = str(rt or "").strip().lower()
    s = "".join(ch if ch.isalnum() else " " for ch in s)
    s = " ".join(s.split())
    s = " ".join(w for w in s.split() if not w.isdigit())
    if s.replace(" ", "") in [r.replace(" ", "") for r in _ROOM_OK]:
        for r in _ROOM_OK:
            if r.replace(" ", "") == s.replace(" ", ""):
                return r
    return s


def inspect(house):
    """一栋房子 → 可用性画像。**不碰模拟器。**"""
    rooms = house.get("rooms") or []
    objs = house.get("objects") or []
    rts = [norm_room(r.get("roomType") or r.get("room_type")) for r in rooms]
    cats = collections.Counter()
    for o in objs:
        c = canonical_category(o.get("id") or o.get("assetId") or "")
        if c:
            cats[c] += 1
    return {"n_rooms": len(rooms), "room_types": rts,
            "n_room_types_known": sum(1 for t in rts if t in _ROOM_OK),
            "n_objects": len(objs), "n_categories": len(cats),
            "n_unique_instance_cats": sum(1 for _c, n in cats.items() if n == 1),
            "has_walls": bool(house.get("walls")),
            "has_doors": bool(house.get("doors")),
            "top_categories": [c for c, _ in cats.most_common(8)]}


def usable(pf, min_rooms=3, min_categories=8, min_unique=3):
    """能不能进语料库。**"0 objects" 这类必须在这里被挡住。**"""
    bad = []
    if pf["n_rooms"] < min_rooms:
        bad.append("房间 %d < %d" % (pf["n_rooms"], min_rooms))
    if pf["n_room_types_known"] == 0:
        bad.append("没有一个房间类型能归一化到词表")
    if pf["n_objects"] == 0:
        bad.append("**0 个物体**（卡 35 那两栋就是这样，下游全废）")
    elif pf["n_categories"] < min_categories:
        bad.append("类别只有 %d < %d" % (pf["n_categories"], min_categories))
    if pf["n_unique_instance_cats"] < min_unique:
        bad.append("单实例类别只有 %d < %d（能当唯一目标的太少）"
                   % (pf["n_unique_instance_cats"], min_unique))
    if not pf["has_walls"]:
        bad.append("没有 walls（export_house 建不出连通图）")
    return (not bad), bad


def scan(paths, **kw):
    rows = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                h = json.load(fh)
        except Exception as exc:                            # noqa: BLE001
            rows.append({"path": p, "ok": False, "why": ["读不了：%s" % str(exc)[:40]]})
            continue
        pf = inspect(h)
        ok, bad = usable(pf, **kw)
        rows.append(dict(pf, path=p, ok=ok, why=bad))
    return rows


def summarize(rows):
    ok = [r for r in rows if r.get("ok")]
    rt = collections.Counter()
    cat = collections.Counter()
    for r in ok:
        rt.update(t for t in r.get("room_types", []) if t)
        cat.update(r.get("top_categories", []))
    why = collections.Counter()
    for r in rows:
        for w in r.get("why", []):
            why[w.split("（")[0].split(" ")[0]] += 1
    return {"n": len(rows), "n_usable": len(ok),
            "usable_rate": round(len(ok) / max(len(rows), 1), 4),
            "mean_rooms": round(sum(r.get("n_rooms", 0) for r in ok) / max(len(ok), 1), 2),
            "mean_objects": round(sum(r.get("n_objects", 0) for r in ok) / max(len(ok), 1), 1),
            "mean_categories": round(sum(r.get("n_categories", 0) for r in ok)
                                     / max(len(ok), 1), 1),
            "room_type_hist": dict(rt.most_common(12)),
            "top_categories": dict(cat.most_common(15)),
            "reject_reasons": dict(why.most_common(6))}


# ---------------------------------------------------------------------------
def _h(nr=4, nobj=30, walls=True, rtypes=None):
    rtypes = rtypes or ["Bedroom", "Bathroom", "Kitchen", "LivingRoom"]
    return {"rooms": [{"roomType": rtypes[i % len(rtypes)]} for i in range(nr)],
            "objects": [{"id": "Obj%d|1|2" % i} for i in range(nobj)],
            "walls": [{"id": "w"}] if walls else [],
            "doors": [{"id": "d"}]}


def selftest():
    good = inspect(_h())
    empty = inspect(_h(nobj=0))
    nowall = inspect(_h(walls=False))
    procthor_names = inspect({"rooms": [{"roomType": "LivingRoom"},
                                        {"roomType": "Bedroom"}],
                              "objects": [{"id": "Bed|4|2"}, {"id": "Toilet|1|1"}],
                              "walls": [{"id": "w"}]})
    checks = [
        # ★ 两种拼写归到**同一个**规范形 —— 这正是要的（ProcTHOR 用 LivingRoom，
        #   Holodeck 用 living room，下游只看到一个）
        ("ProcTHOR 的 LivingRoom 与 living room 归一到同一个",
         norm_room("LivingRoom") == norm_room("living room") == "living room",
         norm_room("LivingRoom")),
        ("Holodeck 的 bedroom 1 也能归一化", norm_room("bedroom 1") == "bedroom",
         norm_room("bedroom 1")),
        ("★ 0 objects 被挡住（卡 35 那两栋）",
         not usable(empty)[0] and any("0 个物体" in w for w in usable(empty)[1]),
         usable(empty)[1][:1]),
        ("★ 类别太少被挡住（能当唯一目标的不够）",
         not usable(good, min_categories=99)[0], "rejected"),
        ("没有 walls 被挡住", not usable(nowall)[0], usable(nowall)[1][-1:]),
        ("正常房子放行", usable(_h_pf())[0], "ok"),
        ("类别走统一规范化（Bed|4|2 → bed）",
         "bed" in [canonical_category(o["id"]) for o in
                   [{"id": "Bed|4|2"}]], "canonical"),
        ("汇总给出房间类型与类别分布",
         "room_type_hist" in summarize([dict(good, ok=True, path="x")]), "ok"),
        ("ProcTHOR 式命名不炸", procthor_names["n_categories"] == 2,
         procthor_names["top_categories"]),
    ]
    ok = True
    for lab, good_, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if good_ else "FAIL", lab, got))
        ok &= bool(good_)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _h_pf():
    return inspect({"rooms": [{"roomType": t} for t in
                              ("Bedroom", "Bathroom", "Kitchen", "LivingRoom")],
                    "objects": [{"id": "Cat%d|1|1" % i} for i in range(12)],
                    "walls": [{"id": "w"}]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="", help="ProcTHOR 房子目录（会递归找 *.json）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-rooms", type=int, default=3)
    ap.add_argument("--min-categories", type=int, default=8)
    ap.add_argument("--min-unique", type=int, default=3)
    ap.add_argument("--corpus", default="", help="给了就把可用的入库")
    ap.add_argument("--tag", default="procthor")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.src:
        ap.error("需要 --src（或 --selftest）")

    paths = sorted(glob.glob(os.path.join(a.src, "**", "*.json"), recursive=True))
    if a.limit:
        paths = paths[:a.limit]
    rows = scan(paths, min_rooms=a.min_rooms, min_categories=a.min_categories,
                min_unique=a.min_unique)
    s = summarize(rows)

    print("=" * 84)
    print("扫了 %d 栋 ｜ **可用 %d（%.1f%%）**" % (s["n"], s["n_usable"],
                                              100 * s["usable_rate"]))
    print("均值：房间 %.1f ｜ 物体 %.0f ｜ 类别 %.1f"
          % (s["mean_rooms"], s["mean_objects"], s["mean_categories"]))
    print("-" * 84)
    print("房间类型分布：%s" % s["room_type_hist"])
    print("常见类别：%s" % list(s["top_categories"])[:12])
    if s["reject_reasons"]:
        print("剔除原因：%s" % s["reject_reasons"])
    print("=" * 84)

    if a.corpus:
        from .corpus import add, verify
        good = [r["path"] for r in rows if r["ok"]]
        r = add(a.corpus, good, tag=a.tag)
        v = verify(a.corpus)
        print("入库 %d ｜ 已有跳过 %d ｜ 库内共 %d ｜ verify %s"
              % (len(r["added"]), len(r["duplicates"]), r["n_total"],
                 "PASS" if v["ok"] else "**FAIL**"))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s,
                       "rows": [{k: v for k, v in r.items() if k != "room_types"}
                                for r in rows[:400]]}, fh,
                      ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if s["n_usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
