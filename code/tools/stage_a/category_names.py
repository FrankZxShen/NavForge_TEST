#!/usr/bin/env python3
"""**唯一的物体命名规范化器** —— 根治同一类 bug 的第四次发作。

# 病史（四次，同一个根因）

| 卡 | 症状 | 当时的补丁 |
|---|---|---|
| 22 | `objectgoal = "Undefined"` | 改读 `objectId` 而不是 `objectType` |
| 26 | 目标名与 seg 标签对不上，查了整整一张卡 | 加 `_ASSET_HASH` 过滤 + 语义字段优先 |
| 30 | `cabinet` 在 Holodeck 侧散成 `pantry_cabinet` / `shoe_cabinet` / … | —— |
| 30 | **验收用子串匹配说"有 toilet"，造 episode 用精确匹配说"没有"** | —— |

**根因永远是同一个：盘上有好几套命名，谁也没跟谁对齐过。**
前三次都是打补丁（在各自的模块里各写各的匹配），所以第四次照样发作。

⇒ 本模块是**唯一的规范化入口**。`holodeck_export` 与 `knob_dsl_semantic`
都必须走它，**匹配一律用规范名精确相等，不许再用子串**。

# 为什么"不许子串"

子串正是卡 30 placebo 全军覆没的机制：`cabinet` 是
`pantry_cabinet` / `shoe_cabinet` / `counter_cabinet_with_sink` / `floor_cabinet`
的子串，于是"恰好一个实例"永远不成立。

**规范化之后它们是四个不同的类别** —— 这不是缺陷，是**把隐藏的歧义显式化**：
想拿 cabinet 当目标，就必须指名是哪一种，或者承认这个词不能当目标。

# 规范化规则（顺序要紧）

    "Bed|4|2"                          → "bed"          ① 取 `|` 之前
    "abstract_painting-1 (living room)"→ "abstract painting"  ② 去尾部括号 ③ 去实例号
    "microwave oven-0"                 → "microwave oven"
    "75 inch flat screen tv"           → "75 inch flat screen tv"（不动）
    "Ceiling_hallway"                  → "ceiling hallway"     ④ 下划线→空格、小写、压空白
    "20de33c317ce49a687b9fe8075d60e8a" → ""             ⑤ 32 位 hex 不是人话

用法：

    python -m tools.stage_a.category_names --selftest
    python -m tools.stage_a.category_names --houses h1.json h2.json --dump-vocab
"""

from __future__ import annotations

import argparse
import collections
import json
import re

_ASSET_HASH = re.compile(r"^[0-9a-f]{32}$")
_PAREN_TAIL = re.compile(r"\s*\([^)]*\)\s*$")        # "… (living room)"
_INST_SUFFIX = re.compile(r"[-_]\d+$")               # "…-0" / "…_12"
_WS = re.compile(r"[\s_]+")


def canonical_category(name):
    """任何来源的物体名 → **规范类别名**。规范不了就返回 ""。

    ⚠ 这是**唯一**入口。任何地方需要"这个物体是什么类别"，都必须调它，
    **不许各写各的**（前三次补丁就是这么失效的）。
    """
    s = str(name or "").strip()
    if not s:
        return ""
    s = s.split("|")[0].strip()          # ① THOR 式 objectId
    prev = None
    while prev != s:                     # ②③ 括号尾巴和实例号可能叠着出现
        prev = s
        s = _PAREN_TAIL.sub("", s).strip()
        s = _INST_SUFFIX.sub("", s).strip()
    s = _WS.sub(" ", s).strip().lower()  # ④
    if not s or _ASSET_HASH.match(s):    # ⑤
        return ""
    return s


def same_category(a, b):
    """两个名字是不是同一类别。**精确相等，不许子串。**"""
    ca, cb = canonical_category(a), canonical_category(b)
    return bool(ca) and ca == cb


def count_category(names, category):
    """`names` 里属于 `category` 的实例数。"""
    c = canonical_category(category)
    return sum(1 for n in names if canonical_category(n) == c) if c else 0


def vocab_of(names):
    """一批名字 → {规范类别: 出现次数}。用来**从数据里长出词表**。"""
    out = collections.Counter()
    for n in names:
        c = canonical_category(n)
        if c:
            out[c] += 1
    return out


def house_object_names(house):
    """Holodeck house JSON → 物体名列表（原始，未规范化）。"""
    return [str(o.get("id", "") or o.get("object_name", "") or o.get("assetId", ""))
            for o in (house or {}).get("objects", []) or []]


def realizable_vocab(houses, min_houses=2, unique_only=True):
    """**从一批房子里算出"可当目标的类别"** —— 这就是那个该冻结的交集词表。

    两条要求，都是卡 30 的教训换来的：
      ① 至少在 `min_houses` 栋房子里出现过（不是偶然）
      ② `unique_only` ⇒ 在出现它的每栋房子里都**恰好 1 个实例**
         （多实例 ⇒ 目标不唯一 ⇒ 最短路不唯一 ⇒ 题目有歧义，SAGE 那条查重复
          的代码 `process_HM3D_data.py:817-821` 就是干这个的，只是它注释掉了）
    """
    seen_in = collections.Counter()
    multi_in = collections.Counter()
    for h in houses:
        v = vocab_of(house_object_names(h))
        for cat, n in v.items():
            seen_in[cat] += 1
            if n > 1:
                multi_in[cat] += 1
    out = {}
    for cat, k in seen_in.items():
        if k < min_houses:
            continue
        if unique_only and multi_in.get(cat, 0) > 0:
            continue
        out[cat] = {"n_houses": k, "n_houses_multi": multi_in.get(cat, 0)}
    return out


# ---------------------------------------------------------------------------
# 真实字符串样本 —— 全部来自卡 22/26/28/30 的实测产物，不是编的
REAL_SAMPLES = [
    ("toilet-0", "toilet"),
    ("microwave oven-0", "microwave oven"),
    ("soft lumbar pillow-0", "soft lumbar pillow"),
    ("decorative throw pillow-1", "decorative throw pillow"),
    ("rolled towel-1", "rolled towel"),
    ("abstract_painting", "abstract painting"),
    ("abstract_painting-1 (living room)", "abstract painting"),
    ("abstract_painting-0 (living room)", "abstract painting"),
    ("75 inch flat screen tv", "75 inch flat screen tv"),
    ("65 inch flat screen tv", "65 inch flat screen tv"),
    ("Bed|4|2", "bed"),
    ("wall|3|4", "wall"),
    ("Ceiling_hallway", "ceiling hallway"),
    ("20de33c317ce49a687b9fe8075d60e8a", ""),
    ("", ""),
    (None, ""),
]


def selftest():
    ok = True
    bad = [(a, canonical_category(a), b) for a, b in REAL_SAMPLES
           if canonical_category(a) != b]

    # ★ 卡 30 的 cabinet：规范化之后是四个**不同**的类别，不是一个
    cab = ["pantry_cabinet-0", "shoe_cabinet-0", "floor_cabinet-1",
           "counter_cabinet_with_sink-0"]
    cab_v = vocab_of(cab)

    h1 = {"objects": [{"id": "toilet-0"}, {"id": "bed-0"}, {"id": "bed-1"},
                      {"id": "sink-0"}]}
    h2 = {"objects": [{"id": "toilet-0"}, {"id": "bed-0"}, {"id": "sink-0"},
                      {"id": "lamp-0"}]}
    rv = realizable_vocab([h1, h2])

    checks = [
        ("★ 16 个真实样本全部规范化正确（卡 22/26/28/30 的实测字符串）",
         not bad, bad[:3]),
        ("★ 卡 30 的根因：验收(子串) 与 episode(精确) 不一致 —— 现在统一了",
         same_category("toilet-0", "toilet")
         and count_category(["toilet-0"], "toilet") == 1,
         "unified"),
        ("★ cabinet 规范化后是 4 个不同类别，不是 1 个（歧义显式化）",
         len(cab_v) == 4 and "cabinet" not in cab_v, sorted(cab_v)),
        ("★ 不许子串：pantry cabinet ≠ cabinet",
         not same_category("pantry_cabinet-0", "cabinet"), "exact-only"),
        ("括号尾巴与实例号叠着也能剥干净",
         canonical_category("abstract_painting-1 (living room)") == "abstract painting",
         canonical_category("abstract_painting-1 (living room)")),
        ("32 位 hex 判为不可用（卡 26 的哈希目标名）",
         canonical_category("20de33c317ce49a687b9fe8075d60e8a") == "", "rejected"),
        ("★ 词表只收「每栋都恰好 1 个实例」的类别（bed 有 2 个 ⇒ 排除）",
         "toilet" in rv and "sink" in rv and "bed" not in rv, sorted(rv)),
        ("只在 1 栋出现的不进词表（lamp）", "lamp" not in rv, sorted(rv)),
        ("词表带出现栋数，可追溯", rv["toilet"]["n_houses"] == 2, rv["toilet"]),
        ("计数用规范名，不受实例号影响",
         count_category(["bed-0", "bed-1", "bed"], "bed") == 3, 3),
    ]
    for lab, good, got in checks:
        print("[%s] %-56s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses", nargs="*", default=[])
    ap.add_argument("--min-houses", type=int, default=2)
    ap.add_argument("--allow-multi", action="store_true",
                    help="放宽「每栋恰好 1 个实例」（**不建议**：目标不唯一⇒题目有歧义）")
    ap.add_argument("--dump-vocab", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.houses:
        ap.error("需要 --houses（或 --selftest）")

    houses = []
    for p in a.houses:
        with open(p, "r", encoding="utf-8") as fh:
            houses.append(json.load(fh))
    allv = collections.Counter()
    for h in houses:
        allv.update(vocab_of(house_object_names(h)))
    rv = realizable_vocab(houses, a.min_houses, unique_only=not a.allow_multi)

    print("=" * 84)
    print("房子 %d ｜ 规范类别 %d ｜ **可当目标的（≥%d 栋且每栋恰好 1 个）%d**"
          % (len(houses), len(allv), a.min_houses, len(rv)))
    print("-" * 84)
    if a.dump_vocab:
        for cat, info in sorted(rv.items(), key=lambda kv: -kv[1]["n_houses"])[:40]:
            print("  %-40s 出现于 %d 栋" % (cat[:40], info["n_houses"]))
        print("-" * 84)
        print("被排除的（多实例 ⇒ 目标不唯一）前 15：")
        excluded = [(c, n) for c, n in allv.items() if c not in rv]
        for c, n in sorted(excluded, key=lambda kv: -kv[1])[:15]:
            print("  %-40s 共 %d 个实例" % (c[:40], n))
    print("=" * 84)
    print("读法：**这就是 spec 的 target_object 允许取值的全集。**")
    print("      词表外的东西 DSL 会 raise —— 卡 30 的 cabinet 就该在这里被挡住。")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"n_houses": len(houses), "realizable": rv,
                       "all_categories": dict(allv)}, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
