#!/usr/bin/env python3
"""**回执完整性闸门** —— 把"每一步都跑完"从口头纪律变成机器判定。

# 为什么非有不可

| 卡 | B 线状态 |
|---|---|
| 31 | 全部跳过（理由："A 线发现了更根本的问题"） |
| 32 | **全部跳过**（B1/B2/B3 未执行，B4 只出方案） |

而卡 32 的**第一页第一条**写着：

> 🚩 **本卡首要纪律：B 线独立执行，不许因为 A 线的发现而跳过。**

**两轮明文纪律没起作用。** 问题不在能力——B1 是 `--scan-only`、根本不跑执行体，
B4 是纯代码 30 行。问题在于**"跳过"没有代价，而"跳过的理由"总是听起来合理**。

⇒ 本模块把它变成**产物存在性检查**：卡里列出必交产物清单，
交付前跑一遍，**缺一项就 FAIL，回执不许发**。

三条设计纪律：

    ① **只查产物存不存在、够不够实**，不查内容对不对（内容归各自的闸门）
    ② **不接受"理由"** —— 跳过就是缺，理由写在回执正文里，但不改变判定
    ③ 允许 `blocked`，但**必须写明被什么阻塞、以及试过什么**（留痕，不是免责）

清单格式（YAML 太重，用最简的三段式）：

    # 段落 :: 产物路径（可含 * ）:: 最小字节数
    B1 :: $WORK/c33_camera_*.txt :: 200
    B1 :: $WORK/c33_camera_table.md :: 100
    A2 :: $WORK/c33_viz_stuck_traj.png :: 20000

用法：

    python -m tools.stage_a.check_receipt --selftest
    python -m tools.stage_a.check_receipt --manifest c33_manifest.txt --root "$NAVFORGE_WORK"
"""

from __future__ import annotations

import argparse
import glob
import json
import os

# 图片小于这个字节数基本是空图 / 只有坐标轴
MIN_PNG = 8000


def load_manifest(path):
    """`段落 :: 路径 :: 最小字节` 三段式。`#` 开头是注释。"""
    items = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = [x.strip() for x in ln.split("::")]
            if len(parts) < 2:
                continue
            sec, pat = parts[0], parts[1]
            # 指标行：`段落 :: metric :: 文件 :: JSON键路径 :: 下限`
            if pat == "metric" and len(parts) >= 5:
                try:
                    floor = float(parts[4])
                except ValueError:
                    floor = 0.0
                items.append({"section": sec, "kind": "metric",
                              "pattern": parts[2], "key": parts[3], "floor": floor})
                continue
            try:
                lo = int(parts[2]) if len(parts) > 2 else 0
            except ValueError:
                lo = 0
            if lo == 0 and pat.lower().endswith(".png"):
                lo = MIN_PNG
            items.append({"section": sec, "pattern": pat, "min_bytes": lo})
    return items


def _dig(obj, dotted):
    cur = obj
    for k in dotted.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur


def check_metric(item, root=""):
    """★ 卡 34 加：**产物存在 ≠ 能力还在**。

    卡 33 把"Holodeck 生成成功率 100% → 0%"写成了 ✅ 段落里的一句附注 ——
    因为闸门只查文件在不在，而他们确实交了文件。
    ⇒ 清单现在可以要求"某个 JSON 里的某个数 ≥ 阈值"，**能力归零就必须 FAIL**。
    """
    path = item["pattern"]
    if root:
        path = path.replace("$WORK", root).replace("${WORK}", root)
    path = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isfile(path):
        return {"section": item["section"], "pattern": "%s[%s]" % (path, item["key"]),
                "n_found": 0, "n_big_enough": 0, "max_bytes": 0,
                "min_bytes_required": 0, "ok": False, "why": "**指标文件不存在**"}
    try:
        with open(path, encoding="utf-8") as fh:
            v = _dig(json.load(fh), item["key"])
    except Exception as exc:                                   # noqa: BLE001
        v = None
        item = dict(item, _err=str(exc)[:60])
    ok = isinstance(v, (int, float)) and float(v) >= item["floor"]
    return {"section": item["section"],
            "pattern": "%s[%s]" % (os.path.basename(path), item["key"]),
            "n_found": 1, "n_big_enough": int(ok), "max_bytes": 0,
            "min_bytes_required": item["floor"], "ok": ok, "value": v,
            "why": ("%.4g ≥ %.4g" % (v, item["floor"]) if ok else
                    ("键 %r 读不到" % item["key"] if v is None else
                     "**%.4g < %.4g —— 能力掉下去了，不算完成**"
                     % (v, item["floor"])))}


def check_item(item, root=""):
    if item.get("kind") == "metric":
        return check_metric(item, root)
    pat = item["pattern"]
    if root:
        pat = pat.replace("$WORK", root).replace("${WORK}", root)
    pat = os.path.expandvars(os.path.expanduser(pat))
    hits = sorted(glob.glob(pat))
    sizes = [os.path.getsize(h) for h in hits if os.path.isfile(h)]
    big = [s for s in sizes if s >= item["min_bytes"]]
    return {"section": item["section"], "pattern": item["pattern"],
            "n_found": len(hits), "n_big_enough": len(big),
            "max_bytes": max(sizes) if sizes else 0,
            "min_bytes_required": item["min_bytes"],
            "ok": bool(big),
            "why": ("有" if big else
                    ("**一个都没有**" if not hits else
                     "找到 %d 个但都小于 %d 字节（多半是空产物）"
                     % (len(hits), item["min_bytes"])))}


def run(manifest, root="", blocked=None):
    blocked = {b["section"]: b for b in (blocked or [])}
    rows = [check_item(it, root) for it in manifest]
    by_sec = {}
    for r in rows:
        by_sec.setdefault(r["section"], []).append(r)

    secs = []
    for sec in sorted(by_sec):
        rs = by_sec[sec]
        done = all(r["ok"] for r in rs)
        b = blocked.get(sec)
        secs.append({"section": sec, "n_items": len(rs),
                     "n_ok": sum(1 for r in rs if r["ok"]),
                     "done": done,
                     "blocked": bool(b) and not done,
                     "blocked_by": (b or {}).get("by", ""),
                     "tried": (b or {}).get("tried", ""),
                     "items": rs})
    n_done = sum(1 for s in secs if s["done"])
    n_blocked = sum(1 for s in secs if s["blocked"])
    n_missing = len(secs) - n_done - n_blocked
    # ★★ 卡 35 修（我的 bug）：原来 `complete = n_missing == 0`，
    #   于是卡 34「完成 3 / 阻塞 2 / 缺失 0」照样打印 "[PASS] 回执可以发"
    #   —— 而那两段**根本没有产物**。docstring 写着"blocked 也不算 complete"，
    #   实现却不是。自测当时过了是因为那个 fixture 里同时还有 missing。
    #   改成三态：PASS（全做完）/ PARTIAL（有记录在案的阻塞）/ FAIL（有缺失）。
    outcome = ("PASS" if (n_missing == 0 and n_blocked == 0) else
               ("PARTIAL" if n_missing == 0 else "FAIL"))
    return {"n_sections": len(secs), "n_done": n_done,
            "n_blocked": n_blocked, "n_missing": n_missing,
            "outcome": outcome, "complete": outcome == "PASS",
            "sections": secs}


def load_blocked(path):
    """`段落 :: 被什么阻塞 :: 试过什么`。**两项都必须写**，否则不算有效声明。"""
    out = []
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = [x.strip() for x in ln.split("::")]
            # ★ 三段齐全才算数 —— 只写"被阻塞了"不算，必须写**试过什么**
            if len(p) >= 3 and p[1] and p[2]:
                out.append({"section": p[0], "by": p[1], "tried": p[2]})
    return out


# ---------------------------------------------------------------------------
def selftest():
    import shutil
    import tempfile
    ok = True
    tmp = tempfile.mkdtemp(prefix="crcpt_")
    os.makedirs(os.path.join(tmp, "out"), exist_ok=True)

    def mk(name, n):
        fp = os.path.join(tmp, "out", name)
        with open(fp, "wb") as fh:
            fh.write(b"x" * n)
        return fp
    mk("a_done.txt", 500)
    mk("b_empty.txt", 10)             # 存在但太小 = 空产物
    mk("viz_ok.png", 30000)
    mk("viz_blank.png", 1200)         # 空图

    man = [
        {"section": "A", "pattern": os.path.join(tmp, "out", "a_done.txt"),
         "min_bytes": 100},
        {"section": "B", "pattern": os.path.join(tmp, "out", "b_empty.txt"),
         "min_bytes": 100},
        {"section": "C", "pattern": os.path.join(tmp, "out", "never.txt"),
         "min_bytes": 100},
        {"section": "VIZ", "pattern": os.path.join(tmp, "out", "viz_ok.png"),
         "min_bytes": MIN_PNG},
        {"section": "VIZ2", "pattern": os.path.join(tmp, "out", "viz_blank.png"),
         "min_bytes": MIN_PNG},
    ]
    r = run(man)
    by = {s["section"]: s for s in r["sections"]}

    # 阻塞声明：三段齐全 vs 只写两段
    bfile = os.path.join(tmp, "blocked.txt")
    with open(bfile, "w", encoding="utf-8") as fh:
        fh.write("C :: cloudrendering 起不来 :: 试了 xvfb 与 gpu_device 0/1\n"
                 "B :: 没时间\n")           # ← 缺"试过什么"，不算数
    bl = load_blocked(bfile)
    r2 = run(man, blocked=bl)
    by2 = {s["section"]: s for s in r2["sections"]}

    checks = [
        ("产物齐全 ⇒ 该段 done", by["A"]["done"], by["A"]["items"][0]["why"]),
        ("★ 文件在但太小（空产物）⇒ 不算完成",
         not by["B"]["done"], by["B"]["items"][0]["why"]),
        ("★ 文件根本不存在 ⇒ 不算完成（这就是「跳过」）",
         not by["C"]["done"], by["C"]["items"][0]["why"]),
        ("★ 空白图（<8KB）判不通过 —— 只交个坐标轴不算交图",
         not by["VIZ2"]["done"] and by["VIZ"]["done"],
         (by["VIZ2"]["items"][0]["max_bytes"], by["VIZ"]["items"][0]["max_bytes"])),
        ("整体判定：有缺失就 not complete", not r["complete"], r["n_missing"]),
        # --- ★ 阻塞声明的纪律 ---
        ("★ 写明「被什么阻塞 + 试过什么」⇒ 记为 blocked，不记为 missing",
         by2["C"]["blocked"] and not by2["C"]["done"], by2["C"]["blocked_by"]),
        ("★ 只写「没时间」不算阻塞声明（缺「试过什么」）",
         not by2["B"]["blocked"], "rejected"),
        # ★ 卡 35：卡 34 出现「完成3/阻塞2/缺失0」却打印 [PASS]，是我这条实现与
        #   声明不符。三态之后：只有阻塞、没有缺失 ⇒ PARTIAL，不是 PASS。
        ("★ 只有阻塞、没有缺失 ⇒ PARTIAL（不是 PASS，也不是 FAIL）",
         _only_blocked_run(tmp)["outcome"] == "PARTIAL",
         _only_blocked_run(tmp)["outcome"]),
        ("★ blocked 不算 complete —— 留痕不是免责",
         not r2["complete"] and r2["outcome"] == "FAIL",
         (r2["outcome"], r2["n_blocked"], r2["n_missing"])),
        ("已完成的段落不会被阻塞声明覆盖",
         by2["A"]["done"] and not by2["A"]["blocked"], "ok"),
        # ★ 卡 34：能力归零必须 FAIL，光交文件不算
        ("★ 指标达标 ⇒ 过", _mrun(tmp, 0.5)["complete"], "ok"),
        ("★ 指标掉到 0（生成成功率 100%→0%）⇒ **FAIL**，不许标 ✅",
         not _mrun(tmp, 0.5, val=0.0)["complete"],
         _mrun(tmp, 0.5, val=0.0)["sections"][0]["items"][0]["why"]),
        ("指标键读不到 ⇒ FAIL 而不是当 0 混过去",
         not _mrun(tmp, 0.5, key="nope")["complete"], "missing-key"),
        ("通配符能匹配多个产物",
         check_item({"section": "X",
                     "pattern": os.path.join(tmp, "out", "*.png"),
                     "min_bytes": MIN_PNG})["n_found"] == 2, "glob"),
    ]
    for lab, good, got in checks:
        print("[%s] %-56s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _only_blocked_run(tmp):
    """一个做完、一个阻塞且有合格声明、零缺失 ⇒ 应当是 PARTIAL。"""
    man = [{"section": "A", "pattern": os.path.join(tmp, "out", "a_done.txt"),
            "min_bytes": 100},
           {"section": "C", "pattern": os.path.join(tmp, "out", "never.txt"),
            "min_bytes": 100}]
    return run(man, blocked=[{"section": "C", "by": "起不来", "tried": "试了 A/B/C"}])


def _mrun(tmp, floor, val=0.9, key="rate"):
    fp = os.path.join(tmp, "m.json")
    with open(fp, "w", encoding="utf-8") as fh:
        json.dump({"rate": val}, fh)
    return run([{"section": "M", "kind": "metric", "pattern": fp,
                 "key": key, "floor": floor}])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--root", default="", help="替换清单里的 $WORK")
    ap.add_argument("--blocked", default="",
                    help="阻塞声明：`段落 :: 被什么阻塞 :: 试过什么`（三段都必须写）")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.manifest:
        ap.error("需要 --manifest（或 --selftest）")

    r = run(load_manifest(a.manifest), a.root, load_blocked(a.blocked))
    print("=" * 88)
    print("段落 %d ｜ **完成 %d ｜ 声明阻塞 %d ｜ 缺失 %d**"
          % (r["n_sections"], r["n_done"], r["n_blocked"], r["n_missing"]))
    print("-" * 88)
    for s in r["sections"]:
        tag = "DONE" if s["done"] else ("BLOCKED" if s["blocked"] else "**MISSING**")
        print("[%-11s] %-6s %d/%d 项" % (tag, s["section"], s["n_ok"], s["n_items"]))
        if s["blocked"]:
            print("              被阻塞于：%s ｜ 试过：%s" % (s["blocked_by"], s["tried"]))
        for it in s["items"]:
            if not it["ok"]:
                print("              ✗ %s —— %s" % (it["pattern"], it["why"]))
    print("=" * 88)
    if r["outcome"] == "PASS":
        print("[PASS] 全部段落都有实产物，回执可以发。")
    elif r["outcome"] == "PARTIAL":
        print("[PARTIAL] **有 %d 个段落没有产物，但写了合格的阻塞声明。**"
              % r["n_blocked"])
        print("          回执可以发，但**这些段落算欠着的**，下一张卡要接着做。")
    else:
        print("[FAIL] **有段落没有产物。回执先别发。**")
        print("       跳过就是缺 —— 理由写在正文里可以，但不改变这里的判定。")
        print("       真跑不动就写阻塞声明（--blocked），"
              "**必须写明被什么阻塞、以及试过什么**。")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return {"PASS": 0, "PARTIAL": 1, "FAIL": 2}[r["outcome"]]


if __name__ == "__main__":
    raise SystemExit(main())
