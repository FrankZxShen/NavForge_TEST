#!/usr/bin/env python3
"""**发卡前的合并守卫** —— 防止我把 Ubuntu 已经修好的东西静默回退。

# 事故（卡 31，两处）

| 文件 | Ubuntu 在卡 30 加的 | 我在卡 31 发出去的 | 后果 |
|---|---|---|---|
| `knob_dsl_semantic.py` | `_norm_room_type`（真房子的房间叫 "bedroom 1"） | **没有** | **所有真房子验收失败** |
| `holodeck_export.py` | `room_of` 字段 | **没有** | `geodesic_by_room` / `classify_xz` 全断 |

**根因是流程，不是手滑**：我在本地副本上改 → 打包 → 发出去；
而 Ubuntu 也在改他们那份。**两边从来没合并过。**
他们的修复明明在卡 30 的交付包里、就在我盘上，**我只是没看**。

⇒ 这个工具做一件事：**打包之前，把我要发的每个文件与"Ubuntu 最近一次交付的同名文件"
逐一比对，列出「他们有、我没有」的行**。有就必须先合并再发。

⚠ 它**不自动合并** —— 自动合并会制造更隐蔽的错误。它只负责**让我看见**。

用法：

    python -m tools.stage_a.merge_guard --selftest
    python -m tools.stage_a.merge_guard \\
      --mine code/tools/stage_a --theirs <解开的交付包>/code/tools/stage_a \\
      --files knob_dsl_semantic.py holodeck_export.py
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import re as _re

# 这些行没有信息量，不值得报（注释、空行、import 顺序变化）
_TRIVIAL = re.compile(r"^\s*(#.*)?$")


def lost_lines(mine_text, theirs_text):
    """他们有、我没有的**非平凡**行。这是"我是不是回退了他们"的直接证据。"""
    m = [ln for ln in mine_text.splitlines()]
    t = [ln for ln in theirs_text.splitlines()]
    out = []
    for ln in difflib.unified_diff(m, t, lineterm="", n=0):
        if ln.startswith("+") and not ln.startswith("+++"):
            body = ln[1:]
            if not _TRIVIAL.match(body):
                out.append(body)
    return out


def lost_symbols(mine_text, theirs_text):
    """他们定义了、我没定义的顶层符号（def/class/常量）—— 最要命的那一类。"""
    def syms(s):
        return set(re.findall(r"^(?:def|class)\s+(\w+)", s, re.M)) | \
            set(re.findall(r"^([A-Z_][A-Z0-9_]{2,})\s*=", s, re.M))
    return sorted(syms(theirs_text) - syms(mine_text))


def load_acks(path):
    """已确认的**故意删除**。格式：每行 `文件名 :: 行片段 :: 理由`。

    ★ 打包卡 32 时守卫报了一处：我把 `prior.get((cat, room))` 换成了
    `lift(cat, room)`（bug 4 的修复），那是**故意删的**。
    但"故意"不能靠我记得 —— **必须留痕**，否则下次同样的报警我会习惯性忽略，
    守卫就退化成噪声。所以确认要写进文件，带理由，跟着卡一起交付。
    """
    acks = []
    if not path or not os.path.isfile(path):
        return acks
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = [x.strip() for x in ln.split("::")]
            if len(parts) >= 3:
                acks.append({"file": parts[0], "frag": parts[1], "why": parts[2]})
    return acks


def _acked(fname, line, acks):
    return any(a["file"] == fname and a["frag"] and a["frag"] in line for a in acks)


def check_file(mine_path, theirs_path, acks=()):
    if not os.path.isfile(theirs_path):
        return {"file": os.path.basename(mine_path), "status": "他们没有这个文件",
                "lost_symbols": [], "n_lost_lines": 0, "lost_examples": []}
    if not os.path.isfile(mine_path):
        return {"file": os.path.basename(theirs_path), "status": "**我这边缺这个文件**",
                "lost_symbols": [], "n_lost_lines": -1, "lost_examples": []}
    with open(mine_path, encoding="utf-8") as fh:
        m = fh.read()
    with open(theirs_path, encoding="utf-8") as fh:
        t = fh.read()
    fname = os.path.basename(mine_path)
    ls = [x for x in lost_symbols(m, t)
          if not _acked(fname, x, acks)]
    ll = [x for x in lost_lines(m, t) if not _acked(fname, x, acks)]
    n_ack = len(lost_lines(m, t)) - len(ll)
    return {"file": fname, "n_acked": n_ack,
            "status": ("**会回退他们的修改**" if (ls or ll) else "干净"),
            "lost_symbols": ls, "n_lost_lines": len(ll), "lost_examples": ll[:6]}


def run(mine_dir, theirs_dir, files=None, acks=()):
    if not files:
        files = sorted(set(os.listdir(mine_dir)) | set(os.listdir(theirs_dir)))
        files = [f for f in files if f.endswith(".py") or f.endswith(".md")]
    rows = [check_file(os.path.join(mine_dir, f), os.path.join(theirs_dir, f), acks)
            for f in files]
    bad = [r for r in rows if r["lost_symbols"] or r["n_lost_lines"] > 0]
    return {"n_files": len(rows), "n_conflicts": len(bad), "rows": rows,
            "n_acked": sum(r.get("n_acked", 0) for r in rows)}


# ---------------------------------------------------------------------------
def selftest():
    import shutil
    import tempfile
    ok = True
    tmp = tempfile.mkdtemp(prefix="mg_")
    mine, theirs = os.path.join(tmp, "mine"), os.path.join(tmp, "theirs")
    os.makedirs(mine)
    os.makedirs(theirs)

    # ★ 复刻卡 31 的真实事故
    with open(os.path.join(mine, "knob.py"), "w", encoding="utf-8") as fh:
        fh.write("import re\n\n\ndef rooms_of(h):\n    return {}\n")
    with open(os.path.join(theirs, "knob.py"), "w", encoding="utf-8") as fh:
        fh.write("import re\n\n_ROOM_NUM = re.compile(r'\\s*\\d+$')\n\n\n"
                 "def _norm_room_type(t):\n    return _ROOM_NUM.sub('', t)\n\n\n"
                 "def rooms_of(h):\n    return {}\n")
    # 干净的：完全一致
    for d in (mine, theirs):
        with open(os.path.join(d, "same.py"), "w", encoding="utf-8") as fh:
            fh.write("def f():\n    return 1\n")
    # 只有注释差异 ⇒ 不该报
    with open(os.path.join(mine, "cmt.py"), "w", encoding="utf-8") as fh:
        fh.write("def g():\n    return 2\n")
    with open(os.path.join(theirs, "cmt.py"), "w", encoding="utf-8") as fh:
        fh.write("# 一句注释\ndef g():\n    return 2\n")

    r = run(mine, theirs)
    by = {x["file"]: x for x in r["rows"]}
    checks = [
        ("★ 复刻卡 31：`_norm_room_type` 只在他们那边 ⇒ 报出来",
         "_norm_room_type" in by["knob.py"]["lost_symbols"],
         by["knob.py"]["lost_symbols"]),
        ("★ 顶层常量也要查（`_ROOM_NUM` 这类）",
         by["knob.py"]["n_lost_lines"] >= 2, by["knob.py"]["n_lost_lines"]),
        ("完全一致的文件判干净", by["same.py"]["status"] == "干净",
         by["same.py"]["status"]),
        ("只差注释 ⇒ 不误报（否则每次都在噪声里找信号）",
         by["cmt.py"]["status"] == "干净", by["cmt.py"]["lost_examples"]),
        ("整体冲突计数正确", r["n_conflicts"] == 1, r["n_conflicts"]),
        # ★ 打包卡 32 时的真实场景：故意的删除也会被报，"故意"必须留痕
        ("★ 带理由确认之后不再报（但计数留痕）",
         _acked_run(mine, theirs)["n_conflicts"] == 0
         and _acked_run(mine, theirs)["n_acked"] >= 2,
         (_acked_run(mine, theirs)["n_conflicts"],
          _acked_run(mine, theirs)["n_acked"])),
        ("确认必须指名文件 —— 张冠李戴不生效",
         run(mine, theirs, acks=[{"file": "same.py", "frag": "_norm_room_type",
                                  "why": "x"}])["n_conflicts"] == 1, "scoped"),
        # 查的是**写模式**，不是"有没有 open" —— 读文件当然要 open（自测抓到过）
        ("★ 只报不改 —— 非自测部分没有任何写模式的 open",
         not _re.search(r'open\([^)]*["\']\s*[wax]', _src_before_selftest()),
         "read-only"),
    ]
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _src_before_selftest():
    src = open(__file__, encoding="utf-8").read()
    return src.split("def selftest")[0]


def _acked_run(mine, theirs):
    return run(mine, theirs, acks=[
        {"file": "knob.py", "frag": "_norm_room_type", "why": "selftest"},
        {"file": "knob.py", "frag": "_ROOM_NUM", "why": "selftest"}])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mine", default="")
    ap.add_argument("--theirs", default="", help="解开的最近一次交付包里的同名目录")
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--ack-file", default="",
                    help="已确认的故意删除（`文件 :: 行片段 :: 理由`，一行一条）。"
                         "**理由必须写**，否则下次同样的报警会被习惯性忽略")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.mine or not a.theirs:
        ap.error("需要 --mine 和 --theirs（或 --selftest）")

    acks = load_acks(a.ack_file)
    r = run(a.mine, a.theirs, a.files, acks)
    print("=" * 84)
    print("比对 %d 个文件 ｜ **会回退他们修改的：%d** ｜ 已确认的故意删除：%d"
          % (r["n_files"], r["n_conflicts"], r["n_acked"]))
    print("-" * 84)
    for row in r["rows"]:
        if not (row["lost_symbols"] or row["n_lost_lines"] > 0):
            continue
        print("[冲突] %-28s %s" % (row["file"], row["status"]))
        if row["lost_symbols"]:
            print("       他们定义了我没有的符号：%s" % ", ".join(row["lost_symbols"]))
        for ex in row["lost_examples"]:
            print("       + %s" % ex[:96])
    print("=" * 84)
    if r["n_conflicts"]:
        print("[FAIL] **先合并再打包。** 这个工具只让你看见，不替你合并 ——")
        print("       自动合并会制造更隐蔽的错误。")
        return 2
    print("[PASS] 没有回退风险，可以打包。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
