#!/usr/bin/env python3
"""**跑闸门 + 打包，一条命令。** 目的：让"闸门读的是旧产物"这件事**不可能发生**。

# 事故（连着三张卡）

| 卡 | 闸门读到 | tar 里实际是 |
|---|---|---|
| 34 | 「完成 3 / 阻塞 2」判 `[PASS]` | —（那是我的 bug，卡 35 已改三态） |
| 35 | 语料库 **5 栋** | **12 栋**，`c35_blocked.txt` 通篇只讲 DeepSeek（那轮用的是 Qwen） |
| 36 | `c36_rollouts_after_train.jsonl` **69 字节** | **42,487 字节**；`c36_train_log.json` 104 → **798** |

三次都是同一个形状：**最后一轮活儿干完了，没人回头重跑闸门。**
我在卡 36 里写了「打包前重跑闸门」这句话——**没用**。
纪律靠嘱咐是守不住的，**得靠没有第二条路**。

# 本模块怎么根治

    ① 闸门在**打包这一刻**跑，不是打包之前 —— 中间没有可以插进新产物的窗口
    ② 记下闸门看过的每个文件的 (size, mtime)；tar 建完**再核一遍**
       —— 打包过程中有人写文件，直接 FAIL
    ③ `FAIL`（有段落既没产物也没阻塞声明）**拒绝出 tar**
    ④ 自动带上 `*_receipt_check.json`，且它一定是这一次跑出来的

⚠ 本工具**不判断内容对不对**，只保证「闸门看的 = tar 里装的 = 此刻盘上的」。

用法：

    python -m tools.stage_a.pack_receipt --selftest
    python -m tools.stage_a.pack_receipt \\
      --manifest "$NAVFORGE_REPO/c37_manifest.txt" --root "$NAVFORGE_WORK" \\
      --blocked "$NAVFORGE_WORK/c37_blocked.txt" \\
      --extra "$NAVFORGE_WORK/c37_receipt.md" --extra "$CORPUS/manifest.jsonl" \\
      --code-dir "$NAVFORGE_REPO/code/tools/stage_a" \\
      --out "$NAVFORGE_WORK/navforge_card37_receipt.tar.gz"
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import tarfile
import tempfile

from . import check_receipt


def resolve(pattern, root=""):
    """和 `check_receipt.check_item` 用**同一套**展开规则 —— 否则两边看的不是一批文件。"""
    pat = pattern
    if root:
        pat = pat.replace("$WORK", root).replace("${WORK}", root)
    pat = os.path.expandvars(os.path.expanduser(pat))
    return sorted(p for p in glob.glob(pat) if os.path.isfile(p))


def manifest_files(manifest, root=""):
    """清单里所有**文件类**条目解析出的真实路径（metric 条目指向的文件也算）。"""
    out = []
    for it in manifest:
        # 指标行也把 `pattern` 当文件路径用（`load_manifest` 里 parts[2] 就存在这个键）
        pat = it.get("pattern")
        if pat:
            out.extend(resolve(pat, root))
    return sorted(set(out))


def fingerprint(paths):
    """(size, mtime_ns) —— 比 sha256 快得多，抓「打包中被改写」够用。"""
    fp = {}
    for p in paths:
        try:
            st = os.stat(p)
            fp[p] = (st.st_size, st.st_mtime_ns)
        except OSError:
            fp[p] = None
    return fp


def changed(before, after):
    return sorted(p for p in before if before[p] != after.get(p))


def _arcname(path, root=""):
    if root:
        r = os.path.abspath(root)
        a = os.path.abspath(path)
        if a.startswith(r + os.sep):
            return os.path.relpath(a, r)
    return os.path.basename(path)


def build_tar(out, members, root=""):
    """members: [(src_path, arcname)]。返回 sha256。"""
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        for src, arc in members:
            tf.add(src, arcname=arc)
    h = hashlib.sha256()
    with open(out, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def pack(manifest_path, root, blocked_path, out, extras=(), code_dir="",
         stem="", allow_fail=False):
    man = check_receipt.load_manifest(manifest_path)
    blk = check_receipt.load_blocked(blocked_path) if blocked_path else []

    watched = manifest_files(man, root)
    for e in extras:
        watched.extend(resolve(e, root))
    watched = sorted(set(watched))
    before = fingerprint(watched)

    # ① 闸门就在这一刻跑
    res = check_receipt.run(man, root=root, blocked=blk)

    stem = stem or os.path.splitext(os.path.basename(out))[0].replace(".tar", "")
    tmp = tempfile.mkdtemp(prefix="packreceipt_")
    chk = os.path.join(tmp, stem + "_check.json")
    with open(chk, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)

    if res["outcome"] == "FAIL" and not allow_fail:
        shutil.rmtree(tmp, ignore_errors=True)
        miss = [s["section"] for s in res["sections"]
                if not s["done"] and not s["blocked"]]
        return {"ok": False, "outcome": res["outcome"], "tar": "",
                "why": "**有段落既没产物也没阻塞声明**：%s —— 拒绝出 tar" % miss,
                "result": res}

    top = stem
    members = [(chk, os.path.join(top, os.path.basename(chk)))]
    for p in watched:
        members.append((p, os.path.join(top, _arcname(p, root))))
    if code_dir and os.path.isdir(code_dir):
        for f in sorted(glob.glob(os.path.join(code_dir, "*.py"))):
            members.append((f, os.path.join(top, "code", "tools", "stage_a",
                                            os.path.basename(f))))
    if blocked_path and os.path.isfile(blocked_path):
        members.append((blocked_path, os.path.join(top,
                                                   os.path.basename(blocked_path))))

    sha = build_tar(out, members, root)

    # ② tar 建完再核一遍：闸门看过的东西在打包过程中有没有被改写
    drift = changed(before, fingerprint(watched))
    return {"ok": not drift, "outcome": res["outcome"], "tar": out, "sha256": sha,
            "n_members": len(members), "drift": drift,
            "why": ("" if not drift else
                    "**打包过程中这些文件被改写了**：%s —— 闸门读的已经不是 tar 里的了"
                    % drift[:4]),
            "result": res}


# ---------------------------------------------------------------------------
def selftest():
    tmp = tempfile.mkdtemp(prefix="pr_")
    work = os.path.join(tmp, "work")
    os.makedirs(work)

    def w(name, n=400, obj=None):
        p = os.path.join(work, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) if obj else "x" * n)
        return p

    w("a.json", 400)
    w("b.json", 400)
    man_ok = os.path.join(tmp, "m_ok.txt")
    with open(man_ok, "w", encoding="utf-8") as fh:
        fh.write("甲 :: $WORK/a.json :: 100\n乙 :: $WORK/b.json :: 100\n")
    r_ok = pack(man_ok, work, "", os.path.join(tmp, "ok.tar.gz"))

    # 缺一段、且没有阻塞声明 ⇒ FAIL ⇒ 不许出 tar
    man_bad = os.path.join(tmp, "m_bad.txt")
    with open(man_bad, "w", encoding="utf-8") as fh:
        fh.write("甲 :: $WORK/a.json :: 100\n丙 :: $WORK/nope.json :: 100\n")
    bad_out = os.path.join(tmp, "bad.tar.gz")
    r_bad = pack(man_bad, work, "", bad_out)

    # 同样缺一段，但写了阻塞声明 ⇒ PARTIAL ⇒ 可以出 tar
    blk = os.path.join(tmp, "blk.txt")
    with open(blk, "w", encoding="utf-8") as fh:
        fh.write("丙 :: 依赖上游 :: 试了 X 和 Y\n")
    r_part = pack(man_bad, work, blk, os.path.join(tmp, "part.tar.gz"))

    # ★ 关键一条：模拟卡 35/36 —— 闸门跑完之后产物被改写
    real_run = check_receipt.run
    def _run_then_touch(*a, **kw):                                # noqa: ANN001
        out = real_run(*a, **kw)
        w("a.json", 9000)                     # 干完最后一轮活儿，文件变大了
        return out
    check_receipt.run = _run_then_touch
    try:
        r_drift = pack(man_ok, work, "", os.path.join(tmp, "drift.tar.gz"))
    finally:
        check_receipt.run = real_run

    w("m.json", obj={"rate": 0.9})
    man_metric = os.path.join(tmp, "m_metric.txt")
    with open(man_metric, "w", encoding="utf-8") as fh:
        fh.write("甲 :: metric :: $WORK/m.json :: rate :: 0.5\n")

    names = []
    with tarfile.open(os.path.join(tmp, "ok.tar.gz")) as tf:
        names = tf.getnames()

    checks = [
        ("正常情况出 tar 且 outcome=PASS",
         r_ok["ok"] and r_ok["outcome"] == "PASS", r_ok["outcome"]),
        ("tar 里自动带上这一次跑出来的 check.json",
         any(n.endswith("_check.json") for n in names),
         [n for n in names if n.endswith(".json")][:3]),
        ("清单里的产物都进了 tar",
         sum(1 for n in names if n.endswith(("a.json", "b.json"))) == 2, names),
        ("★ FAIL（没产物也没声明）拒绝出 tar",
         (not r_bad["ok"]) and r_bad["outcome"] == "FAIL"
         and not os.path.exists(bad_out), r_bad["outcome"]),
        ("有阻塞声明 ⇒ PARTIAL ⇒ 允许出 tar",
         r_part["ok"] and r_part["outcome"] == "PARTIAL", r_part["outcome"]),
        ("★★ 闸门跑完后产物被改写 ⇒ 判 drift（卡 35/36 那个形状）",
         (not r_drift["ok"]) and any(p.endswith("a.json")
                                     for p in r_drift["drift"]), r_drift["drift"]),
        ("drift 情况给出人话原因", "被改写" in r_drift["why"], r_drift["why"][:24]),
        ("sha256 是 64 位十六进制", len(r_ok.get("sha256", "")) == 64,
         r_ok.get("sha256", "")[:12]),
        ("路径展开与 check_receipt 一致（$WORK）",
         resolve("$WORK/a.json", work) == [os.path.join(work, "a.json")], "ok"),
        ("★ 指标行指向的文件也被盯住（否则它改了没人发现）",
         manifest_files(check_receipt.load_manifest(man_metric), work)
         == [os.path.join(work, "m.json")], "ok"),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-52s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--root", default="", help="替换清单里的 $WORK")
    ap.add_argument("--blocked", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--extra", action="append", default=[],
                    help="额外要装进 tar 的文件（可重复；支持通配和 $WORK）")
    ap.add_argument("--code-dir", default="", help="改动过的代码目录（*.py）")
    ap.add_argument("--allow-fail", action="store_true",
                    help="**别用**。除非 PI 明确要求把 FAIL 的现场发回来")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.manifest and a.out):
        ap.error("需要 --manifest 和 --out（或 --selftest）")

    r = pack(a.manifest, a.root, a.blocked, a.out, extras=a.extra,
             code_dir=a.code_dir, allow_fail=a.allow_fail)
    print("=" * 84)
    print("闸门 = %s ｜ 装进 tar %d 个文件" % (r["outcome"], r.get("n_members", 0)))
    if not r["ok"]:
        print("[FAIL] %s" % r["why"])
        return 2
    print("[OK] %s" % r["tar"])
    print("     sha256 %s" % r["sha256"])
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
