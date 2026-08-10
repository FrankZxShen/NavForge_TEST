#!/usr/bin/env python3
"""**冻结语料库** —— 内容寻址 + 清单 + 只追加。目的只有一个：**别再丢现场**。

# 事故

卡 30 生成 16 栋（5 小时），卡 31 在其上测出 **87% stuck**。
卡 33 往 `c30_houses/` 里放了别的房子，**glob 照样命中，内容却换了**。
卡 34 确认：**那 16 栋不在盘上了，87% stuck 的唯一现场永久丢失。**

根因不是手滑，是**没有留存制度**：产物写进一个会被复用的目录，没有清单、没有校验。

# 三条制度（就三条，别再多）

    ① **内容寻址**：文件按 sha256 前 12 位命名，`<corpus>/houses/<hash>.json`
       —— 同一份内容永远同一个名字，覆盖不可能发生
    ② **只追加**：`add` 只会新增；已存在的哈希直接跳过。**没有 delete**
    ③ **清单**：`manifest.jsonl` 一行一条，记 hash / 来源 query / 时间 / 标签
       —— 想知道"卡 31 用的是哪批"，查标签即可

# 用法

    python -m tools.stage_a.corpus --selftest
    python -m tools.stage_a.corpus --root $WORK/corpus add --tag c35_batch1 house*.json
    python -m tools.stage_a.corpus --root $WORK/corpus verify
    python -m tools.stage_a.corpus --root $WORK/corpus list --tag c35_batch1
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _paths(root):
    return os.path.join(root, "houses"), os.path.join(root, "manifest.jsonl")


def add(root, files, tag="", meta=None):
    hdir, man = _paths(root)
    os.makedirs(hdir, exist_ok=True)
    known = {r["hash"] for r in read_manifest(root)}
    added, dup = [], []
    with open(man, "a", encoding="utf-8") as mf:
        for f in files:
            if not os.path.isfile(f):
                continue
            h = _sha(f)[:12]
            dst = os.path.join(hdir, h + os.path.splitext(f)[1])
            if h in known:
                dup.append(h)                       # ② 只追加：已有就跳过
                continue
            shutil.copyfile(f, dst)
            rec = {"hash": h, "file": os.path.basename(dst), "src": f, "tag": tag,
                   "bytes": os.path.getsize(dst),
                   "ts": datetime.datetime.now().isoformat(timespec="seconds")}
            if meta:
                rec.update(meta)
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            known.add(h)
            added.append(h)
    return {"added": added, "duplicates": dup, "n_total": len(known)}


def read_manifest(root):
    _hdir, man = _paths(root)
    if not os.path.isfile(man):
        return []
    out = []
    with open(man, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def verify(root):
    """清单里每一条都还在、且内容没变。**这是"现场还在不在"的唯一权威判据。**"""
    hdir, _man = _paths(root)
    recs = read_manifest(root)
    missing, corrupt = [], []
    for r in recs:
        p = os.path.join(hdir, r["file"])
        if not os.path.isfile(p):
            missing.append(r["hash"])
        elif _sha(p)[:12] != r["hash"]:
            corrupt.append(r["hash"])
    return {"n": len(recs), "missing": missing, "corrupt": corrupt,
            "ok": not missing and not corrupt,
            "tags": sorted({r.get("tag", "") for r in recs})}


def resolve(root, tag=None):
    """按标签取出文件路径列表 —— 实验只许从这里拿房子，不许直接 glob 目录。"""
    hdir, _ = _paths(root)
    return [os.path.join(hdir, r["file"]) for r in read_manifest(root)
            if (tag is None or r.get("tag") == tag)]


# ---------------------------------------------------------------------------
def selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="corpus_")
    src, root = os.path.join(tmp, "src"), os.path.join(tmp, "corpus")
    os.makedirs(src)
    for i in range(3):
        with open(os.path.join(src, "h%d.json" % i), "w", encoding="utf-8") as fh:
            json.dump({"rooms": [{"id": i}]}, fh)
    files = sorted(glob.glob(os.path.join(src, "*.json")))

    r1 = add(root, files, tag="b1")
    r2 = add(root, files, tag="b1")                 # 再加一次
    # 同内容不同文件名
    shutil.copyfile(files[0], os.path.join(src, "copy.json"))
    r3 = add(root, [os.path.join(src, "copy.json")], tag="b2")
    v_ok = verify(root)
    # 模拟"现场被人动了"
    hdir, _ = _paths(root)
    victim = os.path.join(hdir, os.listdir(hdir)[0])
    with open(victim, "w", encoding="utf-8") as fh:
        fh.write("tampered")
    v_bad = verify(root)

    checks = [
        ("三份都进库", len(r1["added"]) == 3, r1["added"]),
        ("★ 重复添加不会新增（只追加、不覆盖）",
         r2["added"] == [] and len(r2["duplicates"]) == 3, r2["duplicates"]),
        ("★ 同内容不同文件名 ⇒ 认成同一份（内容寻址）",
         r3["added"] == [], r3["duplicates"]),
        ("verify 通过", v_ok["ok"] and v_ok["n"] == 3, v_ok["n"]),
        ("★ 内容被改动 ⇒ verify 判 corrupt（这就是「现场还在不在」）",
         not v_bad["ok"] and v_bad["corrupt"], v_bad["corrupt"]),
        ("按标签取得回来", len(resolve(root, "b1")) == 3, len(resolve(root, "b1"))),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="")
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    a1 = sub.add_parser("add")
    a1.add_argument("files", nargs="+")
    a1.add_argument("--tag", default="")
    sub.add_parser("verify")
    a3 = sub.add_parser("list")
    a3.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.root:
        ap.error("需要 --root")

    if a.cmd == "add":
        files = []
        for pat in a.files:
            files.extend(sorted(glob.glob(pat)) or [pat])
        r = add(a.root, files, tag=a.tag)
        print("入库 %d ｜ 已有跳过 %d ｜ 库内共 %d"
              % (len(r["added"]), len(r["duplicates"]), r["n_total"]))
        return 0
    if a.cmd == "verify":
        v = verify(a.root)
        print("清单 %d 条 ｜ 缺失 %d ｜ 内容变了 %d ｜ 标签 %s"
              % (v["n"], len(v["missing"]), len(v["corrupt"]), v["tags"]))
        if not v["ok"]:
            print("[FAIL] **现场不完整** —— 缺失 %s ｜ 损坏 %s"
                  % (v["missing"][:5], v["corrupt"][:5]))
            return 2
        print("[PASS] 语料库完整。")
        return 0
    if a.cmd == "list":
        for p in resolve(a.root, a.tag):
            print(p)
        return 0
    ap.error("需要子命令 add / verify / list")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
