#!/usr/bin/env python3
"""渲染指纹 —— 让"这批数据是不是用当前代码/配置渲的"变成可自动判断的事。

# 为什么要这个

第 1 轮踩过两次同一类坑：

  相机高度从 1.576 改到 1.5   ⇒ 已渲的 1.07 GB 全部作废，但**盘上看不出来**
  W26-005d 判据加进 arm_filter ⇒ 之前打的 42/42 包含 13 栋病灶，**也看不出来**

两次都是靠人记着"我改过代码所以要重渲"。**这不可靠** —— 忘一次就会把
旧口径的数据混进结果，而且不报错。

指纹把「渲染口径」压成一个短哈希，写进每个 CG-DATA 目录。开跑前比一次：
指纹不同 ⇒ 自动判定该重渲；相同 ⇒ 跳过，真正的断点续。

# 指纹包含什么

**只包含会改变像素或标注的东西**，不包含无关变动（注释、日志措辞）：

    渲染器源码       thor_render_poses.py 的 sha256（整文件 —— 宁可多重渲也不能漏）
    相机 / 几何参数   fov / 宽高 / label_mode / step_m / grid_size / max_poses / n_scan
    THOR commit
    资产库路径
    ★ SAGE 口径常量   SAGE_SENSOR_HEIGHT / AGENT_Y_OFFSET

不含：轮次号、臂名、seed、房子清单 —— 那些是"渲什么"，不是"怎么渲"。

# 用法

    python -m tools.stage_a.render_fingerprint --selftest
    python -m tools.stage_a.render_fingerprint compute --code-dir . \\
        --fov 120 --width 512 --height 512 --thor-commit 8524eadd...
    python -m tools.stage_a.render_fingerprint check --dir <CG-DATA-*> [同样的参数]
        退出码 0 = 指纹一致（可续跑）｜ 3 = 不一致（该重渲）｜ 4 = 没有指纹（旧数据）
    python -m tools.stage_a.render_fingerprint stamp --dir <CG-DATA-*> [同样的参数]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess

SCHEMA = "navforge.render_fingerprint.v1"
STAMP_NAME = ".render_fingerprint.json"

# 渲染器里这几个常量一变，像素就变 —— 单独抽出来，便于人读 diff
TRACKED_CONSTANTS = ("SAGE_SENSOR_HEIGHT", "THOR_DEFAULT_CAMERA_Y", "AGENT_Y_OFFSET")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _git_commit(code_dir):
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=code_dir,
                           capture_output=True, text=True, timeout=10)
        return (r.stdout or "").strip() or None
    except Exception:
        return None


def _constants(renderer_path):
    """从渲染器源码里读出被跟踪的常量值（人读 diff 用；哈希已含整文件）。"""
    out = {}
    try:
        src = open(renderer_path, encoding="utf-8").read()
        for name in TRACKED_CONSTANTS:
            m = re.search(r"^%s\s*=\s*([-\d.]+)" % re.escape(name), src, re.M)
            if m:
                out[name] = float(m.group(1))
    except Exception:
        pass
    return out


def compute(code_dir=".", fov=120, width=512, height=512, label_mode="seg",
            step_m=1.0, grid_size=0.25, max_poses=16, n_scan=40,
            thor_commit="", asset_root=""):
    """算指纹。**只纳入会改变像素或标注的东西。**"""
    renderer = os.path.join(code_dir, "tools", "stage_a", "thor_render_poses.py")
    payload = {
        "schema": SCHEMA,
        "renderer_sha256": _sha256_file(renderer) if os.path.isfile(renderer) else None,
        "renderer_constants": _constants(renderer),
        "fov": float(fov), "width": int(width), "height": int(height),
        "label_mode": str(label_mode), "step_m": float(step_m),
        "grid_size": float(grid_size), "max_poses": int(max_poses),
        "n_scan": int(n_scan),
        "thor_commit": str(thor_commit),
        # 资产库只取末两级：换机器时前缀会变，但内容一样
        "asset_root_tail": "/".join(str(asset_root).rstrip("/").split("/")[-2:]),
    }
    blob = json.dumps({k: v for k, v in sorted(payload.items())
                       if k != "schema"}, sort_keys=True, ensure_ascii=False)
    payload["fingerprint"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    # git commit 只作记录，**不进哈希** —— 无关提交不该触发全量重渲
    payload["git_commit"] = _git_commit(code_dir)
    return payload


def read_stamp(directory):
    p = os.path.join(directory, STAMP_NAME)
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def stamp(directory, fp):
    os.makedirs(directory, exist_ok=True)
    import datetime
    rec = dict(fp)
    rec["stamped_at"] = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(rec, open(os.path.join(directory, STAMP_NAME), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return rec


def diff(old, new):
    """哪些字段变了 —— 让"为什么要重渲"一眼可见。"""
    if not old:
        return ["（无指纹：旧数据或首次渲染）"]
    out = []
    for k in sorted(set(old) | set(new)):
        if k in ("fingerprint", "git_commit", "stamped_at", "schema"):
            continue
        a, b = old.get(k), new.get(k)
        if a != b:
            out.append("%s: %s → %s" % (k, a, b))
    return out or ["（字段相同但指纹不同 —— 不该发生，检查 compute）"]


def _add_common(ap):
    ap.add_argument("--code-dir", default=".")
    ap.add_argument("--fov", type=float, default=120)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--label-mode", default="seg")
    ap.add_argument("--step-m", type=float, default=1.0)
    ap.add_argument("--grid-size", type=float, default=0.25)
    ap.add_argument("--max-poses", type=int, default=16)
    ap.add_argument("--n-scan", type=int, default=40)
    ap.add_argument("--thor-commit", default="")
    ap.add_argument("--asset-root", default="")


def _fp_from_args(a):
    return compute(a.code_dir, a.fov, a.width, a.height, a.label_mode, a.step_m,
                   a.grid_size, a.max_poses, a.n_scan, a.thor_commit, a.asset_root)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("compute", "check", "stamp"):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name != "compute":
            sp.add_argument("--dir", required=True)
    a = ap.parse_args()

    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1

    fp = _fp_from_args(a)
    if a.cmd == "compute":
        print(fp["fingerprint"])
        return 0
    if a.cmd == "stamp":
        stamp(a.dir, fp)
        print("  指纹 %s → %s" % (fp["fingerprint"], a.dir))
        return 0

    old = read_stamp(a.dir)
    if old is None:
        print("  ★ %s 没有指纹（旧数据）⇒ 该重渲" % a.dir)
        return 4
    if old.get("fingerprint") == fp["fingerprint"]:
        print("  指纹一致 %s ⇒ 可续跑" % fp["fingerprint"])
        return 0
    print("  ★ 指纹不同 %s → %s ⇒ 该重渲" % (old.get("fingerprint"), fp["fingerprint"]))
    for line in diff(old, fp):
        print("     " + line)
    return 3


def _selftest():
    import tempfile

    ok = fail = 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s" % name)

    with tempfile.TemporaryDirectory() as w:
        # 造一个假渲染器
        rd = os.path.join(w, "tools", "stage_a")
        os.makedirs(rd)
        rp = os.path.join(rd, "thor_render_poses.py")
        open(rp, "w").write("SAGE_SENSOR_HEIGHT = 1.5\nTHOR_DEFAULT_CAMERA_Y = 1.576\n"
                            "AGENT_Y_OFFSET = -0.076\nx = 1\n")

        base = dict(code_dir=w, thor_commit="abc", asset_root="/a/2023_09_23/assets")
        f1 = compute(**base)
        check("指纹是 16 位十六进制",
              len(f1["fingerprint"]) == 16 and all(c in "0123456789abcdef"
                                                   for c in f1["fingerprint"]))
        check("读出了常量", f1["renderer_constants"]["SAGE_SENSOR_HEIGHT"] == 1.5)
        check("同输入同指纹", compute(**base)["fingerprint"] == f1["fingerprint"])

        # ★ 相机高度改了 → 指纹必须变（这正是第 1 轮踩的坑）
        open(rp, "w").write("SAGE_SENSOR_HEIGHT = 1.5\nTHOR_DEFAULT_CAMERA_Y = 1.576\n"
                            "AGENT_Y_OFFSET = 0.0\nx = 1\n")
        f2 = compute(**base)
        check("★ 改相机偏移 → 指纹变", f2["fingerprint"] != f1["fingerprint"])
        check("★ diff 指出是渲染器变了",
              any("renderer" in d for d in diff(f1, f2)))

        # 参数变 → 指纹变
        check("fov 变 → 指纹变", compute(fov=90, **base)["fingerprint"] != f2["fingerprint"])
        check("分辨率变 → 指纹变",
              compute(width=256, **base)["fingerprint"] != f2["fingerprint"])
        check("label_mode 变 → 指纹变",
              compute(label_mode="project", **base)["fingerprint"] != f2["fingerprint"])
        check("THOR commit 变 → 指纹变",
              compute(code_dir=w, thor_commit="xyz",
                      asset_root="/a/2023_09_23/assets")["fingerprint"] != f2["fingerprint"])
        # 资产库前缀变但末两级相同 → 指纹不变（换机器不该触发重渲）
        check("★ 资产库前缀变但内容同 → 指纹不变",
              compute(code_dir=w, thor_commit="abc",
                      asset_root="/other/2023_09_23/assets")["fingerprint"]
              == f2["fingerprint"])

        # stamp / read / check
        d = os.path.join(w, "CG-DATA-X")
        stamp(d, f2)
        check("盖章后能读回", read_stamp(d)["fingerprint"] == f2["fingerprint"])
        check("盖章带时间", "stamped_at" in read_stamp(d))
        check("无指纹目录读回 None", read_stamp(os.path.join(w, "nope")) is None)

        # 只改注释 → 指纹会变（整文件哈希；宁可多重渲也不漏）
        open(rp, "a").write("\n# 一句注释\n")
        check("整文件哈希：改注释也会变（保守，可接受）",
              compute(**base)["fingerprint"] != f2["fingerprint"])

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
