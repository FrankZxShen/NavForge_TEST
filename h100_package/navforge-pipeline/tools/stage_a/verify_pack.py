#!/usr/bin/env python3
"""核验 A100 回传的归因包：帧是不是都在、组成长什么样。

用法：verify_pack.py <pack.json> <frames_dir> <包根目录>
退出码 0 = 可用；1 = 有缺帧，**不许往下走**。

为什么是硬闸门：缺帧不会报错，只会让归因悄悄退化成「纯文本猜」——
`_decision_prompt` 找不到图就只发文字，产出的 failure_reason 看着一样正常。
卡 47 栽过一次（第一次打包 0 帧）。
"""
import json
import os
import sys


def main():
    if len(sys.argv) < 4:
        print("用法: verify_pack.py <pack.json> <frames_dir> <root>")
        return 2
    pk, _fr, root = sys.argv[1], sys.argv[2], sys.argv[3]
    d = json.load(open(pk, encoding="utf-8"))
    tot = miss = 0
    examples = []
    for it in d.get("items", []):
        for im in it.get("candidate_images", []):
            tot += 1
            p = im.get("path") or ""
            full = p if os.path.isabs(p) else os.path.join(root, p)
            if not p or not os.path.isfile(full):
                miss += 1
                if len(examples) < 2:
                    examples.append(full or "(path 为空)")
    print("  归因包 %s" % os.path.basename(pk))
    print("    focus=%s ｜ 导出 %s 条 ｜ %s subtask / %s scene"
          % (d.get("focus"), d.get("n_exported"), d.get("n_subtasks_exported"),
             d.get("n_scenes_exported")))
    comp = d.get("composition_before_focus")
    if comp:
        tot_c = sum(comp.values()) or 1
        print("    失败机制组成（focus 前）: " + "　".join(
            "%s %d（%.1f%%）" % (k, v, 100.0 * v / tot_c)
            for k, v in sorted(comp.items(), key=lambda kv: -kv[1])))
    print("    帧: 引用 %d ｜ 缺 %d" % (tot, miss))
    if miss:
        print("  !! 有缺帧。**不往下走** —— 视觉归因会静默退化成纯文本猜测。")
        print("     先在 A100 上重跑 bin/attrib.sh，确认它报「缺 0」。示例：")
        for e in examples:
            print("       " + e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
