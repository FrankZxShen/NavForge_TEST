#!/usr/bin/env python3
"""训练 prompt 与评测 prompt 的逐字对拍。

# 为什么需要它

第 1 轮：probe 说训练极其成功（索引熵 1.968/2.0、`lift_given_category` +0.6），
评测 SR 却纹丝不动。原因不是欠训，是**两边在解不同格式的题**：

    索引        训练 全局 choice_index 0–3      评测 各类局部 enumerate()
    Memory 答案 "Memory Image i"                "Memory Image i"（2026-09-06 起两侧一致）
    Memory 子图 无                              无（裁图已废除，物体只以文本列出）
    目标图      训练 prompt 里没有位置          插在 Question 之后
    Frontier 标签 训练打 [Detected Objects]     评测 frontier_classes=None ⇒ 不打
    system 角色 训练全塞进 user                 评测是真的 system 消息

**补丁 0001 修好了塌缩，却是用改索引口径的方式修的** —— 等于引入了新的错配。
这类错配的共同特征是：**不报错、不掉指标、probe 全绿**，只是训了个没用的东西。
唯一能挡住它的是逐字对拍。

# 怎么对

两边的构造器都拿出来，喂**同一组合成候选**，把图片载荷换成 `<IMG:name>`
占位符后拼成纯文本，再逐行 diff。

    训练侧  verl.utils.nav_dataset.build_nav_prompt      （补丁 0004 抽成模块级函数）
    评测侧  src.eval_utils_gpt_goatbench.format_explore_prompt_evolver

评测侧是 `(text,)` / `(text, b64)` 的元组序列，训练侧是 `{"type": ...}` 的字典
序列 —— 先各自规范化成同一种 token 流再比。

# 允许的差异

只有一类：**图片内容本身**（训练给路径、评测给 base64）。其余任何差异都算错配。
措辞、空白、标点、索引写法、字段顺序都必须一致 —— 模型对这些是敏感的，
而且"看起来差不多"正是第 1 轮翻车的地方。

# 用法

    python -m tools.stage_a.prompt_parity --selftest
    python -m tools.stage_a.prompt_parity check --sage-root <SAGE> [--verbose]
    python -m tools.stage_a.prompt_parity dump  --sage-root <SAGE> --side train

退出码 0 = 逐字一致 ｜ 3 = 有差异（**别开训**）｜ 1 = 装不上/导不进
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import os
import sys

IMG = "<IMG:%s>"


# ---------------------------------------------------------------- 导入两侧

class _Any:
    """够用的假对象：怎么用都不炸。只为让**纯函数**的 prompt 构造器能被导进来。"""

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, _):
        return _Any()

    def __call__(self, *a, **k):
        return _Any()


def _stub(names):
    """给重依赖打桩。评测构造器本身不碰网络，但模块顶层 `import openai` 会。

    ★ 无条件替换，不做"装不上才打桩" —— 环境里装着**旧版** openai（没有
    `OpenAI` 类）时，那种判断会放行然后在 `from openai import OpenAI` 炸掉。
    对拍只需要纯函数，真 SDK 在与不在都不该影响结果。
    """
    import types
    for n in names:
        m = types.ModuleType(n)
        m.__getattr__ = lambda _k: _Any()
        m.OpenAI = _Any
        sys.modules[n] = m
    return list(names)


def _load(path, name):
    if not os.path.isfile(path):
        raise ImportError("找不到 %s" % path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_train_builder(sage_root):
    p = os.path.join(sage_root, "Evolution", "verl", "utils", "nav_dataset.py")
    mod = _load(p, "_nf_nav_dataset")
    if not hasattr(mod, "build_nav_prompt"):
        raise ImportError(
            "nav_dataset.py 里没有 build_nav_prompt —— 补丁 0004 没打。\n"
            "  没有它就无法对拍，而不对拍就会重演第 1 轮。")
    return mod


def load_eval_builder(sage_root):
    p = os.path.join(sage_root, "src", "eval_utils_gpt_goatbench.py")
    root = os.path.abspath(sage_root)
    if root not in sys.path:
        sys.path.insert(0, root)          # 让 `from src.const import *` 能解析
    _stub(["openai", "chromadb"])
    return _load(p, "_nf_eval_utils")


# ---------------------------------------------------------------- 规范化

def norm_train(content):
    """训练侧 [{"type":"text"|"image", ...}] → token 流。"""
    out = []
    for c in content:
        if c.get("type") == "text":
            out.append(("T", c["text"]))
        else:
            out.append(("I", os.path.basename(str(c.get("image", "")))))
    return _merge(out)


def norm_eval(content):
    """评测侧 [(text,)] / [(text, b64)] → token 流。

    b64 载荷换成占位名：我们约定合成样本里把 base64 位直接写成 `name`。
    """
    out = []
    for c in content:
        out.append(("T", c[0]))
        if len(c) == 2 and c[1] is not None:
            out.append(("I", str(c[1])))
    return _merge(out)


def _merge(toks):
    """相邻文本合并 —— 切分点不同不算差异，拼出来的字符串不同才算。"""
    out = []
    for kind, val in toks:
        if kind == "T" and out and out[-1][0] == "T":
            out[-1] = ("T", out[-1][1] + val)
        else:
            out.append((kind, val))
    return [t for t in out if not (t[0] == "T" and t[1] == "")]


def to_text(toks):
    return "".join(v if k == "T" else (IMG % v) for k, v in toks)


# ---------------------------------------------------------------- 合成样本

def synth(n_frontier=2, n_memory=2, answer_side="frontier", answer_at=1,
          image_goal=False, question="Can you find the candle holder?",
          answer="The candle holder is on the side table.", exp=""):
    """造一组两边都能吃的候选。图片一律用可读的占位名。"""
    fr = [{"path": "F%d.png" % i, "is_answer": False, "meta": {"labels": "sofa, lamp"}}
          for i in range(n_frontier)]
    me = [{"path": "M%d.png" % i, "is_answer": False,
           "meta": {"labels": "table, mug"},
           "object_crop_path": "M%d_obj0.png" % i,
           "object_name": "candle holder"} for i in range(n_memory)]
    if answer_side == "frontier" and fr:
        fr[answer_at]["is_answer"] = True
    elif me:
        me[answer_at]["is_answer"] = True
    return {"question": question, "answer": answer, "frontier": fr, "memory": me,
            "image_goal_path": "goal.png" if image_goal else None,
            "exp_section": exp}


def build_train(mod, s):
    return mod.build_nav_prompt(
        question=s["question"], frontier_imgs=s["frontier"],
        memory_imgs=s["memory"], answer=s["answer"],
        exp_section=s["exp_section"], image_goal_path=s["image_goal_path"])


def build_eval(mod, s):
    """把合成样本喂给评测构造器。base64 位直接放占位名。

    评测端的 `resize_base64_image` 会试着解占位名、失败后原样返回并打一行日志 ——
    对拍不受影响，把那行噪声吞掉即可。
    """
    import contextlib
    import io
    snapshot_imgs = {"rgb%d" % i: m["path"] for i, m in enumerate(s["memory"])}
    snapshot_crops = {"rgb%d" % i: [m["object_crop_path"]]
                      for i, m in enumerate(s["memory"])}
    snapshot_classes = {"rgb%d" % i: [m["object_name"]]
                        for i, m in enumerate(s["memory"])}
    with contextlib.redirect_stdout(io.StringIO()):
        return mod.format_explore_prompt_evolver(
            s["question"],
            [],                               # egocentric_imgs
            [f["path"] for f in s["frontier"]],
            snapshot_imgs,
            snapshot_classes,
            snapshot_crops,
            frontier_classes=None,
            egocentric_view=False,
            use_snapshot_class=True,
            image_goal=s["image_goal_path"],
            use_experience=False,
        )


# ---------------------------------------------------------------- 对拍

CASES = [
    ("基本：2 frontier + 2 memory，答案在 frontier[1]", {}),
    ("答案在 memory[0]", {"answer_side": "memory", "answer_at": 0}),
    ("★ 带目标图（image goal）", {"image_goal": True}),
    ("只有 frontier", {"n_memory": 0}),
    ("只有 memory", {"n_frontier": 0, "answer_side": "memory", "answer_at": 0}),
    ("单 frontier 单 memory", {"n_frontier": 1, "n_memory": 1, "answer_at": 0}),
    ("4 frontier，答案在末位", {"n_frontier": 4, "n_memory": 0, "answer_at": 3}),
    ("问题里带引号和撇号",
     {"question": "Could you find the object exactly described as the "
                  "'wooden chair with a red cushion'?"}),
]


def compare_one(tr_mod, ev_mod, s):
    _sys_t, c_t, imgs_t, gt = build_train(tr_mod, s)
    sys_e, c_e = build_eval(ev_mod, s)
    a = to_text(norm_train(c_t))
    b = to_text(norm_eval(c_e))
    return {"train": a, "eval": b, "same": a == b, "ground_truth": gt,
            "images": imgs_t, "sys_eval": sys_e}


def diff_text(a, b, n=1):
    return list(difflib.unified_diff(b.splitlines(), a.splitlines(),
                                     fromfile="eval", tofile="train",
                                     lineterm="", n=n))


def check(sage_root, verbose=False):
    tr = load_train_builder(sage_root)
    ev = load_eval_builder(sage_root)

    bad = 0
    print("\033[1m== prompt 对拍\033[0m  %s" % sage_root)

    # 系统提示词
    s0 = synth()
    r0 = compare_one(tr, ev, s0)
    sys_ok = tr.NAV_SYS_PROMPT == r0["sys_eval"]
    print("  [%s] system 提示词逐字一致" % ("OK  " if sys_ok else "FAIL"))
    if not sys_ok:
        bad += 1
        for l in diff_text(tr.NAV_SYS_PROMPT, r0["sys_eval"]):
            print("      " + l)

    for name, kw in CASES:
        r = compare_one(tr, ev, synth(**kw))
        print("  [%s] %s" % ("OK  " if r["same"] else "FAIL", name))
        if not r["same"]:
            bad += 1
            for l in diff_text(r["train"], r["eval"])[:24]:
                print("      " + l)
        elif verbose:
            print("      GT: %r" % r["ground_truth"])
            print("      图序: %s" % r["images"])

    # 答案格式：必须是评测能解析的两种之一
    import re
    fr_gt = compare_one(tr, ev, synth(answer_side="frontier", answer_at=1))["ground_truth"]
    me_gt = compare_one(tr, ev, synth(answer_side="memory", answer_at=1))["ground_truth"]
    f_ok = bool(re.match(r"^Frontier Image \d+\nReason: ", fr_gt))
    # ★ 2026-09-07：按名字选物体。GT 必须含 "Object <name>"。
    m_ok = bool(re.match(r"^Memory Image \d+,\s*Object\s+.+?\nAnswer: ", me_gt))
    m_has_obj = ", Object" in me_gt.split("\n")[0]
    print("  [%s] frontier GT 格式  %r" % ("OK  " if f_ok else "FAIL",
                                           fr_gt.split("\n")[0]))
    print("  [%s] memory   GT 格式  %r" % ("OK  " if m_ok else "FAIL",
                                           me_gt.split("\n")[0]))
    print("  [%s] ★ memory GT 含 ', Object <name>'" % ("OK  " if m_has_obj else "FAIL"))
    bad += (not f_ok) + (not m_ok) + (not m_has_obj)

    # 索引必须是各类局部（答案在 frontier[1] ⇒ 必须写 1，不是全局 ID）
    idx_ok = fr_gt.startswith("Frontier Image 1\n")
    print("  [%s] ★ 索引是各类局部编号（不是全局 choice_index）"
          % ("OK  " if idx_ok else "FAIL"))
    bad += (not idx_ok)

    # 图片顺序：目标图必须排在所有候选之前
    rg = compare_one(tr, ev, synth(image_goal=True))
    g_ok = rg["images"] and rg["images"][0] == "goal.png"
    print("  [%s] ★ 目标图排在候选图之前（<image> 占位对齐）"
          % ("OK  " if g_ok else "FAIL"))
    bad += (not g_ok)

    if bad:
        print("\033[31m  ★ %d 处不一致 —— 别开训\033[0m" % bad)
    else:
        print("\033[32m  ★ 逐字一致\033[0m")
    return 0 if bad == 0 else 3


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for n in ("check", "dump"):
        sp = sub.add_parser(n)
        sp.add_argument("--sage-root", required=True)
        sp.add_argument("--verbose", action="store_true")
        if n == "dump":
            sp.add_argument("--side", choices=("train", "eval"), default="train")
            sp.add_argument("--image-goal", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.print_help()
        return 1
    if a.cmd == "check":
        return check(a.sage_root, a.verbose)

    s = synth(image_goal=a.image_goal)
    if a.side == "train":
        mod = load_train_builder(a.sage_root)
        _s, c, imgs, gt = build_train(mod, s)
        print(to_text(norm_train(c)))
        print("\n--- ground_truth ---\n%s\n--- images ---\n%s" % (gt, imgs))
    else:
        mod = load_eval_builder(a.sage_root)
        sysp, c = build_eval(mod, s)
        print(sysp + to_text(norm_eval(c)))
    return 0


# ---------------------------------------------------------------- selftest

def _selftest():
    """不依赖 SAGE：验证规范化与 diff 本身是可靠的。"""
    ok = fail = 0

    def check_(name, cond, got=""):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s  got=%r" % (name, got))

    T = lambda s: {"type": "text", "text": s}
    I = lambda s: {"type": "image", "image": s}

    # 规范化：切分点不同但拼起来一样 ⇒ 视为相同
    a = norm_train([T("Question:\n"), T("Q?\n\n"), I("/x/F0.png"), T("end")])
    b = norm_eval([("Question:\nQ?\n\n",), ("", "F0.png"), ("end",)])
    check_("★ 文本切分点不同不算差异", to_text(a) == to_text(b), (to_text(a), to_text(b)))

    # 图片路径只取 basename（训练给全路径、评测给占位名）
    check_("图片只比 basename",
           to_text(norm_train([I("/very/long/path/M0.png")])) == "<IMG:M0.png>")

    # ★ 2026-09-07：两侧都带 Object <name>，必须判相同
    d1 = to_text(norm_train([T("Memory Image 0, Object candle holder\nAnswer: x")]))
    d2 = to_text(norm_eval([("Memory Image 0, Object candle holder\nAnswer: x",)]))
    check_("★ 两侧都带 Object <name> ⇒ 判相同", d1 == d2)
    # 物体名不同必须判不同
    e1 = to_text(norm_train([T("Memory Image 0, Object mug\nAnswer: x")]))
    e2 = to_text(norm_eval([("Memory Image 0, Object candle holder\nAnswer: x",)]))
    check_("★ 物体名不同会被判不同", e1 != e2)
    check_("diff 指出该行", any("Object" in l for l in diff_text(e1, e2)))
    # 一侧有 Object、另一侧没有 ⇒ 判不同
    f1 = to_text(norm_train([T("Memory Image 0\nAnswer: x")]))
    f2 = to_text(norm_eval([("Memory Image 0, Object mug\nAnswer: x",)]))
    check_("★ 一侧无 Object 会被判不同", f1 != f2)
    # ★ 裁图已废除：memory 段出现 Object 裁图必须判不同
    c1 = to_text(norm_train([T("Memory Image 0: "), I("M0.png"),
                             T("\n[Detected Objects]: sofa\n")]))
    c2 = to_text(norm_eval([("Memory Image 0: ", "M0.png"),
                            ("Object 0: sofa", "M0_obj0.png"), ("\n",)]))
    check_("★ memory 带 Object 裁图会被判不同", c1 != c2)

    g1 = to_text(norm_train([T("Frontier Image 2: "), I("F0.png")]))
    g2 = to_text(norm_eval([("Frontier Image 0: ", "F0.png")]))
    check_("★ 全局索引 vs 局部索引会被判不同", g1 != g2)

    l1 = to_text(norm_train([T("Frontier Image 0: "), I("F0.png"),
                             T("\n[Detected Objects]: sofa\n")]))
    l2 = to_text(norm_eval([("Frontier Image 0: ", "F0.png"), ("\n",)]))
    check_("★ frontier 多打 [Detected Objects] 会被判不同", l1 != l2)

    # 目标图位置
    p1 = to_text(norm_train([T("Question:\nQ"), I("goal.png"), T("\n\nDefs")]))
    p2 = to_text(norm_train([T("Question:\nQ\n\nDefs"), I("goal.png")]))
    check_("★ 目标图位置不同会被判不同", p1 != p2)
    check_("无目标图与有目标图不同",
           to_text(norm_train([T("Question:\nQ\n\n")])) != p1)

    # 空文本被丢弃，不产生假差异
    check_("空文本段不算差异",
           to_text(norm_eval([("", "F0.png")])) == "<IMG:F0.png>")

    # _merge 幂等
    m = _merge([("T", "a"), ("T", "b"), ("I", "x"), ("T", "c")])
    check_("相邻文本合并", m == [("T", "ab"), ("I", "x"), ("T", "c")], m)
    check_("_merge 幂等", _merge(m) == m)

    # synth 造出来的样本形状对
    s = synth(n_frontier=3, n_memory=1, answer_side="memory", answer_at=0)
    check_("synth：答案落在 memory[0]", s["memory"][0]["is_answer"] is True)
    check_("synth：frontier 都不是答案",
           all(not f["is_answer"] for f in s["frontier"]))
    check_("synth：memory 带 object_name", "object_name" in s["memory"][0])
    check_("synth：默认无目标图", synth()["image_goal_path"] is None)
    check_("synth：开了就有", synth(image_goal=True)["image_goal_path"] == "goal.png")

    # 没打补丁要给出可操作的报错
    import tempfile
    with tempfile.TemporaryDirectory() as w:
        d = os.path.join(w, "Evolution", "verl", "utils")
        os.makedirs(d)
        open(os.path.join(d, "nav_dataset.py"), "w").write("x = 1\n")
        try:
            load_train_builder(w); check_("缺 build_nav_prompt 要报错", False)
        except ImportError as e:
            check_("缺 build_nav_prompt 要报错", "补丁 0004" in str(e))
        try:
            load_train_builder(os.path.join(w, "nope"))
            check_("路径不存在要报错", False)
        except ImportError as e:
            check_("路径不存在要报错", "找不到" in str(e))

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
