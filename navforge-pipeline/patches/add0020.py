#!/usr/bin/env python3
"""补 TrainerConfig 缺的两个字段 —— ray_trainer.py 引用了但 config.py 没定义。

  AttributeError: 'TrainerConfig' object has no attribute 'save_step_freq'

这是 SAGE fork 自身的不一致（ray_trainer.py 和 config.py 不同步），
不是 0018 引入的。默认值按现有代码的语义选，**行为一字不变**：

  save_step_freq = -1     ⇒ `if save_step_freq > 0 else save_freq` 走 else 分支，
                            等价于「这个字段不存在时本该有的行为」
  disable_save_limit=False ⇒ `if not disable_save_limit:` 为真，
                            保持 remove_obsolete_ckpt 照常按 save_limit 清理

用法:  python3 apply0020.py <SAGE 根目录>
再跑一次会说「已经打过」。
"""
import sys, os, ast

root = "/workdir/szx/NavForge_TEST/SAGE"
cfg = os.path.join(root, "Evolution/verl/trainer/config.py")
if not os.path.isfile(cfg):
    sys.exit("找不到 %s —— 第一个参数应当是 SAGE 根目录" % cfg)

s = open(cfg, encoding="utf-8").read()
if "save_step_freq" in s and "disable_save_limit" in s:
    print("已经打过了，无需重复。"); raise SystemExit(0)

OLD = ('    save_freq: int = -1\n'
       '    """save frequency, -1 means no saving"""\n')
NEW = ('    save_freq: int = -1\n'
       '    """save frequency, -1 means no saving"""\n'
       '    save_step_freq: int = -1\n'
       '    """按步保存的频率；-1 ⇒ 回落到 save_freq。\n'
       '\n'
       '    ray_trainer.py 引用了它但 TrainerConfig 从来没定义 —— 2026-08-21 补。\n'
       '    -1 使 `save_step_freq if save_step_freq > 0 else save_freq` 走 else，\n'
       '    行为与该字段本该有的语义一致。"""\n'
       '    disable_save_limit: bool = False\n'
       '    """True ⇒ 不按 save_limit 清理旧 checkpoint。同上，补的是缺失定义。"""\n')

if s.count(OLD) != 1:
    sys.exit("✗ 锚点命中 %d 次（应为 1）。把 config.py 发回来重算。" % s.count(OLD))

s = s.replace(OLD, NEW)
ast.parse(s)                                   # 写盘前先验语法
bak = cfg + ".bak-0020"
if not os.path.exists(bak):
    open(bak, "w", encoding="utf-8").write(open(cfg, encoding="utf-8").read())
open(cfg, "w", encoding="utf-8").write(s)
print("已改  %s" % cfg)

print("\n验收：")
a = sum(1 for l in open(cfg, encoding="utf-8") if l.startswith("    save_step_freq"))
b = sum(1 for l in open(cfg, encoding="utf-8") if l.startswith("    disable_save_limit"))
print("  save_step_freq      %d 行（应 =1）" % a)
print("  disable_save_limit  %d 行（应 =1）" % b)
print("  " + ("✅ 通过" if a == 1 and b == 1 else "✗ 不对，把 config.py 发回来"))
