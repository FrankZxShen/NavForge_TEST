#!/usr/bin/env python3
"""直接把 0018 的四处改动写进文件。不依赖 git、不依赖 cwd。
用法:  python3 apply0018.py <SAGE 根目录>
再跑一次会说「已经打过」，不会重复插入。"""
import sys, os

root = "/workdir/szx/NavForge_TEST/SAGE"
cfg = os.path.join(root, "Evolution/verl/trainer/config.py")
ray = os.path.join(root, "Evolution/verl/trainer/ray_trainer.py")
for f in (cfg, ray):
    if not os.path.isfile(f):
        sys.exit("找不到 %s —— 第一个参数应当是 SAGE 根目录" % f)

EDITS = [
 (cfg, "target_effective_steps",
  '    max_steps: Optional[int] = None\n'
  '    """max steps for training, if specified, total_epochs is ignored"""\n',
  '    max_steps: Optional[int] = None\n'
  '    """max steps for training, if specified, total_epochs is ignored"""\n'
  '    target_effective_steps: Optional[float] = None\n'
  '    """★ r1c: 训到「累计有效步数」达标即停，用于跨臂对齐真实梯度预算。\n'
  '\n'
  '    有效步数 = Σ_step effective_group_rate（组内奖励非全同的组占比）。\n'
  '    名义步数相同不等于梯度预算相同：r1b 实测 D 臂 0.159 vs R 臂 0.199。\n'
  '    None = 不启用（保持原行为）。需 algorithm.online_filtering=true 才有意义。"""\n'),

 (ray, "_egr = total_eff_groups",
  '                    metrics["train/effective_group_rate"] = total_eff_groups / max(total_groups, 1)\n',
  '                    _egr = total_eff_groups / max(total_groups, 1)\n'
  '                    metrics["train/effective_group_rate"] = _egr\n'
  '                    # ★ r1c: 累计有效步数（跨臂对齐梯度预算用）\n'
  '                    self.cum_effective_steps += _egr\n'
  '                    metrics["train/cum_effective_steps"] = self.cum_effective_steps\n'),

 (ray, "self.cum_effective_steps = 0.0",
  '        self.global_step = 0\n'
  '        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)\n',
  '        self.global_step = 0\n'
  '        self.cum_effective_steps = 0.0   # ★ r1c: 累计有效步数\n'
  '        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)\n'),

 (ray, "target_effective_steps\", None)",
  '                        self.actor_rollout_ref_wg.release_rollout_engine()\n'
  '\n'
  '                    self._balance_batch(batch, metrics=metrics)\n',
  '                        self.actor_rollout_ref_wg.release_rollout_engine()\n'
  '\n'
  '                    # ★ r1c: 累计有效步数达标就停 —— 让两臂拿到相同的真实梯度预算。\n'
  '                    #   放在 batch 生成之后、参数更新之前，保证「达标那一步」也被训到。\n'
  '                    _tgt = getattr(self.config.trainer, "target_effective_steps", None)\n'
  '                    if _tgt is not None and self.cum_effective_steps >= _tgt:\n'
  '                        print(f"[r1c] 累计有效步数 {self.cum_effective_steps:.2f} >= 目标 {_tgt}，停止训练")\n'
  '                        self._save_checkpoint()\n'
  '                        break\n'
  '\n'
  '                    self._balance_batch(batch, metrics=metrics)\n'),
]

bufs, done, todo = {}, [], []
for path, marker, old, new in EDITS:
    s = bufs.get(path) or open(path, encoding="utf-8").read()
    if marker in s:
        done.append(marker); bufs[path] = s; continue
    n = s.count(old)
    if n != 1:
        sys.exit("✗ 锚点命中 %d 次（应为 1）：%s\n  文件 %s\n  说明该文件与预期不符，先把它发回来" % (n, marker, path))
    bufs[path] = s.replace(old, new)
    todo.append(marker)

if not todo:
    print("已经打过了，无需重复。"); raise SystemExit(0)

for path, s in bufs.items():
    import ast
    ast.parse(s)                       # 写盘前先验语法
    if not os.path.exists(path + ".bak-0018"):
        open(path + ".bak-0018", "w", encoding="utf-8").write(open(path, encoding="utf-8").read())
    open(path, "w", encoding="utf-8").write(s)
    print("已改  %s" % path)

print("\n本次插入 %d 处；原已存在 %d 处" % (len(todo), len(done)))
print("\n验收：")
c = sum(1 for l in open(cfg, encoding="utf-8") if "target_effective_steps" in l)
r = sum(1 for l in open(ray, encoding="utf-8") if "cum_effective_steps" in l)
print("  config.py      target_effective_steps  %d 行（应 =1）" % c)
print("  ray_trainer.py cum_effective_steps     %d 行（应 =5）" % r)
print("  " + ("✅ 通过" if c == 1 and r == 5 else "✗ 不对，把文件发回来"))
