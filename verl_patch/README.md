# verl_patch — SAGE verl 训练环境的合并覆盖层

让 `szxnzero`（conda，ray 2.53.0 / torch 2.8.0+cu126）能跑 SAGE 的
NavDataset GRPO 训练。**本目录不改 SAGE、不改 Holodeck、不改已装 verl 的任何源码**，
只在 `verl_patch/build/` 里组装一个独立可用的 `verl` 包，跑的时候用
`PYTHONPATH=.../verl_patch/build` 前置。

## 三个环境缺口（卡 23 实测，本目录治前两个）

1. **已装 verl 的 `config.py` 缺 NavDataset 字段。**
   `szxnzero` 里的 `verl` 是 EasyR1 + SAGE 覆盖的混合体：`data_loader.py`
   （含 `"CG-DATA" in data_path → NavDataset` 路由）是 SAGE 的，但它引用
   `config.val_ratio / usage_ratio / rollout_ratio / use_three_images`，
   而这些字段在已装的 `trainer/config.py` 里**不存在** ⇒ 任何 CG-DATA 训练必崩
   `ConfigKeyError: Key 'val_ratio'`。SAGE 自己的 `config.py` 有这四个字段，
   所以覆盖层以 **SAGE 的 `config.py` 为准**（而不是已装版）。
2. **SAGE 自己的 verl 不自洽 + 缺 `models/`。**
   SAGE 的 `ray_trainer.py:694` 引用 `self.config.trainer.save_step_freq`，
   但 SAGE 的 `trainer/config.py` 没定义它（已装版有）。且 SAGE 的 `verl/`
   缺 `models/` 子包（`fsdp_workers.py:62` 顶层 `from ..models.monkey_patch`）。
   覆盖层因此 = SAGE verl + 已装 verl 的 `models/` + `config_fields.diff`
   （把 `save_step_freq` / `disable_save_limit` 补进 SAGE 的 `TrainerConfig`）。
3. **调用格式（不是缺口，是用法）。**
   这版 omegaconf 的 `OmegaConf.from_cli()` 不剥 `--`：`python -m verl.trainer.main
   --config x.yaml` 会崩 `Key '--config'`。正确写法是官方脚本那种
   `config=x.yaml key.subkey=value`（无连字符）。另外 `python -m` 时
   **cwd 优先于 PYTHONPATH** —— 从 `SAGE/Evolution` 目录跑会把 `verl` 解析到
   SAGE 版（缺 models/）而崩，**必须从中立目录跑**（或确保 `verl_patch/build`
   在 PYTHONPATH 最前）。

## 用法

```bash
bash verl_patch/setup_overlay.sh            # 幂等：重复跑结果一致，打印改了哪些文件
cd <中立目录，别在 SAGE/Evolution 里>
export PYTHONPATH=<repo>/verl_patch/build
conda activate szxnzero
python3 -m verl.trainer.main config=... data.train_files=.../CG-DATA-* ...
```

冒烟时的 `data.rollout_batch_size=4 / mini_rollout_batch_size=4 /
worker.actor.global_batch_size=4 / worker.rollout.n≤16 / trainer.max_steps=1 /
trainer.logger=[console] / save_freq=-1` 是**硬上限**，放量需 PI 单独发话。

## 布局

```
verl_patch/
    README.md           本文件
    config_fields.diff  SAGE config.py → 补 2 字段的最小 diff
    setup_overlay.sh    幂等组装脚本（输出到 build/，不动任何源目录）
    build/              （由脚本生成，不入库）
```
