# SAGE 原版是怎么做的（照抄 SAGE/README.md 与其训练脚本）

> 本文只记 **SAGE 自己写的**，以及我们在它上面加了什么。
> 凡是「我们加的」那一列，出问题先怀疑它，不要怀疑 SAGE。

---

## 一、两个 conda 环境，不是一个

| 环境 | Python | 用途 |
|---|---|---|
| `sagenav` | 3.9 | Genesis（造数据）+ **Navigation（评测）**，habitat-sim 0.2.5 headless |
| `sage` | 3.10 | **Evolution（训练）**，`pip install -e .` |

## 二、评测（GOAT-Bench）

SAGE README 原文就一条命令：

```bash
python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml
```

其余全部是它自己说明的可选项：

- **`--start_ratio` / `--end_ratio` 是 SAGE 官方的切分方式**
  ——「To split tasks, you can add `--start_ratio` and `--end_ratio`」，
  且「results from all splits will be automatically aggregated and saved」。
  ⇒ **并行本身不是我们的发明，是 SAGE 支持的。**
- **默认只跑每个场景的第 1 个 episode**
  ——「by default we only test the first episode due to the time and resource constraints」，
  用 `--split` 指定第几个。
- **vLLM 服务由你自己起**——「set up the endpoint and API key for the vLLM server in `src/const.py`」。
  SAGE 的脚本里没有任何起/停服务的代码。
- `cfg/eval_goatbench.yaml` 里 `save_visualization: true` 是 SAGE 的默认值。

## 三、训练

SAGE README：`cd Evolution && bash examples/qwen3_vl_2b_nav_v3_grpo_mixed.sh`，内容是：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m verl.trainer.main \
    config=examples/config_low_mem_mixed.yaml \
    data.train_files=/path/to/InteriorGS:0.5,/path/to/HM3D:0.5 \
    data.val_files=/path/to/InteriorGS:0.5,/path/to/HM3D:0.5 \
    data.usage_ratio=1 \
    data.val_ratio=0.2 \
    worker.actor.model.model_path=${MODEL_PATH} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.save_checkpoint_path=${SAVE_PATH} \
    trainer.n_gpus_per_node=2
```

⚠ 入口是 **`verl.trainer.main`**，不是 `verl.trainer.main_ppo`。
⚠ `train_files` 支持 `路径:权重` 混合。
⚠ 命令行**只覆盖 7 个参数**，其余全走 `config_low_mem*.yaml`。

### `config_low_mem.yaml` 的关键默认值

```yaml
data:      rollout_batch_size: 32   val_ratio: 0.2   seed: 1   rollout_ratio: 0.8
algorithm: adv_estimator: grpo      kl_coef: 1.0e-2
           online_filtering: false  filter_low: 0.01  filter_high: 0.99
worker:    actor.global_batch_size: 8   optim.lr: 1.0e-6
           rollout.n: 5
trainer:   total_epochs: 5   max_steps: null   save_freq: 5   save_limit: 3
           val_freq: 5       val_before_train: true
           max_try_make_batch: 20
           logger: ["file", "wandb"]
```

**`save_limit: 3`** —— 只保留最近 3 个 checkpoint。这解释了为什么盘上
只剩某几个 `global_step_*`，不是训练"只训到那一步"的证据。

**`logger: ["file", "wandb"]`** —— ★ 见下。

## 四、★ 训练指标落在 `experiment_log.jsonl`，不在 stdout

`verl/utils/logger/logger.py:64` 的 `FileLogger`：

```python
# 初始化时在 save_checkpoint_path 下建三个文件
experiment_config.json     ← 本次训练的完整配置
experiment_log.jsonl       ← ★ 每一步的 metrics，逐行追加
generations.log
```

⇒ **补丁 0008 的 `train/effective_group_rate` 在
`<save_checkpoint_path>/experiment_log.jsonl` 里**，grep 训练 stdout 当然找不到。

```bash
python3 -c "
import json,sys
v=[x for l in open(sys.argv[1]) if l.strip()
     for k,x in json.loads(l).items() if 'effective_group_rate' in k]
print(f'n={len(v)} 首={v[0]:.4f} 末={v[-1]:.4f} 有效步数≈{sum(v):.1f}') if v else print('没有该字段')
" <SAVE_PATH>/experiment_log.jsonl
```

> ⚠ 该指标只在 `algorithm.online_filtering=true` 分支里赋值（补丁 0008 的位置），
> 而 SAGE 默认是 `false`。若配置里没开，这个数从未被计算过。

## 五、我们在 SAGE 上加了什么（出问题先查这一列）

| 项 | SAGE 原版 | 我们 | 为什么加 |
|---|---|---|---|
| 决策落盘 | 无 | 补丁 0002 + 0013 | **归因包的唯一来源**，必须留 |
| 贪心解码 | `temperature=1.0` 硬编码 | 补丁 0007 改 0 | π_0 自比差 7.19 pt，噪声是待测效应的 10 倍 |
| 端点可配 | `const.py` 硬编码 | 补丁（读环境变量） | 一份 checkout 要评三个策略 |
| 满 10 episode | `--split 1` | 补丁 0010（`--split 0`） | 放量到 1334（**本轮不用**） |
| 在线过滤 | `online_filtering: false` | `true` + 补丁 0012 | 组内奖励全同 ⇒ advantage 恒 0 ⇒ 无梯度 |
| 有效步数 | 无 | 补丁 0008 | 名义步数 ≠ 有效步数 |
| 静态难度筛 | 无 | 补丁 0009 `keep_file` | ⚠ 已知**传不过去**：`__getitem__` 每次重抽干扰项 |
| `save_visualization` | `true` | 曾改 `false` | ❌ **已回退**——它让 SAGE `rm -r` 掉自己要用的文件 |
| 并发 | `--start_ratio/--end_ratio`（官方支持） | 曾 3 worker 同 `output_dir` | ❌ **已回退到单进程** |
| vLLM 生命周期 | 手工起 | 曾 `trap EXIT` + `pkill -f` | ❌ **已回退**——一个 worker 崩就杀掉服务 |

**最后三行是这轮全部事故的来源。** 前七行是有理由的、要保留的。
