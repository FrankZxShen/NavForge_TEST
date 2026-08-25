# 2026-08-24 改动总结：保留 val reward 最高的 checkpoint

## 问题

train.sh 原来的配置 `SAVE_FREQ=0`（只存最后一步），无法选择训练过程中 val reward 最高的 checkpoint。

SAGE 已有自动保留 best checkpoint 的机制，但需要正确配置才能生效。

## 核心发现

SAGE 的 `ray_trainer.py:326-328` 已实现自动保留 best checkpoint 的逻辑：

```python
if self.val_reward_score > self.best_val_reward_score:
    self.best_val_reward_score = self.val_reward_score
    self.best_global_step = self.global_step
```

`checkpoint_manager.py:159` 的 `remove_obsolete_ckpt` 会跳过 `best_global_step`，不删除它。

信息记录在 `checkpoint_tracker.json` 中：
```json
{
  "best_global_step": 160,
  "best_val_reward_score": 0.8139,
  "last_global_step": 180,
  "last_actor_path": "..."
}
```

## 修改内容

### 1. eval.sh - 优先选 best checkpoint

修改 `resolve_ckpt()` 函数：
- 优先从 `checkpoint_tracker.json` 读 `best_global_step`（val reward 最高的 step）
- 如果没有 tracker 文件或 best checkpoint 没有权重，才 fallback 到步数最大的

```bash
# ② 优先从 checkpoint_tracker.json 读 best_global_step
local tracker="$base/checkpoint_tracker.json"
if [ -f "$tracker" ]; then
    local best_step
    best_step=$(python3 -c "import json; print(json.load(open('$tracker'))['best_global_step'])" 2>/dev/null)
    if [ -n "$best_step" ]; then
        local best_hf="$base/global_step_${best_step}/actor/huggingface"
        if [ -d "$best_hf" ] && _hasw "$best_hf"; then
            log "★ 选 best checkpoint: global_step_${best_step}（val reward 最高）"
            echo "$best_hf"; return
        fi
    fi
fi
```

### 2. train.sh - 启用 checkpoint 保存

修改 `SAVE_FREQ` 默认值：
- **0 → 5**（与 val 评估频率一致）

原因：SAGE 每 5 步评估一次 val reward_score，但 `SAVE_FREQ=0` 只存最后一步，无法选择中间的 best checkpoint。

更新注释，说明 SAGE 的自动保留机制。

### 3. prune_ckpt.sh - 优先保留 best checkpoint

修改核心逻辑：
- 优先从 `checkpoint_tracker.json` 读 `best_global_step`
- 如果没有 tracker 文件，才 fallback 到步数最大的

更新注释和提示信息。

## 工作原理

1. 训练时每 5 步评估 val reward_score
2. 如果当前 val reward > 历史最佳，更新 `best_global_step`
3. 保存 checkpoint 时，`remove_obsolete_ckpt` 会跳过 `best_global_step`，不删除它
4. 记录 `best_global_step` 和 `best_val_reward_score` 到 `checkpoint_tracker.json`
5. eval.sh 读取 `checkpoint_tracker.json`，选 best checkpoint 进行评测

## 验证

r2c 运行的 `checkpoint_tracker.json` 显示：
- best_global_step=160（val reward 最高的 step）
- best_val_reward_score=0.8139
- last_global_step=180（最后训练的 step）

之前 eval.sh 选的是 step=180（步数最大），现在会选 step=160（val reward 最高）。

## 文件清单

- `bin/eval.sh` - resolve_ckpt() 函数
- `bin/train.sh` - SAVE_FREQ 默认值和注释
- `bin/prune_ckpt.sh` - 保留逻辑和注释
