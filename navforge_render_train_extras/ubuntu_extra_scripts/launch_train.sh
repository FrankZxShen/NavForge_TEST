#!/usr/bin/env bash
set -x
source /mnt/data/joey_tr/zhixuan/navforge_env_2026-08-13.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate szxnzero
# ★ cwd 不能是 SAGE_ROOT/Evolution：`python -m` 会把 cwd 塞进 sys.path[0]，
# SAGE_ROOT/Evolution/verl（没有 models/）会抢在 pip 装的完整合并包前面被解析到，
# 炸在 `from verl.models... import` 上。cwd 留在 $WORK，config/reward_function 用绝对路径。
cd "$WORK"

CUDA_VISIBLE_DEVICES=0,1 python3 -m verl.trainer.main \
  config="$SAGE_ROOT/Evolution/examples/config_low_mem.yaml" \
  data.train_files="$WORK/CG-DATA-HD-train" \
  data.val_files="$WORK/CG-DATA-HD-val" \
  data.val_ratio=0.5 \
  data.usage_ratio=1 \
  worker.actor.model.model_path=/mnt/data/joey_tr/zhixuan/models/Qwen3-VL-2B-Instruct \
  worker.rollout.n=5 \
  worker.reward.reward_function="$SAGE_ROOT/Evolution/examples/reward_function/nav_v1.py:compute_score" \
  trainer.n_gpus_per_node=2 \
  trainer.experiment_name=navforge_ubuntu_2026-08-13 \
  trainer.save_checkpoint_path="$WORK/checkpoints/navforge_ubuntu_2026-08-13" \
  trainer.logger='[console]' \
  trainer.max_steps=20 \
  trainer.save_freq=5 \
  trainer.val_freq=5
