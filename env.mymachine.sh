# NavForge — 本机（workdir/szx）环境变量
# 用法: source /workdir/szx/NavForge_TEST/env.mymachine.sh
#
# 基于 env.ubuntu.sh 模板，针对本机路径修改。
# 原 env.sh 缺少 Stage A 的关键变量（HM3D_SPLIT、STAGE_A_SHARDS 等），这份补齐。

export REPO=/workdir/szx/NavForge_TEST
export WS=/workdir/szx

# --- Stage A 数据（HM3D v0.2 全量 900 栋，其中 181 栋带官方语义标注）---
export HM3D_ROOT=$WS/nav_data/data/scene_datasets/hm3d_v0.2
export HM3D_SPLIT=train,val          # 逗号分隔；两个 split 合起来才有 181 栋标注
export HABITAT_DATA=$WS/nav_data/data

# --- 产物根目录（已 gitignore，可复算）---
export NAVFORGE_OUT=$REPO/out_stage_a

# --- Stage A 只用 navmesh，不渲染、不吃 GPU ---
export STAGE_A_ENV=sagenav
export STAGE_A_CREATE_RENDERER=0

# --- 并行度：Stage A 普查是纯 CPU、按场景可完美并行 ---
export STAGE_A_SHARDS=${STAGE_A_SHARDS:-32}
# 每个 shard 内部再让 BLAS 开线程只会互相抢核，锁死为 1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# --- 其它栈（本机存在，Stage A 用不到；留着是为了不必回头找路径）---
export SPEAR=$WS/spear_workspace/spear
export UE_DIR=$WS/UE5.5.4
export INFINIGEN=$WS/infinigen
export EXPA_ROOT=$REPO/exp_a_shim
export SPEAR_USER_CONFIG=$REPO/code/sim/user_config_editor.yaml
export OUTCOME_ENCODER=$WS/Models/dinov2-base
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "[env] REPO=$REPO"
echo "[env] HM3D_ROOT=$HM3D_ROOT (split=$HM3D_SPLIT)"
echo "[env] NAVFORGE_OUT=$NAVFORGE_OUT"
echo "[env] STAGE_A_SHARDS=$STAGE_A_SHARDS"
