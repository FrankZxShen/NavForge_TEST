# NavForge Phase 1 — 本机环境变量 (source this before any command)
# 用法: source /workdir/szx/NavForge_TEST/env.sh

# --- 路径别名 ---
export REPO=/workdir/szx/NavForge_TEST
export SPEAR=/workdir/szx/spear_workspace/spear
export UE_DIR=/workdir/szx/UE5.5.4
export INFINIGEN=/workdir/szx/infinigen

# --- 产物根目录 ---
export NAVFORGE_OUT=/workdir/szx/NavForge_TEST/results

# --- Exp-A shim (替代原 SAGE_Pro/Exp-A) ---
export EXPA_ROOT=/workdir/szx/NavForge_TEST/exp_a_shim

# --- UE 配置 ---
export SPEAR_USER_CONFIG=/workdir/szx/NavForge_TEST/code/sim/user_config_editor.yaml

# --- DINOv2 (仅分析层需要) ---
export OUTCOME_ENCODER=/workdir/szx/Models/dinov2-base
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- Vulkan & Display (UE 必须) ---
export DISPLAY=:0
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

# --- Phase 1 户型生成器 import 路径 ---
export PYTHONPATH=/workdir/szx/NavForge_TEST/code/tools:$PYTHONPATH

# --- SAGE + Stage A (v6) ---
export SAGE_ROOT=/workdir/szx/SAGE
export HABITAT_DATA=/workdir/szx/nav_data/data
export HM3D_ROOT=/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2
export INTERIORGS_ROOT=/workdir/szx/nav_data/data/CG-DATA-InteriorGS
export QWEN3VL_PATH=/workdir/szx/LLM_data/Qwen3-VL-2B-Instruct
export STAGE_A_ENV=sagenav
export CUDA_VISIBLE_DEVICES=0

# --- UE Level 槽 (全局唯一,一次一个场景) ---
export LEVEL=/Game/Maps/InfinigenM1
export DEST=/Game/Infinigen/M1_level

echo "[env] REPO=$REPO"
echo "[env] SPEAR=$SPEAR"
echo "[env] UE_DIR=$UE_DIR"
echo "[env] INFINIGEN=$INFINIGEN"
echo "[env] SAGE_ROOT=$SAGE_ROOT"
echo "[env] HM3D_ROOT=$HM3D_ROOT"
