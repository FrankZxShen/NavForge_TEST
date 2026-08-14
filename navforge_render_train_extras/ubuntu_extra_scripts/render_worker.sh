#!/usr/bin/env bash
# 单条 episode 渲染：house_path|out_root|seed|scene_id|gpu
# 一栋房子一个进程，失败重试一次，成功/失败都要有明确日志（不静默吞错）。
set -u
IFS='|' read -r HOUSE_PATH OUT_ROOT SEED SCENE_ID GPU <<< "$1"
# --gpu-device 触发 ai2thor 跑 `vulkaninfo` 校验设备号，本机没装 vulkan-tools（需要 sudo，
# 未经用户批准不装）；不传该参数时走默认设备选择，冒烟测试已验证可行。

source /mnt/data/joey_tr/zhixuan/navforge_env_2026-08-13.sh > /dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thor-render

LOG="$WORK/logs/render/${SCENE_ID}_seed${SEED}.log"
mkdir -p "$(dirname "$LOG")"

run_once() {
  timeout 240 python3 -m tools.stage_a.thor_render_poses \
    --house "$HOUSE_PATH" --corpus "$CORPUS" \
    --commit-id 8524eadda94df0ab2dbb2ef5a577e4d37c712897 \
    --objaverse-dir "$WORK/navforge_upload/assets" \
    --fov 120 --width 512 --height 512 \
    --platform cloudrendering \
    --out-root "$OUT_ROOT" --render --seed "$SEED" \
    --scene-id "$SCENE_ID" > "$LOG" 2>&1
}

cd "$NAVFORGE/code"
if run_once; then
  echo "OK   $SCENE_ID seed=$SEED"
else
  echo "RETRY $SCENE_ID seed=$SEED"
  if run_once; then
    echo "OK   $SCENE_ID seed=$SEED (retry)"
  else
    echo "FAIL $SCENE_ID seed=$SEED : $(tail -3 "$LOG" | tr '\n' ' ')"
  fi
fi
