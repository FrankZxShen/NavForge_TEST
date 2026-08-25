#!/bin/bash
set +e
source /home/joey_tr/anaconda3/etc/profile.d/conda.sh
conda activate spear-env
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
UE=/mnt/data/joey_tr/zhixuan/UE5.5.4
PIPE=/mnt/data/joey_tr/zhixuan/spear/pipeline
LB=/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate
CODE=/mnt/data/joey_tr/zhixuan/SAGE_Pro/科研流程协议/code
OUT=$LB/out
SC=/tmp/claude-1007/-mnt-data-joey-tr-zhixuan/dc5a97ac-a58a-423c-962c-56c462dd89ff/scratchpad
STATUS=$SC/batch_status.log
LEVEL=/Game/Maps/InfinigenM1
: > "$STATUS"

wait_kill () { local log="$1" marker="$2" mx="$3"; shift 3
  echo ">>> $(date +%T) '$marker' -> $log" | tee -a "$STATUS"
  setsid nohup "$@" > "$log" 2>&1 < /dev/null &
  local w=0
  while [ $w -lt $mx ]; do
    grep -q "$marker" "$log" 2>/dev/null && { echo "<<< $(date +%T) OK @${w}s" | tee -a "$STATUS"; sleep 5; break; }
    grep -qE "Traceback|Fatal error" "$log" 2>/dev/null && { echo "!!! ERR @${w}s" | tee -a "$STATUS"; tail -8 "$log" | tee -a "$STATUS"; break; }
    sleep 5; w=$((w+5))
  done
  [ $w -ge $mx ] && echo "!!! TIMEOUT '$marker'" | tee -a "$STATUS"
  pkill -9 -f "SpearSim.uproject" 2>/dev/null; pkill -9 -f UnrealEditor 2>/dev/null; sleep 5
}

declare -A HASH=( [Trap2]=2bcef6dc [Trap3]=5528dc02 [Trap4]=c67cad4 [Trap5]=2052c843 [Trap6]=22f47ddc [Trap8]=6401c066 [Trap9]=d65ecde )
ORDER="Trap4 Trap6 Trap3 Trap2 Trap8 Trap5 Trap9"   # smaller/simpler scenes first, biggest (Trap9) last

for tag in $ORDER; do
  h=${HASH[$tag]}
  usd=/mnt/data/joey_tr/zhixuan/infinigen/outputs/${h}_usd/export_scene.blend/export_scene.usdc
  echo "############### SCENE $tag ($h) START $(date +%T) ###############" | tee -a "$STATUS"
  DEST=/Game/Infinigen/${tag}_level

  wait_kill "$SC/${tag}_dup.log" "DUP DONE" 300 \
    python "$PIPE/../tools/run_editor_script.py" --script "$PIPE/dup_template.py" \
    --unreal-engine-dir "$UE" --launch-mode full --render-offscreen --level "$LEVEL" --dest "$DEST"

  wait_kill "$SC/${tag}_build.log" "BUILD LEVEL DONE" 3600 \
    python "$PIPE/../tools/run_editor_script.py" --script "$PIPE/build_level_infinigen.py" \
    --unreal-engine-dir "$UE" --launch-mode full --render-offscreen --map "$LEVEL" \
    --usd "$usd" --level "$LEVEL" --dest "$DEST" \
    --walls "$OUT/wall_boxes_${tag}.csv" --furniture "$OUT/furniture_obst_${tag}.csv" --lightlm 1200

  if ! grep -q "BUILD LEVEL DONE" "$SC/${tag}_build.log" 2>/dev/null; then
    echo "!!! SKIP $tag: build_level failed" | tee -a "$STATUS"
    continue
  fi

  cd "$CODE"
  wait_kill "$SC/${tag}_branches.log" "BUILD BRANCHES DONE" 3600 \
    python build_branches.py --tag "$tag" --dps 12 --wpmode euclid --blockers "$OUT/blockers_${tag}.json"

  if ! grep -q "BUILD BRANCHES DONE" "$SC/${tag}_branches.log" 2>/dev/null; then
    echo "!!! SKIP $tag: build_branches failed" | tee -a "$STATUS"
    continue
  fi

  wait_kill "$SC/${tag}_lookahead.log" "LOOKAHEAD DONE" 1200 \
    python capture_lookahead.py --tag "$tag" --blockers "$OUT/blockers_${tag}.json"

  echo "############### SCENE $tag DONE $(date +%T) ###############" | tee -a "$STATUS"
  grep -E "COUNTS|\[U\]|SAVED" "$SC/${tag}_branches.log" "$SC/${tag}_lookahead.log" | tee -a "$STATUS"
done

echo "################ ALL SCENES BATCH DONE $(date +%T) ################" | tee -a "$STATUS"
