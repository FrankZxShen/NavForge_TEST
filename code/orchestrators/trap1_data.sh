#!/bin/bash
set +e
source /home/joey_tr/anaconda3/etc/profile.d/conda.sh
conda activate spear-env
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
CODE=/mnt/data/joey_tr/zhixuan/SAGE_Pro/科研流程协议/code
OUT=/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out
SC=/tmp/claude-1007/-mnt-data-joey-tr-zhixuan/dc5a97ac-a58a-423c-962c-56c462dd89ff/scratchpad
cd "$CODE"
wait_kill () { local log="$1" marker="$2" mx="$3"; shift 3
  echo ">>> $(date +%T) '$marker'"
  setsid nohup "$@" > "$log" 2>&1 < /dev/null &
  local w=0
  while [ $w -lt $mx ]; do grep -q "$marker" "$log" 2>/dev/null && { echo "<<< $(date +%T) '$marker' @${w}s"; sleep 5; break; }; grep -qE "Traceback|Fatal error" "$log" 2>/dev/null && { echo "!!! ERR @${w}s"; tail -8 "$log"; break; }; sleep 4; w=$((w+4)); done
  [ $w -ge $mx ] && echo "!!! TIMEOUT '$marker'"
  pkill -9 -f "SpearSim.uproject" 2>/dev/null; pkill -9 -f UnrealEditor 2>/dev/null; sleep 4
}
wait_kill "$SC/trap1_branches.log" "BUILD BRANCHES DONE" 3600 \
  python build_branches.py --tag Trap1 --dps 12 --wpmode euclid --blockers "$OUT/blockers_Trap1.json"
wait_kill "$SC/trap1_lookahead.log" "LOOKAHEAD DONE" 900 \
  python capture_lookahead.py --tag Trap1 --blockers "$OUT/blockers_Trap1.json"
echo "=== RESULTS ==="
grep -E "COUNTS|\[U\]|TYPES|SAVED" "$SC/trap1_branches.log" "$SC/trap1_lookahead.log"
echo "TRAP1_DATA_DONE"
