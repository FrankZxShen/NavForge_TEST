#!/bin/bash
# Overnight chain: wait for the running Trap1 data build to finish, then run the 7-scene batch.
# Launched with setsid nohup so it survives the Claude session ending.
SC=/tmp/claude-1007/-mnt-data-joey-tr-zhixuan/dc5a97ac-a58a-423c-962c-56c462dd89ff/scratchpad
LOG=$SC/overnight.log
echo "OVERNIGHT RUNNER START $(date)" >> "$LOG"

# 1) wait for Trap1 (lookahead marker, or its branches step erroring out) — max 3h
w=0
while [ $w -lt 10800 ]; do
  grep -q "LOOKAHEAD DONE" "$SC/trap1_lookahead.log" 2>/dev/null && { echo "Trap1 lookahead done @${w}s" >> "$LOG"; break; }
  # if branches log shows a traceback AND no UE is alive, trap1 run is dead
  if grep -qE "Traceback" "$SC/trap1_branches.log" 2>/dev/null && ! pgrep -f UnrealEditor > /dev/null; then
    # give the outer trap1_data.sh time to move to lookahead step; only bail if stuck 10min
    sleep 600
    grep -q "LOOKAHEAD DONE" "$SC/trap1_lookahead.log" 2>/dev/null && { echo "Trap1 lookahead done (late) " >> "$LOG"; break; }
    if ! pgrep -f UnrealEditor > /dev/null && ! pgrep -f "trap1_data.sh" > /dev/null; then
      echo "Trap1 run appears dead @${w}s; proceeding to batch anyway" >> "$LOG"
      break
    fi
  fi
  sleep 30; w=$((w+30))
done

# 2) make sure UE is clear
pkill -9 -f UnrealEditor 2>/dev/null
sleep 10

# 3) run the 7-scene batch (its own logging goes to batch_status.log + per-scene logs)
echo "BATCH START $(date)" >> "$LOG"
bash "$SC/batch_remaining_scenes.sh" >> "$LOG" 2>&1
echo "OVERNIGHT RUNNER END $(date)" >> "$LOG"
