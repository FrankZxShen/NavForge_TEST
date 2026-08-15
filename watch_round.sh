#!/usr/bin/env bash
# 实时监控一轮的当前阶段（体检 / 渲染 / 空闲）
#
#   ./watch_round.sh          每 10 秒刷新一屏
#   ./watch_round.sh once     只打一次
#   ./watch_round.sh 30       每 30 秒
#
# 自动判断在跑哪个阶段，只显示相关的数。

set -uo pipefail
ROUND="${ROUND:-1}"
WORK="${WORK:-$HOME/navforge_work}"
R="$WORK/round$ROUND"
PAPER="${PAPER:-$WORK/paper/rounds/r$ROUND}"

arg="${1:-10}"
[ "$arg" = once ] && INTERVAL=0 || INTERVAL="$arg"

n() { ls "$1"/*.json 2>/dev/null | wc -l | tr -d ' '; }

snapshot() {
  printf "\033[1m── 第 %s 轮 · %s ──\033[0m\n" "$ROUND" "$(date +%H:%M:%S)"

  local filt rend
  filt=$(pgrep -f 'tools.stage_a.arm_filter' | head -1)
  rend=$(pgrep -f 'render_arms.sh' | head -1)
  local cur
  cur=$(pgrep -fa 'thor_render_poses' | head -1 | grep -oE 'scenes_[DR]/[^ ]+\.json|--house [^ ]+' | tail -1)

  if [ -n "$filt" ]; then
    echo "  阶段：健康体检 arm_filter (PID $filt)"
    local d dd r rr tot
    d=$(n "$R/scenes_D"); dd=$(n "$R/degenerate_D")
    r=$(n "$R/scenes_R"); rr=$(n "$R/degenerate_R")
    tot=$((d+dd+r+rr))
    # 体检是逐栋移动，已处理数 = 已被判定的（进 degenerate 的 + 已扫过还留着的，后者看不出）
    printf "  D 保留 %2d ｜ 退化 %2d        R 保留 %2d ｜ 退化 %2d      （共 %d 栋待检 94）\n" \
           "$d" "$dd" "$r" "$rr" "$tot"
    [ -n "$cur" ] && echo "  正在检：$(basename "${cur##* }")"
    tail -2 "$R/arm_filter.out" 2>/dev/null | sed 's/^/  /'

  elif [ -n "$rend" ]; then
    echo "  阶段：渲染 render_arms (PID $rend)"
    local done_n=0 want=0
    for a in D R; do
      for s in train val; do
        local d="$PAPER/CG-DATA-HD-$a-$s"
        [ -d "$d" ] || continue
        local e f
        e=$(ls -d "$d"/eps_* 2>/dev/null | wc -l | tr -d ' ')
        f=$(find "$d" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
        # 判「旧口径」：目录比本次渲染的启动还老，且没盖指纹章。
        # 正在渲的那一臂目录是本次新建的，虽然也还没盖章，但不算旧。
        local tag=""
        if [ ! -f "$d/.render_fingerprint.json" ] \
           && [ -n "$rend" ] && [ "$d" -ot "/proc/$rend" ] 2>/dev/null; then
          tag="  ← 旧口径待隔离"
        elif [ ! -f "$d/.render_fingerprint.json" ] \
             && [ -f "$R/render_all.out" ] && [ "$d" -ot "$R/render_all.out" ]; then
          tag="  ← 旧口径待隔离"
        fi
        printf "  %s-%-5s  %2d 栋 ｜ %5d 帧 ｜ %6s%s\n" "$a" "$s" "$e" "$f" \
               "$(du -sh "$d" 2>/dev/null | cut -f1)" "$tag"
        [ -z "$tag" ] && done_n=$((done_n+e))
      done
    done
    want=$(( $(n "$R/scenes_D") + $(n "$R/scenes_R") ))
    [ "$want" -gt 0 ] && printf "  进度 %d/%d 栋\n" "$done_n" "$want"
    [ -n "$cur" ] && echo "  正在渲：$(basename "${cur##* }" .json)"
    printf "  THOR 本体 %s 个\n" "$(pgrep -c -f 'thor-OSXIntel64' 2>/dev/null || echo 0)"
    for a in D R; do
      [ -f "$R/render_fail_$a.txt" ] && printf "  %s 失败 %s 次\n" "$a" \
        "$(wc -l < "$R/render_fail_$a.txt" | tr -d ' ')"
    done

  else
    echo "  阶段：空闲（没有体检也没有渲染在跑）"
    local orph
    orph=$(pgrep -c -f 'thor-OSXIntel64' 2>/dev/null || echo 0)
    [ "$orph" -gt 0 ] && printf "  \033[31m★ 有 %s 个孤儿 THOR 进程在空转 —— ./render_arms.sh kill\033[0m\n" "$orph"
    [ -f "$R/arm_filter.json" ] && python3 - "$R/arm_filter.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  上次体检：最终 %s ｜ matched=%s" %
      (" ".join("%s %d" % kv for kv in d["final"].items()), d.get("matched")))
PY
    for a in D R; do
      for s in train val; do
        dd="$PAPER/CG-DATA-HD-$a-$s"
        [ -d "$dd" ] && printf "  %s-%-5s  %2d 栋 ｜ %5d 帧\n" "$a" "$s" \
          "$(ls -d "$dd"/eps_* 2>/dev/null | wc -l | tr -d ' ')" \
          "$(find "$dd" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
      done
    done
  fi
}

if [ "$INTERVAL" = 0 ]; then
  snapshot
else
  while true; do
    clear 2>/dev/null
    snapshot
    echo
    echo "  （Ctrl-C 退出，每 ${INTERVAL}s 刷新）"
    sleep "$INTERVAL"
  done
fi
