#!/bin/bash
# ─────────────────────────────────────────────────────────────
# watch_eval_par.sh — 实时监控 eval_par.sh 评测进度
#
#   bin/watch_eval_par.sh [run_name]
#
#   不传 run_name 时自动检测：遍历所有 runs/*/logs/eval_par.lock，
#   找到正在运行的那个。
#
#   显示：
#     ① 进程状态（eval_par / eval.sh / vLLM）
#     ② 泳道实时指标（Success rate, SPL）
#     ③ 当前进度（正在跑的 episode / step）
#     ④ 已完成作业汇总
#     ⑤ 最近错误
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup
set +e  # 监控脚本允许 grep 等命令返回非零

# ── 自动检测运行中的 eval_par ──
RUN="${1:-$RUN}"
LOCK="$RUN_DIR/logs/eval_par.lock"

# 如果指定的 RUN 没有活跃锁，尝试自动发现
if [ ! -f "$LOCK" ] || ! kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    found=""
    for f in "$ROOT"/runs/*/logs/eval_par.lock; do
        [ -f "$f" ] || continue
        pid="$(cat "$f" 2>/dev/null)"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            found="$(dirname "$(dirname "$f")")"
            break
        fi
    done
    if [ -n "$found" ]; then
        RUN="$(basename "$found")"
        RUN_DIR="$found"
        LOCK="$RUN_DIR/logs/eval_par.lock"
        echo "  (自动检测到运行中的实例: RUN=$RUN)"
        echo
    fi
fi

STATUS="$RUN_DIR/logs/eval_par_status.tsv"

# ── 颜色定义 ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

echo -e "${BOLD}╔══════════════════════════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}║  评测监控　${CYAN}RUN=$RUN${RESET}　${BOLD}$(date '+%F %T')$(printf '%*s' 23 '')║${RESET}"
echo -e "${BOLD}╚══════════════════════════════════════════════════════════════╝${RESET}"
echo

# ── 1. 进程状态 ──
echo -e "${BOLD}── 进程状态 ──${RESET}"
if [ -f "$LOCK" ]; then
    PID="$(cat "$LOCK" 2>/dev/null)"
    if kill -0 "$PID" 2>/dev/null; then
        elapsed=""
        if [ -f "/proc/$PID/stat" ]; then
            start_ticks=$(awk '{print $22}' /proc/$PID/stat 2>/dev/null || echo 0)
            clk_tck=$(getconf CLK_TCK 2>/dev/null || echo 100)
            if [ "$start_ticks" -gt 0 ] 2>/dev/null; then
                boot_time=$(awk '/^btime/ {print $2}' /proc/stat 2>/dev/null || echo 0)
                start_sec=$(( boot_time + start_ticks / clk_tck ))
                now=$(date +%s)
                diff=$(( now - start_sec ))
                if [ "$diff" -gt 0 ] 2>/dev/null; then
                    h=$(( diff / 3600 )); m=$(( (diff % 3600) / 60 )); s=$(( diff % 60 ))
                    elapsed=$(printf "  已运行: %dh%02dm%02ds" $h $m $s)
                fi
            fi
        fi
        echo -e "  eval_par.sh PID: ${GREEN}$PID${RESET} (运行中)${elapsed}"

        # 泳道子进程
        children="$(pgrep -P "$PID" 2>/dev/null || true)"
        if [ -n "$children" ]; then
            echo -e "  ${BOLD}泳道子进程:${RESET}"
            for child in $children; do
                cmdline="$(ps -p "$child" -o args= 2>/dev/null || true)"
                echo "    PID $child: $cmdline"
            done
        fi

        # eval.sh 进程
        eval_procs="$(pgrep -f "bin/eval.sh" 2>/dev/null || true)"
        if [ -n "$eval_procs" ]; then
            echo -e "  ${BOLD}eval.sh 进程:${RESET}"
            for ep in $eval_procs; do
                cmdline="$(ps -p "$ep" -o args= 2>/dev/null || true)"
                echo "    PID $ep: $cmdline"
            done
        fi

        # vLLM 进程
        vllm_procs="$(pgrep -f "vllm.entrypoints" 2>/dev/null || true)"
        if [ -n "$vllm_procs" ]; then
            echo -e "  ${BOLD}vLLM 进程:${RESET}"
            for vp in $vllm_procs; do
                gpu_info=""
                if command -v nvidia-smi >/dev/null 2>&1; then
                    gpu_info=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader 2>/dev/null \
                        | grep "^ *$vp," | head -1 | awk -F',' '{gsub(/^[ \t]+/, "", $3); print " [" $3 "]"}' || true)
                fi
                cmdline="$(ps -p "$vp" -o args= 2>/dev/null | head -c 120 || true)"
                echo "    PID $vp${gpu_info}: ${cmdline}..."
            done
        fi
    else
        echo -e "  ${YELLOW}⚠ 锁文件存在但进程已退出 (PID $PID)${RESET}"
    fi
else
    echo -e "  ${YELLOW}eval_par.sh 未运行${RESET}（RUN=$RUN 无锁文件）"
fi
echo

# ── 2. 泳道实时指标 ──
echo -e "${BOLD}── 泳道指标 ──${RESET}"
for lane in 0 1; do
    log="$RUN_DIR/logs/eval_par_lane${lane}.log"
    [ -f "$log" ] || continue
    size=$(du -h "$log" 2>/dev/null | cut -f1)
    echo -e "  ${BOLD}[泳道 $lane]${RESET} $(basename "$log") ($size)"

    # 提取最新的 Success rate 和 SPL（冒号后取最后一个数字）
    latest_success=$(grep "Success rate by distance:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
    latest_spl=$(grep "SPL by distance:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
    latest_sr_snap=$(grep "Success rate by snapshot:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')

    # 按类型的成功率
    img_succ=$(grep "Success rate for image:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
    desc_succ=$(grep "Success rate for description:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
    obj_succ=$(grep "Success rate for object:" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')

    # episode 计数
    success_count=$(grep -c "Success:.*in chosen snapshot" "$log" 2>/dev/null; true)
    fail_count=$(grep -c "Fail:" "$log" 2>/dev/null; true)
    total=$(( success_count + fail_count ))

    # 当前进度
    current_step=$(grep "== step:" "$log" | tail -1 | sed 's/.*step: \([0-9]*\).*/\1/')
    current_global=$(grep "== step:" "$log" | tail -1 | sed 's/.*global step: \([0-9]*\).*/\1/')
    current_scene=$(grep "Load scene" "$log" | tail -1 | sed 's/.*scene \([^ ]*\).*/\1/' || true)
    [ -z "$current_scene" ] && current_scene=$(grep -oP 'scene \K[a-zA-Z0-9_-]+-[a-zA-Z0-9_-]+' "$log" | tail -1 || true)

    # 最近一次结果
    last_success=$(grep "Success:.*in chosen snapshot" "$log" | tail -1)
    last_fail=$(grep "Fail:" "$log" | tail -1)

    if [ -n "$latest_success" ]; then
        # 颜色编码：>60% 绿色，40-60% 黄色，<40% 红色
        color="$RED"
        succ_int=$(echo "$latest_success" | cut -d. -f1)
        [ "${succ_int:-0}" -gt 60 ] 2>/dev/null && color="$GREEN"
        [ "${succ_int:-0}" -gt 40 ] 2>/dev/null && [ "$color" = "$RED" ] && color="$YELLOW"

        echo -e "    成功率(dist): ${color}${latest_success}%${RESET}   SPL: ${latest_spl:-N/A}   成功率(snap): ${latest_sr_snap:-N/A}%"
        if [ -n "$img_succ" ]; then
            echo "    按类型: 图像=${img_succ}%  描述=${desc_succ}%  物体=${obj_succ}%"
        fi
        echo -e "    episodes: ${BOLD}$total${RESET} (✅ $success_count  ❌ $fail_count)"
    else
        echo "    暂无指标数据"
    fi

    if [ -n "$current_step" ]; then
        echo -e "    当前: step ${CYAN}$current_step${RESET} (global $current_global)  场景: ${current_scene:-?}"
    fi

    # 最近结果
    if [ -n "$last_success" ]; then
        echo -e "    最近: ${GREEN}✅$(echo "$last_success" | sed 's/.*Success:/Success:/' | head -c 80)${RESET}"
    elif [ -n "$last_fail" ]; then
        echo -e "    最近: ${RED}❌$(echo "$last_fail" | sed 's/.*Fail:/Fail:/' | head -c 80)${RESET}"
    fi
done
echo

# ── 3. 已完成作业汇总 ──
if [ -s "$STATUS" ]; then
    echo -e "${BOLD}── 已完成作业 ──${RESET}"
    printf "  %-6s %-8s %-6s %-8s %s\n" "泳道" "策略" "split" "结果" "耗时"
    while IFS=$'\t' read -r lane policy split result elapsed; do
        if [ "$result" = "OK" ]; then
            printf "  %-6s %-8s %-6s ${GREEN}%-8s${RESET} %s\n" "$lane" "$policy" "$split" "✅ $result" "$elapsed"
        else
            printf "  %-6s %-8s %-6s ${RED}%-8s${RESET} %s\n" "$lane" "$policy" "$split" "❌ $result" "$elapsed"
        fi
    done < "$STATUS"
    echo
fi

# ── 4. GPU 使用 ──
if command -v nvidia-smi >/dev/null 2>&1; then
    echo -e "${BOLD}── GPU 使用 ──${RESET}"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader,nounits 2>/dev/null | while IFS=',' read -r idx name util mem_used mem_total temp; do
        # 去除前后空格
        idx=$(echo "$idx" | tr -d ' ')
        name=$(echo "$name" | sed 's/^ *//;s/ *$//')
        util=$(echo "$util" | tr -d ' ')
        mem_used=$(echo "$mem_used" | tr -d ' ')
        mem_total=$(echo "$mem_total" | tr -d ' ')
        temp=$(echo "$temp" | tr -d ' ')
        # 高亮被使用的卡
        if [ "${util:-0}" -gt 10 ] 2>/dev/null; then
            echo -e "  GPU $idx: ${CYAN}$name${RESET}  利用率: ${GREEN}${util}%${RESET}  显存: ${mem_used}/${mem_total}MB  温度: ${temp}°C"
        else
            echo "  GPU $idx: $name  利用率: ${util}%  显存: ${mem_used}/${mem_total}MB  温度: ${temp}°C"
        fi
    done
    echo
fi

# ── 5. 错误检测 ──
echo -e "${BOLD}── 最近错误 ──${RESET}"
err_found=0
for lane in 0 1; do
    log="$RUN_DIR/logs/eval_par_lane${lane}.log"
    [ -f "$log" ] || continue
    errors=$(grep -E "CUDA out of memory|Traceback|OOM|Killed|segmentation fault" "$log" | grep -v "get_near_navigable_point" | tail -3)
    if [ -n "$errors" ]; then
        echo -e "  ${RED}⚠ 泳道 $lane:${RESET}"
        echo "$errors" | while IFS= read -r line; do
            echo "    $(echo "$line" | sed 's/^[0-9:]* - //' | head -c 120)"
        done
        err_found=1
    fi
done
[ "$err_found" -eq 0 ] && echo -e "  ${GREEN}✅ 无错误${RESET}"
exit 0

# vLLM 日志错误
vllm_log="$RUN_DIR/logs/vllm_${RUN}.log"
if [ ! -f "$vllm_log" ]; then
    # 尝试找 vllm 日志
    vllm_log=$(ls "$RUN_DIR"/logs/vllm_*.log 2>/dev/null | head -1)
fi
if [ -f "$vllm_log" ]; then
    vllm_errors=$(grep -E "ERROR|CUDA out of memory|RuntimeError" "$vllm_log" | tail -2)
    if [ -n "$vllm_errors" ]; then
        echo -e "  ${YELLOW}⚠ vLLM 日志:${RESET}"
        echo "$vllm_errors" | while IFS= read -r line; do
            echo "    $(echo "$line" | head -c 120)"
        done
    fi
fi
