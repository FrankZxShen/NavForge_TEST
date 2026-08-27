#!/bin/bash
# ─────────────────────────────────────────────────────────────
# eval_par.sh — 两条泳道并行评测（默认 π_D ∥ π_R）
#
#   RUN=r2b nohup bin/eval_par.sh discovery "1" piD piR \
#        > runs/r2b/logs/eval_par.log 2>&1 &
#
#   参数： [组] [split 列表（引号括起）] [策略...]
#     bin/eval_par.sh discovery "1"       piD piR
#     bin/eval_par.sh discovery "1 2 3 4" pi0 piD piR
#
# ★ 为什么能并行（之前不能）：
#   每条泳道有**自己的一套卡和端口**。之前不行是两个原因，都已修：
#     ① setup.env 是裸赋值，会盖掉命令行传的 GPU_*/VLLM_PORT
#        → lib/common.sh 2026-08-22 改为「这四个本机资源变量以命令行为准」
#     ② vllm_start 会 kill 掉占着 VLLM_PORT 的进程
#        → 端口分开之后，它只会清自己那个端口的僵尸，不再误伤对方
#
# ★ 只开两条泳道，因为每个策略要 GPU_EVAL + GPU_VLLM 两张不同的卡。
#   4 张卡 = 2 条泳道，**不是 3 条**。给三个策略就排两轮。
#
# 泳道资源（可覆盖）：
#   LANE0_VLLM=0 LANE0_EVAL=1 LANE0_PORT=31512
#   LANE1_VLLM=2 LANE1_EVAL=3 LANE1_PORT=31612
#   ⚠ 两条泳道的端口必须**拉开 ≥64**：vLLM 不止占 --port 一个端口，
#     engine core 会在它附近探测一串。31512/31513 只差 1，实测会互抢。
#
# 其它环境变量：
#   DRY_RUN=1      只排班、只做前置检查，不真跑
#   SKIP_GPU_CHECK=1  跳过「卡是不是空的」检查（你确定训练已经停了）
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

GROUP="${1:-discovery}"
SPLITS="${2:-1}"
shift 2 2>/dev/null || true
POLICIES=("$@")
[ "${#POLICIES[@]}" -gt 0 ] || POLICIES=(piD piR)
case "$GROUP" in discovery|heldout) ;; *) die "未知组: $GROUP" ;; esac

LANE0_VLLM="${LANE0_VLLM:-0}"; LANE0_EVAL="${LANE0_EVAL:-1}"; LANE0_PORT="${LANE0_PORT:-31512}"
LANE1_VLLM="${LANE1_VLLM:-2}"; LANE1_EVAL="${LANE1_EVAL:-3}"; LANE1_PORT="${LANE1_PORT:-31612}"

LOCK="$RUN_DIR/logs/eval_par.lock"
STATUS="$RUN_DIR/logs/eval_par_status.tsv"

# ── 0 · 排班：split 优先，好让第 1 个 split 最早跑完就能池化 ──
JOBS=()
for s in $SPLITS; do
    case "$s" in ''|*[!0-9]*) die "split 只能是数字，给的是 '$s'" ;; esac
    for p in "${POLICIES[@]}"; do JOBS+=("${p}:${s}"); done
done
L0=(); L1=(); i=0
for j in "${JOBS[@]}"; do
    if [ $((i % 2)) -eq 0 ]; then L0+=("$j"); else L1+=("$j"); fi
    i=$((i+1))
done

echo "════════════════════════════════════════════════════════"
echo " RUN=$RUN  组=$GROUP  split=[$SPLITS]  策略=${POLICIES[*]}"
echo " 泳道0  GPU vllm=$LANE0_VLLM eval=$LANE0_EVAL port=$LANE0_PORT  ← ${L0[*]:-（空）}"
echo " 泳道1  GPU vllm=$LANE1_VLLM eval=$LANE1_EVAL port=$LANE1_PORT  ← ${L1[*]:-（空）}"
echo "════════════════════════════════════════════════════════"

# ── 1 · 前置检查：宁可现在停，不要跑到一半才发现 ──
fail=0
note() { echo "  [$1] $2"; [ "$1" = "FAIL" ] && fail=1 || true; }

# 1a 不许两个实例同时跑
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    die "已有一个 eval_par 在跑（PID $(cat "$LOCK")）。真要重开先删 $LOCK"
fi

# 1b 权重在不在（pi0 用基座，不用查 checkpoint）
for p in "${POLICIES[@]}"; do
    case "$p" in
        pi0) [ -d "$BASE_MODEL" ] && note PASS "pi0 基座 $BASE_MODEL" || note FAIL "pi0 基座不存在: $BASE_MODEL" ;;
        piD|piR)
            hit=""
            for d in "$RUN_DIR/ckpt/${p}"/global_step_*/actor/huggingface; do
                [ -d "$d" ] || continue
                ls "$d"/*.safetensors >/dev/null 2>&1 && hit="$d"
            done
            [ -n "$hit" ] && note PASS "$p 权重 ${hit#$RUN_DIR/}" \
                          || note FAIL "$p 没有含权重的 checkpoint —— 先跑 bin/merge_ckpt.sh $p"
            ;;
        *) note FAIL "未知策略 $p" ;;
    esac
done

# 1c 端口空不空 —— 查的是**一段**，不是一个：
#    vLLM 的 engine core 会在 --port 附近探测一串内部端口。
for pt in "$LANE0_PORT" "$LANE1_PORT"; do
    if command -v lsof >/dev/null 2>&1; then
        busy=""
        for k in $(seq 0 15); do
            w="$(lsof -ti tcp:$((pt+k)) 2>/dev/null || true)"
            [ -n "$w" ] && busy="$busy $((pt+k))"
        done
        [ -z "$busy" ] && note PASS "端口段 ${pt}–$((pt+15)) 空闲" \
                       || note FAIL "端口段 ${pt}–$((pt+15)) 有占用:$busy"
    else
        note WARN "没有 lsof，跳过端口检查"
    fi
done
# 两条泳道的端口必须拉开：31512/31513 只差 1，实测 engine core 会互抢
gap=$(( LANE0_PORT > LANE1_PORT ? LANE0_PORT - LANE1_PORT : LANE1_PORT - LANE0_PORT ))
[ "$gap" -ge 64 ] && note PASS "两泳道端口相距 ${gap}（≥64）" \
                  || note FAIL "两泳道端口只差 $gap —— vLLM 会在 --port 附近探测内部端口，必须 ≥64"

# 1d 四张卡互不重叠，且是空的（训练可能还占着 2,3）
gpus="$LANE0_VLLM $LANE0_EVAL $LANE1_VLLM $LANE1_EVAL"
[ "$(printf '%s\n' $gpus | sort -u | wc -l)" -eq 4 ] \
    && note PASS "四张卡互不重叠: $gpus" || note FAIL "泳道卡有重叠: $gpus"
if [ "${SKIP_GPU_CHECK:-0}" = "1" ]; then
    note WARN "SKIP_GPU_CHECK=1，不查卡是否空闲"
elif command -v nvidia-smi >/dev/null 2>&1; then
    for g in $gpus; do
        used="$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \n' || true)"
        [ -z "$used" ] && note PASS "GPU$g 空闲" \
            || note FAIL "GPU$g 上还有进程（${used}）—— 训练停干净了吗？确认无误加 SKIP_GPU_CHECK=1"
    done
else
    note WARN "没有 nvidia-smi，跳过显卡检查"
fi

[ "$fail" -eq 0 ] || die "前置检查未过（见上），什么都没启动。"

if [ "${DRY_RUN:-0}" = "1" ]; then
    log "DRY_RUN=1 ⇒ 排班与检查都过了，不真跑。"
    exit 0
fi

# ── 2 · 起两条泳道 ──
echo "$$" > "$LOCK"
: > "$STATUS"
PIDS=""
cleanup() {
    log "收到中断，停掉两条泳道…"
    # ★ 必须先 TERM 泳道的**子进程**（那是 eval.sh），让它自己的
    #   `trap vllm_stop EXIT INT TERM` 把 vLLM 收干净。
    #   只杀泳道 subshell 的话，eval.sh 收不到信号 ⇒ vLLM 变成孤儿，
    #   继续占着显卡和端口，下次启动的前置检查就会 FAIL。
    for pid in $PIDS; do pkill -TERM -P "$pid" 2>/dev/null || true; done
    sleep 20                       # 给 vllm_stop 收尾的时间
    for pid in $PIDS; do
        pkill -KILL -P "$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
    done
    rm -f "$LOCK"
    log "已停。若 nvidia-smi 里还看得到 vLLM，手动清： kill \$(lsof -ti tcp:$LANE0_PORT -ti tcp:$LANE1_PORT)"
    exit 130
}
trap cleanup INT TERM

run_lane() {   # $1=泳道号 $2=vllm卡 $3=eval卡 $4=端口 $5.. = 作业
    local lane="$1" gv="$2" ge="$3" pt="$4"; shift 4
    local jl="$RUN_DIR/logs/eval_par_lane${lane}.log"
    : > "$jl"
    for j in "$@"; do
        local p="${j%%:*}" s="${j##*:}"
        echo "[lane$lane] ▶ $p / $GROUP / split=$s  (vllm GPU$gv:$pt, eval GPU$ge)" | tee -a "$jl"
        local t0; t0=$(date +%s)
        if GPU_VLLM="$gv" GPU_EVAL="$ge" VLLM_PORT="$pt" RUN="$RUN" \
             "$ROOT/bin/eval.sh" "$p" "$GROUP" "$s" >> "$jl" 2>&1; then
            printf '%s\t%s\t%s\tOK\t%ss\n' "$lane" "$p" "$s" "$(( $(date +%s) - t0 ))" >> "$STATUS"
            echo "[lane$lane] ✅ $p split=$s" | tee -a "$jl"
        else
            printf '%s\t%s\t%s\tFAIL\t%ss\n' "$lane" "$p" "$s" "$(( $(date +%s) - t0 ))" >> "$STATUS"
            echo "[lane$lane] ❌ $p split=$s 失败 —— 本泳道停止，见 $jl" | tee -a "$jl"
            return 1
        fi
    done
    return 0
}

if [ "${#L0[@]}" -gt 0 ]; then
    run_lane 0 "$LANE0_VLLM" "$LANE0_EVAL" "$LANE0_PORT" "${L0[@]}" &
    PIDS="$PIDS $!"
fi
if [ "${#L1[@]}" -gt 0 ]; then
    run_lane 1 "$LANE1_VLLM" "$LANE1_EVAL" "$LANE1_PORT" "${L1[@]}" &
    PIDS="$PIDS $!"
fi

rc=0
for pid in $PIDS; do wait "$pid" || rc=1; done
trap - INT TERM
rm -f "$LOCK"

# ── 3 · 汇总 ──
echo
echo "════════════════ 汇总 ════════════════"
if [ -s "$STATUS" ]; then
    printf '  %-5s %-5s %-6s %-5s %s\n' 泳道 策略 split 结果 耗时
    while IFS=$'\t' read -r l p s st t; do
        printf '  %-5s %-5s %-6s %-5s %s\n' "$l" "$p" "$s" "$st" "$t"
    done < "$STATUS"
else
    echo "  （没有作业完成）"
fi
echo
if [ "$rc" -eq 0 ]; then
    log "全部完成。接着跑："
    echo "    RUN=$RUN bin/pool_splits.sh $GROUP ${POLICIES[*]}"
    echo "    RUN=$RUN bin/report.sh $GROUP"
else
    log "⚠ 有泳道失败，**先别池化** —— 池化闸门会因 split 集合不齐而拒绝，那是对的。"
    echo "    看日志： $RUN_DIR/logs/eval_par_lane0.log / lane1.log"
fi
exit "$rc"
