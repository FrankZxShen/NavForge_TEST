#!/usr/bin/env bash
# NavForge · GRPO 训练守护进程 · 2026-08-13
#
# 用法（在真实终端里跑，不要在 Claude Code 的 Bash 工具里跑）：
#
#   cd /mnt/data/joey_tr/zhixuan/navforge_work
#   nohup setsid bash train_watchdog.sh > watchdog_stdout.log 2>&1 < /dev/null &
#   disown
#
# 三个都要：nohup（忽略 SIGHUP）+ setsid（脱离终端会话，新建进程组）+ disown（从当前
# shell 的作业表摘掉）。关终端、退出 Claude Code 都不会杀掉它。
#
# 手动叫停（"见好就收"的人工开关，不用等 20 小时）：
#   touch /mnt/data/joey_tr/zhixuan/navforge_work/STOP_TRAINING
#   下一次检查循环（至多 CHECK_INTERVAL_SEC 秒后）会优雅停止并写最终报告。
#
# 看进展（两份，一份是"当前快照"，一份是"从头到尾的时间线"）：
#   cat /mnt/data/joey_tr/zhixuan/navforge_work/watchdog_status.txt
#   tail -f /mnt/data/joey_tr/zhixuan/navforge_work/watchdog_report.log
#
# 它做的事：
#   1. 启动训练（max_steps 给得很大，真正的停止时机由本脚本的时间上限说了算——
#      "见好就收，不能一直训练下去" 落实成一个硬 wall-clock 上限，不是让它自己判断"好不好"）
#   2. 每 CHECK_INTERVAL_SEC 秒查一次：进程还活着吗？日志在动吗？到时间了吗？
#   3. 崩了 → 自动重启（靠 find_last_checkpoint=true 从最后一个 checkpoint 续训，
#      重启次数封顶 MAX_RESTARTS，超过就彻底停下并在报告里显著标出——不无限重试掩盖真问题）
#   4. 到时间上限 / 收到 STOP_TRAINING 文件 → 给训练进程发 SIGTERM 优雅退场，
#      等 GRACE_PERIOD_SEC 秒，还没退就 SIGKILL
#   5. 全程往 watchdog_status.txt（覆盖式快照）和 watchdog_report.log（追加式时间线）写人话

set -u

# ============================== 配置 ==============================
export NAVFORGE=/mnt/data/joey_tr/zhixuan/NavForge_TEST
export WORK=/mnt/data/joey_tr/zhixuan/navforge_work
export SAGE_ROOT=/mnt/data/joey_tr/zhixuan/SAGE_Pro/SAGE
export CORPUS=$WORK/corpus

MAX_HOURS=20                    # ★ 硬 wall-clock 上限——"不能一直训练下去"
MAX_RESTARTS=3                  # 崩溃自动重启的次数上限，超过就停止并显著报警
CHECK_INTERVAL_SEC=300          # 5 分钟查一次
STALL_MINUTES=30                # 日志超过这么久没更新 ⇒ 报"疑似卡住"（只报不杀，人来判断）
GRACE_PERIOD_SEC=120            # SIGTERM 后等这么久，还没退才 SIGKILL

EXPERIMENT_NAME=navforge_ubuntu_2026-08-13
CKPT_DIR="$WORK/checkpoints/$EXPERIMENT_NAME"
TRAIN_LOG="$WORK/logs/train_watchdog_run.log"
STATUS_FILE="$WORK/watchdog_status.txt"
REPORT_LOG="$WORK/watchdog_report.log"
STOP_FILE="$WORK/STOP_TRAINING"
PIDFILE="$WORK/train_watchdog.pid"

mkdir -p "$WORK/logs" "$CKPT_DIR"

# ============================== 工具函数 ==============================

ts() { date '+%Y-%m-%d %H:%M:%S'; }

report() {
    # 追加到时间线日志，同时回显到 watchdog 自己的 stdout（会进 nohup 的输出文件）
    echo "[$(ts)] $*" | tee -a "$REPORT_LOG"
}

write_status() {
    local phase="$1"
    local now_ts elapsed_h last_step last_reward last_log_age_min proc_alive
    now_ts=$(date +%s)
    elapsed_h=$(awk -v s="$START_TS" -v n="$now_ts" 'BEGIN{printf "%.2f", (n-s)/3600}')

    last_step="unknown"
    last_reward="unknown"
    if [ -f "$CKPT_DIR/checkpoint_tracker.json" ]; then
        last_step=$(python3 -c "import json;print(json.load(open('$CKPT_DIR/checkpoint_tracker.json')).get('last_global_step','unknown'))" 2>/dev/null || echo unknown)
        last_reward=$(python3 -c "import json;print(json.load(open('$CKPT_DIR/checkpoint_tracker.json')).get('best_val_reward_score','unknown'))" 2>/dev/null || echo unknown)
    fi

    local live_step="unknown"
    if [ -f "$TRAIN_LOG" ]; then
        live_step=$(grep -oP 'Running step \d+:\s+\d+%\|.*?\|\s*\K[\d.]+(?=/[\d.]+)' "$TRAIN_LOG" 2>/dev/null | tail -1)
        [ -z "$live_step" ] && live_step="unknown"
    fi

    if [ -f "$TRAIN_LOG" ]; then
        last_log_age_min=$(awk -v m="$(stat -c %Y "$TRAIN_LOG" 2>/dev/null || echo 0)" -v n="$now_ts" 'BEGIN{printf "%.1f", (n-m)/60}')
    else
        last_log_age_min="n/a"
    fi

    if [ -n "${TRAIN_PID:-}" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        proc_alive="yes (pid $TRAIN_PID)"
    else
        proc_alive="no"
    fi

    cat > "$STATUS_FILE" <<EOF
NavForge GRPO 训练守护进程 · 状态快照
更新时间: $(ts)
阶段: $phase

已运行: ${elapsed_h} 小时 / 上限 ${MAX_HOURS} 小时
重启次数: ${RESTART_COUNT} / ${MAX_RESTARTS}

checkpoint_tracker.json 里的确认进度（最权威，来自真实存盘）:
  last_global_step   = ${last_step}
  best_val_reward     = ${last_reward}

当前训练日志里的实时进度条（仅供参考，不是最终数字）:
  step ≈ ${live_step}

训练进程存活: ${proc_alive}
训练日志最后更新: ${last_log_age_min} 分钟前 $([ "$last_log_age_min" != "n/a" ] && awk -v m="$last_log_age_min" -v t="$STALL_MINUTES" 'BEGIN{if(m+0>t+0) print "⚠ 超过 "t" 分钟没更新，疑似卡住，人工看一眼"}')

日志: $TRAIN_LOG
checkpoint 目录: $CKPT_DIR
手动叫停: touch $STOP_FILE
EOF
}

launch_training() {
    report "启动/重启训练（第 $RESTART_COUNT 次重启，若 >0 则从最新 checkpoint 续训）"
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate szxnzero
    cd "$WORK"

    # ★ max_steps 给得很大：真正的停止时机由本脚本的 wall-clock 上限决定，不靠这个数字。
    # 断点续训完全靠 find_last_checkpoint=true（默认开）+ 同一个 save_checkpoint_path。
    setsid env CUDA_VISIBLE_DEVICES=0,1 python3 -m verl.trainer.main \
        config="$SAGE_ROOT/Evolution/examples/config_low_mem.yaml" \
        data.train_files="$WORK/CG-DATA-HD-train" \
        data.val_files="$WORK/CG-DATA-HD-val" \
        data.val_ratio=0.5 \
        data.usage_ratio=1 \
        worker.actor.model.model_path=/mnt/data/joey_tr/zhixuan/models/Qwen3-VL-2B-Instruct \
        worker.rollout.n=5 \
        worker.reward.reward_function="$SAGE_ROOT/Evolution/examples/reward_function/nav_v1.py:compute_score" \
        trainer.n_gpus_per_node=2 \
        trainer.experiment_name="$EXPERIMENT_NAME" \
        trainer.save_checkpoint_path="$CKPT_DIR" \
        trainer.logger='[console]' \
        trainer.max_steps=100000 \
        trainer.save_freq=5 \
        trainer.val_freq=5 \
        >> "$TRAIN_LOG" 2>&1 &

    TRAIN_PID=$!
    TRAIN_PGID=$TRAIN_PID   # setsid 保证子进程自成一个新进程组，组号 = 该进程 pid
    report "训练进程已启动：pid=$TRAIN_PID"
}

stop_training_gracefully() {
    local reason="$1"
    report "触发停止：$reason"
    if [ -n "${TRAIN_PID:-}" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        report "向进程组 -$TRAIN_PGID 发 SIGTERM，等最多 ${GRACE_PERIOD_SEC}s 优雅退出"
        kill -TERM "-$TRAIN_PGID" 2>/dev/null
        local waited=0
        while kill -0 "$TRAIN_PID" 2>/dev/null && [ "$waited" -lt "$GRACE_PERIOD_SEC" ]; do
            sleep 5
            waited=$((waited + 5))
        done
        if kill -0 "$TRAIN_PID" 2>/dev/null; then
            report "优雅退出超时，SIGKILL 进程组 -$TRAIN_PGID"
            kill -KILL "-$TRAIN_PGID" 2>/dev/null
        fi
    fi
}

final_report() {
    local outcome="$1"
    local last_step last_reward
    last_step="unknown"; last_reward="unknown"
    if [ -f "$CKPT_DIR/checkpoint_tracker.json" ]; then
        last_step=$(python3 -c "import json;print(json.load(open('$CKPT_DIR/checkpoint_tracker.json')).get('last_global_step','unknown'))" 2>/dev/null || echo unknown)
        last_reward=$(python3 -c "import json;print(json.load(open('$CKPT_DIR/checkpoint_tracker.json')).get('best_val_reward_score','unknown'))" 2>/dev/null || echo unknown)
    fi
    local elapsed_h
    elapsed_h=$(awk -v s="$START_TS" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}')

    report "================ 最终报告 ================"
    report "结束原因: $outcome"
    report "总运行时长: ${elapsed_h} 小时"
    report "重启次数: $RESTART_COUNT / $MAX_RESTARTS"
    report "steps_completed（来自 checkpoint_tracker.json，非手写）: $last_step"
    report "best_val_reward_score: $last_reward"
    report "checkpoint 目录: $CKPT_DIR"
    report "完整训练日志: $TRAIN_LOG"
    report "============================================"
    write_status "已结束：$outcome"
}

cleanup_and_exit() {
    stop_training_gracefully "watchdog 自身收到退出信号"
    final_report "watchdog 被信号终止"
    rm -f "$PIDFILE"
    exit 0
}
trap cleanup_and_exit SIGTERM SIGINT

# ============================== 主循环 ==============================

echo $$ > "$PIDFILE"
START_TS=$(date +%s)
RESTART_COUNT=0

report "================ 训练守护进程启动 ================"
report "上限: ${MAX_HOURS} 小时 ｜ 最多重启 ${MAX_RESTARTS} 次 ｜ 每 ${CHECK_INTERVAL_SEC}s 查一次"
report "实验名: $EXPERIMENT_NAME ｜ checkpoint 目录: $CKPT_DIR"
rm -f "$STOP_FILE"

launch_training
write_status "运行中"

while true; do
    sleep "$CHECK_INTERVAL_SEC"

    now_ts=$(date +%s)
    elapsed_h=$(awk -v s="$START_TS" -v n="$now_ts" 'BEGIN{printf "%.3f", (n-s)/3600}')

    # ① 人工叫停
    if [ -f "$STOP_FILE" ]; then
        stop_training_gracefully "检测到 $STOP_FILE（人工叫停）"
        final_report "人工叫停（STOP_TRAINING 文件）"
        rm -f "$STOP_FILE" "$PIDFILE"
        exit 0
    fi

    # ② 到时间上限——"见好就收"的硬闸门
    if awk -v e="$elapsed_h" -v m="$MAX_HOURS" 'BEGIN{exit !(e>=m)}'; then
        stop_training_gracefully "达到 ${MAX_HOURS} 小时上限"
        final_report "达到时间上限"
        rm -f "$PIDFILE"
        exit 0
    fi

    # ③ 训练进程是否还活着
    if [ -n "${TRAIN_PID:-}" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        write_status "运行中"
        continue
    fi

    # 进程没了 = 崩溃（max_steps 给了 100000，正常不会自己跑完退出）
    report "⚠ 训练进程 $TRAIN_PID 已退出（非正常，max_steps 远未到）"
    if [ -f "$CKPT_DIR/experiment_errors.jsonl" ]; then
        report "最近一次错误记录: $(tail -1 "$CKPT_DIR/experiment_errors.jsonl")"
    fi

    if [ "$RESTART_COUNT" -ge "$MAX_RESTARTS" ]; then
        report "★★ 重启次数已达上限 ${MAX_RESTARTS}，不再自动重启——需要人工介入排查 ★★"
        final_report "崩溃且超过重启上限，已停止（需要人工排查）"
        rm -f "$PIDFILE"
        exit 1
    fi

    RESTART_COUNT=$((RESTART_COUNT + 1))
    report "自动重启（$RESTART_COUNT/$MAX_RESTARTS），依赖 find_last_checkpoint 续训"
    launch_training
    write_status "崩溃后自动重启"
done
