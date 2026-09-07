#!/bin/bash
# ─────────────────────────────────────────────────────────────
# stop_train.sh — 手动停训练。**你判断什么时候停，脚本只负责停干净。**
#
#   bin/stop_train.sh status        只看现状，什么都不动
#   bin/stop_train.sh D             停 D 臂，立刻
#   bin/stop_train.sh D next        停 D 臂，但等下一个 checkpoint 落盘后再停
#   bin/stop_train.sh both          两臂都停，立刻
#   bin/stop_train.sh both next     两臂都等各自下一个存点
#
# ★ 立刻停会损失「自上次存点以来」的进度。SAVE_FREQ=20 ⇒ 最多丢 19 步。
#   `next` 模式先等新的 global_step_* 目录出现再杀，一步都不丢，
#   代价是最多多等 SAVE_FREQ 步的时间。
#
# 环境变量：
#   GRACE=90        SIGTERM 后等多久再 SIGKILL
#   MAX_WAIT=7200   next 模式最多等多久（秒），超时就直接停
#   DRY_RUN=1       只报要停谁，不真停
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

CMD="${1:?用法: bin/stop_train.sh <status|D|R|both> [now|next]}"
MODE="${2:-now}"
GRACE="${GRACE:-90}"
MAX_WAIT="${MAX_WAIT:-7200}"

arm_pid() { pgrep -f "trainer.experiment_name=pi${1}" 2>/dev/null | head -1 || true; }

last_step() {   # $1=臂 → 最大的 global_step_N（没有则打印 -1）
    local n best=-1
    for d in "$RUN_DIR/ckpt/pi${1}"/global_step_*; do
        [ -d "$d" ] || continue
        n="${d##*global_step_}"
        case "$n" in ''|*[!0-9]*) continue ;; esac
        [ "$n" -gt "$best" ] && best="$n"
    done
    echo "$best"
}

show() {   # $1=臂
    local a="$1" pid; pid="$(arm_pid "$a" || true)"
    echo
    echo "──────── pi${a} ────────"
    if [ -n "$pid" ]; then
        echo "  进程   PID ${pid}　已跑 $(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')"
    else
        echo "  进程   不在（已结束或还没起）"
    fi
    local ls_; ls_="$(last_step "$a")"
    [ "$ls_" -ge 0 ] && echo "  存点   最新 global_step_${ls_}" || echo "  存点   还没有"
    local el="$RUN_DIR/ckpt/pi${a}/experiment_log.jsonl"
    [ -f "$el" ] || { echo "  日志   还没有"; return; }
    "$PY_TRAIN" - "$el" <<'PYEOF'
import json, sys
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if line:
        try: rows.append(json.loads(line))
        except Exception: pass
def flat(o, p=""):
    out = {}
    for k, v in (o or {}).items():
        if isinstance(v, dict): out.update(flat(v, p + k + "/"))
        else: out[p + k] = v
    return out
steps, vals, cum = 0, [], None
for r in rows:
    f = flat(r)
    if any(k.endswith("effective_group_rate") for k in f): steps += 1
    for k, v in f.items():
        if k.endswith("cum_effective_steps"): cum = v
        if k.endswith("val/overall_reward"): vals.append((r.get("step"), v))
print(f"  进度   名义步 {steps}　累计有效步数 {cum if cum is None else round(cum,2)}")
if vals:
    print("  验证   " + " ".join(f"{s}:{v:+.3f}" for s, v in vals[-6:]))
    series = [v for _, v in vals]
    best = max(series); since = len(series) - 1 - series.index(best)
    print(f"  峰值   {best:+.3f}　已 {since} 个验证点未创新高"
          + ("　← 还在爬，通常不该停" if since == 0 else ""))
else:
    print("  验证   还没有验证点")
PYEOF
}

wait_next_save() {   # $1=臂  —— 等新的 global_step_* 出现
    local a="$1" base; base="$(last_step "$a" || echo -1)"
    echo "  等 pi${a} 下一个存点（当前最新 global_step_${base}，最多等 $((MAX_WAIT/60)) 分钟）…"
    local waited=0 now
    while [ "$waited" -lt "$MAX_WAIT" ]; do
        arm_pid "$a" 2>/dev/null | grep -q . || { echo "  进程自己结束了，不用再等"; return 0; }
        now="$(last_step "$a")"
        if [ "$now" -gt "$base" ]; then
            echo "  ✅ 新存点 global_step_${now} 已落盘"
            sleep 20            # 让 merge/写盘收尾
            return 0
        fi
        sleep 30; waited=$((waited+30))
    done
    echo "  ⚠ 等了 $((MAX_WAIT/60)) 分钟没等到新存点，直接停"
}

do_stop() {   # $1=臂
    local a="$1" pid; pid="$(arm_pid "$a" || true)"
    if [ -z "$pid" ]; then echo "  pi${a} 进程不在，无需停"; return; fi
    if [ "${DRY_RUN:-0}" = "1" ]; then echo "  DRY_RUN ⇒ 本会停 pi${a}（PID ${pid}）"; return; fi
    [ "$MODE" = next ] && wait_next_save "$a"
    pid="$(arm_pid "$a" || true)"
    [ -n "$pid" ] || { echo "  pi${a} 已自行结束"; return; }
    echo "  停 pi${a}（PID ${pid}）— SIGTERM"
    kill -TERM "$pid" 2>/dev/null
    local i=0
    while [ "$i" -lt "$GRACE" ] && kill -0 "$pid" 2>/dev/null; do sleep 5; i=$((i+5)); done
    if kill -0 "$pid" 2>/dev/null; then
        echo "  ${GRACE}s 未退出 — SIGKILL"; kill -KILL "$pid" 2>/dev/null; sleep 5
    fi
    echo "  ✅ pi${a} 已停　保留的存点："
    ls -d "$RUN_DIR/ckpt/pi${a}"/global_step_* 2>/dev/null | sort -t_ -k3 -n | sed 's/^/      /'
}

case "$CMD" in
    status)
        show D; show R; echo
        echo "★ 停的时候： bin/stop_train.sh <D|R|both> [now|next]"
        echo "  now  = 立刻（丢掉自上次存点以来的进度）"
        echo "  next = 等下一个存点落盘再停（一步不丢）"
        ;;
    D|R)
        show "$CMD"; echo; echo "模式 ${MODE}"; do_stop "$CMD"
        ;;
    both)
        show D; show R; echo; echo "模式 ${MODE}"
        do_stop D; do_stop R
        ;;
    *) die "第一个参数只能是 status / D / R / both" ;;
esac
