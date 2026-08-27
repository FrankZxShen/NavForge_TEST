#!/bin/bash
# ─────────────────────────────────────────────────────────────
# stop_all.sh — 一键停掉本流水线起的所有进程，并清干净端口/锁
#
#   bin/stop_all.sh              停评测相关的一切（默认）
#   bin/stop_all.sh all          连训练一起停
#   bin/stop_all.sh train        只停训练
#   DRY_RUN=1 bin/stop_all.sh    只列要杀谁，不动手
#
# ★ 只杀**本仓库**的进程。判据三条，任一命中才算「我们的」：
#     ① 命令行里出现本仓库路径（$ROOT）
#     ② PID 记在我们自己的 pidfile 里（runs/*/logs/vllm_*.pid）
#     ③ 占着我们约定的端口段，且命令行像 vLLM
#   README 记过一次事故：`pkill -f vllm` 把别人的服务也杀了。
#   **绝不按裸进程名全机 pkill。**
#   真要不管三七二十一，显式 `ALL_USERS=1`（会先列清单再动手）。
#
# 顺序讲究：先停 eval_par 主控（它自己的 trap 会收 vLLM），
# 再补杀漏网的，最后才清端口 —— 反过来会让主控又拉起下一个作业。
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

SCOPE="${1:-eval}"
case "$SCOPE" in eval|train|all) ;; *) die "范围只能是 eval / train / all" ;; esac
DRY="${DRY_RUN:-0}"
ME=$$

# 端口段：setup.env 的 + 两条泳道默认 + 曾用过的 31513
PORT_BASES="${VLLM_PORT:-31512} 31512 31513 31612 ${STOP_EXTRA_PORTS:-}"

killed_total=0

# 打印一个 pid 的命令行（截断，够认人就行）
cmd_of() { ps -o command= -p "$1" 2>/dev/null | cut -c1-110; }

# 是不是「我们的」进程
is_ours() {
    local pid="$1" c; c="$(ps -o command= -p "$pid" 2>/dev/null || true)"
    [ -n "$c" ] || return 1
    [ "${ALL_USERS:-0}" = "1" ] && return 0
    case "$c" in *"$ROOT"*) return 0 ;; esac
    return 1
}

# 收集 → 列出 → TERM → 等 → KILL
reap() {   # $1=说明  $2..=pid
    local what="$1"; shift
    local pids="" p
    for p in "$@"; do
        [ -n "$p" ] || continue
        [ "$p" = "$ME" ] && continue
        kill -0 "$p" 2>/dev/null || continue
        pids="$pids $p"
    done
    [ -n "${pids// /}" ] || { echo "  ·  ${what}：没有"; return 0; }
    echo "  ▶  ${what}："
    for p in $pids; do echo "       $p  $(cmd_of "$p")"; done
    if [ "$DRY" = "1" ]; then echo "       DRY_RUN ⇒ 不动手"; return 0; fi
    for p in $pids; do kill -TERM "$p" 2>/dev/null || true; done
    local i=0
    while [ "$i" -lt 20 ]; do
        local alive=0
        for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ "$alive" -eq 0 ] && break
        sleep 1; i=$((i+1))
    done
    for p in $pids; do
        if kill -0 "$p" 2>/dev/null; then
            echo "       20s 未退 ⇒ KILL $p"; kill -KILL "$p" 2>/dev/null || true
        fi
        killed_total=$((killed_total+1))
    done
}

# 按模式找我们的进程
find_ours() {   # $1=pgrep 模式
    local out="" p
    for p in $(pgrep -f "$1" 2>/dev/null || true); do
        [ "$p" = "$ME" ] && continue
        is_ours "$p" && out="$out $p"
    done
    echo "$out"
}

echo "════════════════════════════════════════════════"
echo " stop_all  范围=$SCOPE  仓库=$ROOT  RUN=$RUN${DRY:+  [DRY_RUN=$DRY]}"
[ "${ALL_USERS:-0}" = "1" ] && echo " ⚠ ALL_USERS=1：不再限定本仓库"
echo "════════════════════════════════════════════════"

if [ "$SCOPE" = eval ] || [ "$SCOPE" = all ]; then
    echo "── 评测 ──"
    # ① 主控优先：它的 trap 会去收自己的泳道和 vLLM
    reap "eval_par 主控" $(find_ours "bin/eval_par\.sh")
    [ "$DRY" = 1 ] || sleep 3
    # ② 漏网的泳道 / 单跑的 eval.sh
    reap "eval.sh" $(find_ours "bin/eval\.sh")
    # ③ 评测主体
    reap "run_goatbench_evaluation" $(find_ours "run_goatbench_evaluation\.py")
    # ④ vLLM：先按我们自己写的 pidfile，最准
    vp=""
    for f in "$ROOT"/runs/*/logs/vllm_*.pid; do
        [ -f "$f" ] || continue
        p="$(cat "$f" 2>/dev/null || true)"
        [ -n "$p" ] && kill -0 "$p" 2>/dev/null && vp="$vp $p"
    done
    reap "vLLM（按 pidfile）" $vp
fi

if [ "$SCOPE" = train ] || [ "$SCOPE" = all ]; then
    echo "── 训练 ──"
    reap "train.sh"        $(find_ours "bin/train\.sh")
    reap "verl.trainer"    $(find_ours "verl\.trainer\.main")
    reap "ray（本仓库的）"  $(find_ours "ray::")
fi

# ── 端口：只清「像 vLLM」的占用者 ──
echo "── 端口 ──"
if command -v lsof >/dev/null 2>&1; then
    seen=""
    for base in $PORT_BASES; do
        case "$base" in ''|*[!0-9]*) continue ;; esac
        for p in $(lsof -ti tcp:"$base"-$((base+15)) 2>/dev/null || true); do
            case " $seen " in *" $p "*) continue ;; esac
            seen="$seen $p"
            c="$(ps -o command= -p "$p" 2>/dev/null || true)"
            case "$c" in
                *vllm*|*api_server*|*"$ROOT"*)
                    reap "端口 ${base}–$((base+15)) 上的 vLLM" "$p" ;;
                *)
                    echo "  ⚠ 端口段 ${base}–$((base+15)) 上有 PID ${p}，但不像我们的，**不动**："
                    echo "       $(echo "$c" | cut -c1-110)" ;;
            esac
        done
    done
    [ -n "${seen// /}" ] || echo "  ·  约定端口段都空着"
else
    echo "  ⚠ 没有 lsof，跳过端口清理"
fi

# ── 收尾 ──
echo "── 收尾 ──"
if [ "$DRY" = "1" ]; then
    echo "  DRY_RUN ⇒ 不删锁、不删 pidfile"
else
    for f in "$ROOT"/runs/*/logs/eval_par.lock; do [ -e "$f" ] && { rm -f "$f"; echo "  删锁 ${f#$ROOT/}"; }; done
    for f in "$ROOT"/runs/*/logs/vllm_*.pid; do
        [ -f "$f" ] || continue
        p="$(cat "$f" 2>/dev/null || true)"
        if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then rm -f "$f"; echo "  删过期 pidfile ${f#$ROOT/}"; fi
    done
    echo "  共处理 $killed_total 个进程"
fi

echo "── 现状 ──"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU /'
    apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true)"
    [ -n "$apps" ] && { echo "  ⚠ 卡上仍有进程："; echo "$apps" | sed 's/^/     /'; } \
                   || echo "  ✅ 卡上没有计算进程"
    echo "  （Memory-Used 不为 0 但没有进程 = 显存没回收，等几十秒再看）"
else
    echo "  （没有 nvidia-smi）"
fi
left="$(find_ours "bin/eval_par\.sh|bin/eval\.sh|run_goatbench|verl\.trainer")"
[ -n "${left// /}" ] && { echo "  ⚠ 还有残留："; for p in $left; do echo "     $p $(cmd_of "$p")"; done; } \
                     || echo "  ✅ 本仓库没有残留进程"
