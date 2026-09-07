#!/bin/bash
# ─────────────────────────────────────────────────────────────
# prune_ckpt.sh — 只留 val reward 最高的那个 checkpoint，删掉其余的
#
#   DRY_RUN=1 bin/prune_ckpt.sh both     # 先看要删什么
#   bin/prune_ckpt.sh both               # 真删
#
# ★ 优先保留 checkpoint_tracker.json 中记录的 best_global_step（val reward 最高的 step），
#   如果没有 tracker 文件，才 fallback 到步数最大的。
#   SAGE 的 checkpoint_manager 会自动保留 best checkpoint，但有时我们想手动清理。
#
# 安全：删之前必须确认**要保留的那个**里有真权重，否则一个都不删。
#      experiment_log.jsonl / experiment_config.json 永远不动
#      —— 那是有效步数对齐的证据。
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

ARM="${1:?用法: bin/prune_ckpt.sh <D|R|both>}"
case "$ARM" in D|R) ARMS="$ARM" ;; both) ARMS="D R" ;; *) die "臂只能是 D / R / both" ;; esac

human() { awk 'BEGIN{s='"$1"'; u="B"; if(s>1073741824){s/=1073741824;u="GB"} else if(s>1048576){s/=1048576;u="MB"} else if(s>1024){s/=1024;u="KB"} printf "%.1f %s", s, u}'; }
has_weights() {
    ls "$1"/*.safetensors >/dev/null 2>&1 && return 0
    ls "$1"/pytorch_model*.bin >/dev/null 2>&1 && return 0
    return 1
}

total=0
for a in $ARMS; do
    base="$RUN_DIR/ckpt/pi${a}"
    echo
    echo "════════ pi${a} ════════"
    [ -d "$base" ] || { log "  没有 ${base}，跳过"; continue; }

    # ★ 优先从 checkpoint_tracker.json 读 best_global_step
    best="" bestn=-1
    tracker="$base/checkpoint_tracker.json"
    if [ -f "$tracker" ]; then
        best_step=$(python3 -c "import json; print(json.load(open('$tracker'))['best_global_step'])" 2>/dev/null)
        if [ -n "$best_step" ]; then
            best_hf="$base/global_step_${best_step}/actor/huggingface"
            if [ -d "$best_hf" ] && has_weights "$best_hf"; then
                best="$base/global_step_${best_step}"
                bestn="$best_step"
                log "  ★ 从 checkpoint_tracker.json 读到 best_global_step=${best_step}"
            else
                log "  ⚠ best_global_step=${best_step} 没有权重，fallback 到步数最大"
            fi
        fi
    fi
    # fallback：找步数最大的
    if [ -z "$best" ]; then
        for d in "$base"/global_step_*; do
            [ -d "$d" ] || continue
            n="${d##*global_step_}"
            case "$n" in ''|*[!0-9]*) continue ;; esac
            [ "$n" -gt "$bestn" ] && { bestn="$n"; best="$d"; }
        done
    fi
    [ -n "$best" ] || { log "  没有 global_step_* 目录，跳过"; continue; }

    hf="$best/actor/huggingface"
    if ! has_weights "$hf"; then
        log "  ❌ 要保留的 global_step_${bestn} 里没有权重（${hf}）"
        log "     先跑 bin/merge_ckpt.sh ${a}。**这次一个都不删。**"
        continue
    fi
    sz=$(du -sk "$hf" | cut -f1)
    [ "$sz" -gt 102400 ] || { log "  ❌ 保留目标只有 $(human $((sz*1024)))，太小不像完整权重 —— **不删**"; continue; }
    log "  ✅ 保留 global_step_${bestn}（权重 $(human $((sz*1024)))）"

    # 其余的
    victims=()
    for d in "$base"/global_step_*; do
        [ -d "$d" ] || continue
        [ "$d" = "$best" ] && continue
        victims+=("$d")
    done
    [ "${#victims[@]}" -gt 0 ] || { log "  没有多余的 checkpoint"; continue; }

    bytes=0
    for d in "${victims[@]}"; do bytes=$((bytes + $(du -sk "$d" | cut -f1) * 1024)); done
    if [ "${DRY_RUN:-0}" = "1" ]; then
        log "  DRY_RUN ⇒ 会删 ${#victims[@]} 个，释放 $(human $bytes)："
        printf '      %s\n' "${victims[@]##*/}"
    else
        rm -rf "${victims[@]}"
        total=$((total + bytes))
        log "  已删 ${#victims[@]} 个，释放 $(human $bytes)"
    fi
    log "  （experiment_log.jsonl / experiment_config.json 原样保留）"
done

echo
if [ "${DRY_RUN:-0}" = "1" ]; then
    log "DRY_RUN 结束，什么都没删。"
else
    log "共释放 $(human $total)"
fi
log "★ eval.sh 会优先选 best_global_step（val reward 最高），不需要手动软链。"
