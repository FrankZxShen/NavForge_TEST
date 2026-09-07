#!/bin/bash
# ─────────────────────────────────────────────────────────────
# merge_ckpt.sh — 把 FSDP 分片合成 HF 权重，**验证过之后**才删分片
#
#   bin/merge_ckpt.sh D          # 只处理 D 臂
#   bin/merge_ckpt.sh R
#   bin/merge_ckpt.sh both       # 两臂
#
# ★ 为什么必须先合并：训练写的 huggingface/ 里**只有 config.json /
#   generation_config.json / processor**，**没有权重**
#   （fsdp_checkpoint_manager.py:115-121 只 save_pretrained 了这三样）。
#   真正的权重在 model_world_size_<N>_rank_<M>.pt 里。
#   直接删 .pt ⇒ 模型永久丢失。
#
# 删除策略（保守）：
#   · optim_* / extra_state_* —— 只是优化器状态和 RNG，合并后即可删；
#     代价是这个 checkpoint 不能再 resume 续训。
#   · model_* —— 只在 huggingface/ 里**确实出现了权重文件且非空**之后才删。
#
# 环境变量：
#   DRY_RUN=1     只报要删什么，不真删
#   KEEP_OPTIM=1  保留 optim_/extra_state_（想续训就设它）
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

ARM="${1:?用法: bin/merge_ckpt.sh <D|R|both>}"
case "$ARM" in D|R) ARMS="$ARM" ;; both) ARMS="D R" ;; *) die "臂只能是 D / R / both" ;; esac

MERGER="$SAGE_SRC/Evolution/scripts/model_merger.py"
[ -f "$MERGER" ] || die "找不到 ${MERGER}"

human() { awk 'BEGIN{s='"$1"'; u="B"; if(s>1073741824){s/=1073741824;u="GB"} else if(s>1048576){s/=1048576;u="MB"} else if(s>1024){s/=1024;u="KB"} printf "%.1f %s", s, u}'; }

# huggingface/ 里有没有真权重（不是只有 config）
has_weights() {
    local hf="$1"
    [ -d "$hf" ] || return 1
    ls "$hf"/*.safetensors >/dev/null 2>&1 && return 0
    ls "$hf"/pytorch_model*.bin >/dev/null 2>&1 && return 0
    return 1
}

total_freed=0
for a in $ARMS; do
    base="$RUN_DIR/ckpt/pi${a}"
    [ -d "$base" ] || { log "跳过 pi${a}：没有 ${base}"; continue; }
    found=0
    for step in "$base"/global_step_*; do
        [ -d "$step" ] || continue
        for sub in actor critic; do
            d="$step/$sub"
            [ -d "$d" ] || continue
            ls "$d"/model_world_size_*_rank_*.pt >/dev/null 2>&1 || continue
            found=1
            echo
            echo "──────── ${d} ────────"

            hf="$d/huggingface"
            if has_weights "$hf"; then
                log "  已有合并权重，跳过合并"
            else
                log "  合并中…（model_merger.py）"
                ( cd "$SAGE_SRC/Evolution" && "$PY_TRAIN" scripts/model_merger.py --local_dir "$d" ) \
                    || { log "  ❌ 合并失败 —— **不删任何东西**，分片原样保留"; continue; }
            fi

            # ★ 删之前再验一次，绝不靠「合并命令退出码 0」这一个信号
            if ! has_weights "$hf"; then
                log "  ❌ ${hf} 里仍然没有权重文件 —— **不删**，分片原样保留"
                continue
            fi
            sz=$(du -sk "$hf" | cut -f1)
            [ "$sz" -gt 102400 ] || { log "  ❌ huggingface/ 只有 $(human $((sz*1024)))，太小不像完整权重 —— **不删**"; continue; }
            log "  ✅ 合并权重已就位（$(human $((sz*1024)))）"

            # 该删的
            del=()
            while IFS= read -r f; do del+=("$f"); done < <(ls "$d"/model_world_size_*_rank_*.pt 2>/dev/null)
            if [ "${KEEP_OPTIM:-0}" != "1" ]; then
                while IFS= read -r f; do del+=("$f"); done < <(ls "$d"/optim_world_size_*_rank_*.pt "$d"/extra_state_world_size_*_rank_*.pt 2>/dev/null)
            else
                log "  KEEP_OPTIM=1 ⇒ 保留 optim_/extra_state_（可续训）"
            fi
            [ "${#del[@]}" -gt 0 ] || { log "  没有可删的分片"; continue; }

            bytes=0
            for f in "${del[@]}"; do bytes=$((bytes + $(du -k "$f" | cut -f1) * 1024)); done
            if [ "${DRY_RUN:-0}" = "1" ]; then
                log "  DRY_RUN ⇒ 本可释放 $(human $bytes)，共 ${#del[@]} 个文件："
                printf '      %s\n' "${del[@]##*/}"
            else
                rm -f "${del[@]}"
                total_freed=$((total_freed + bytes))
                log "  已删 ${#del[@]} 个分片，释放 $(human $bytes)"
                log "  ⚠ 该 checkpoint 已不能 resume 续训（权重仍可用于评测/推理）"
            fi
        done
    done
    [ "$found" -eq 1 ] || log "pi${a}：没找到任何 model_world_size_*.pt"
done

echo
if [ "${DRY_RUN:-0}" = "1" ]; then
    log "DRY_RUN 结束，什么都没删。去掉 DRY_RUN=1 才真删。"
else
    log "共释放 $(human $total_freed)"
fi
log "★ 评测用的权重路径： $RUN_DIR/ckpt/pi<臂>/global_step_<N>/actor/huggingface"
