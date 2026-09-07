#!/bin/bash
# ─────────────────────────────────────────────────────────────
# emergency_prune_live.sh — 训练**正在跑**时紧急腾盘，安全删旧 checkpoint
#
#   RUN=r2c bin/emergency_prune_live.sh D          # 看一眼，不删（默认 DRY_RUN）
#   RUN=r2c DRY_RUN=0 bin/emergency_prune_live.sh D # 真删
#
# ★ 为什么需要这个而不是直接 rm -rf：训练进程此刻可能正在往某个
#   global_step_N/ 里写文件（FSDP 分片是并发写的，跨秒写完）。删中它
#   = 半份 checkpoint，之后 merge/resume 都会诡异地失败，且很难查。
#
# 安全规则：
#   ① 只留数值最大的 KEEP 个 global_step_*（默认 2）
#   ② 候选删除目录的 mtime 必须在 GRACE 秒之前（默认 120s）——
#      不满足就跳过它，下次再检查，绝不删「看起来还在动」的目录
#   ③ 永远不碰数值最大的那个（即便它已经写完很久，也当作"当前"保留）
#
# 可以只跑一次，也可以塞进 while 循环每隔几分钟跑一次陪着训练：
#   while true; do RUN=r2c DRY_RUN=0 bin/emergency_prune_live.sh D; sleep 300; done
#
# ⚠ 写法上刻意避开 bash 4+ 专属语法（mapfile、进程替换里套 case）——
#   macOS 系统自带 bash 是 3.2（GPL v3 之前那版，苹果不会再升），
#   这两样在 3.2 上要么直接 command not found，要么把 <(...) 的括号计数搞乱。
#   全部改用临时文件 + grep，3.2/4/5 都能跑。
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

ARM="${1:?用法: bin/emergency_prune_live.sh <D|R>}"
KEEP="${KEEP:-2}"
GRACE="${GRACE:-120}"
DRY_RUN="${DRY_RUN:-1}"

base="$RUN_DIR/ckpt/pi${ARM}"
[ -d "$base" ] || { log "没有 ${base}，无事可做"; exit 0; }

human() { awk 'BEGIN{s='"$1"'; u="B"; if(s>1073741824){s/=1073741824;u="GB"} else if(s>1048576){s/=1048576;u="MB"} printf "%.1f %s", s, u}'; }
now=$(date +%s)

# 收集数值最大的 N 个 = 保留区；其余进候选删除。
# 用临时文件而不是 mapfile（bash 3.2 没有 mapfile）。
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
for d in "$base"/global_step_*; do
    [ -d "$d" ] || continue
    n="${d##*global_step_}"
    echo "$n" | grep -qE '^[0-9]+$' || continue
    echo "$n $d" >> "$LIST"
done
sort -rn -k1,1 -o "$LIST" "$LIST"

total=$(wc -l < "$LIST" | tr -d ' ')
if [ "$total" -le "$KEEP" ]; then
    log "${ARM} 臂: ${total} 份 checkpoint，未超过保留数 ${KEEP}，无需清"
    exit 0
fi

log "${ARM} 臂: 盘上 ${total} 份，保留数值最大的 ${KEEP} 份，候选删除 $((total-KEEP)) 份"
freed=0
i=0
while read -r n d; do
    i=$((i+1))
    [ "$i" -le "$KEEP" ] && continue     # 前 KEEP 行是保留区
    mt=$(stat -f %m "$d" 2>/dev/null || stat -c %Y "$d" 2>/dev/null)
    age=$(( now - mt ))
    if [ "$age" -lt "$GRACE" ]; then
        log "  ⏸ global_step_${n}（${age}s 前才动过，< ${GRACE}s 保护期）—— 跳过，下次再看"
        continue
    fi
    sz=$(du -sk "$d" 2>/dev/null | cut -f1)
    if [ "$DRY_RUN" = "1" ]; then
        log "  DRY_RUN ⇒ 会删 global_step_${n}（$(human $((sz*1024)))）"
    else
        rm -rf "$d" && log "  ✅ 已删 global_step_${n}（释放 $(human $((sz*1024)))）"
        freed=$((freed + sz))
    fi
done < "$LIST"
if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN=1 ⇒ 什么都没删，确认无误加 DRY_RUN=0"
else
    log "共释放 $(human $((freed*1024)))"
fi
