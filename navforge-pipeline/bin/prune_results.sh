#!/bin/bash
# ─────────────────────────────────────────────────────────────
# prune_results.sh — 评测跑完后回收 SAGE 可视化产物占的盘
#
#   DRY_RUN=1 bin/prune_results.sh discovery      # 先看体积分布，什么都不删
#   bin/prune_results.sh discovery                # 真删
#   bin/prune_results.sh discovery piD 1          # 只处理某一格
#
# ★ 为什么不是把 `save_visualization` 设成 false
#   （README「三条不许动的」第 1 条，这里给出代码依据）：
#
#   run_goatbench_evaluation.py
#     :272  if cfg.save_visualization:  plt.imsave(eps_snapshot_dir/...)
#     :335  save_frontier_image=cfg.save_visualization
#     :424  if cfg.save_visualization:  logger.save_topdown_visualization(...)
#     :511  if not cfg.save_visualization:  rm -r output_dir/<subtask_id>
#     :521  if not cfg.save_visualization:  rm -r episode_dir
#
#   设成 false ⇒ 这些图**根本不会被渲染**，而我们的记录器（补丁 0002/0013）
#   是从这些图里**拷贝**它要的那几张进 records/frames/ 的。
#   没有源图 ⇒ records/frames/ 为空 ⇒ `attrib.sh --frames-root` 拿不到东西
#   ⇒ **归因包做不出来**，而那是本轮的核心交付物。
#
#   ⇒ 正确做法：**照常渲染，跑完之后删**。记录器要的那几张早已拷进
#     records/frames/，与本脚本删的是两棵树，互不相干。
#
# 目录结构（logger_goatbench.py:449-455, 555）：
#   results/<TAG>/<episode_id>/frontier/       每步每个 frontier 一张  ← 删
#                             /snapshot/       每个观测一张标注图      ← 删
#                             /visualization/  <step>_map.png 俯视图   ← **留**（论文配图）
#                             /*.json *.log                            ← **留**
#
# 环境变量：
#   DRY_RUN=1        只报体积，不删
#   KEEP_TOPDOWN=0   连俯视图也删（默认 1 = 留）
#   FORCE=1          允许对「没跑完」的格子动手（默认拒绝）
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

GROUP="${1:-discovery}"
ONLY_POL="${2:-}"
ONLY_SPLIT="${3:-}"
case "$GROUP" in discovery|heldout) ;; *) die "未知组: $GROUP" ;; esac
KEEP_TOPDOWN="${KEEP_TOPDOWN:-1}"

human() { awk -v s="$1" 'BEGIN{u="B"; if(s>1073741824){s/=1073741824;u="GB"} else if(s>1048576){s/=1048576;u="MB"} else if(s>1024){s/=1024;u="KB"} printf "%.1f %s", s, u}'; }
dsize() { [ -d "$1" ] && du -sk "$1" 2>/dev/null | cut -f1 || echo 0; }

total_free=0
found=0
for d in "$RUN_DIR/eval/"*_"${GROUP}"_s*; do
    [ -d "$d" ] || continue
    tag="$(basename "$d")"
    pol="${tag%%_*}"; sp="${tag##*_s}"
    [ -n "$ONLY_POL" ] && [ "$pol" != "$ONLY_POL" ] && continue
    [ -n "$ONLY_SPLIT" ] && [ "$sp" != "$ONLY_SPLIT" ] && continue
    res="$d/results"
    [ -d "$res" ] || continue
    found=1

    echo
    echo "════════ $tag ════════"
    # 跑完了没？没跑完就别动 —— 可能还要靠原图重做
    if [ ! -s "$RUN_DIR/eval/${tag}.jsonl" ] && [ "${FORCE:-0}" != "1" ]; then
        log "  ⚠ 没有 ${tag}.jsonl（这一格没跑完）—— **跳过**。真要删加 FORCE=1"
        continue
    fi

    # 记录器要的帧必须已经在 records/ 里 —— 这是删源图的前提
    # ⚠ `x=$(find ... | wc -l)` 在 set -euo pipefail 下是个坑：
    #   目录不存在时 find 非零退出，pipefail 让整条赋值失败，脚本**静默死掉**
    #   （只打了个标题就没了）。用 `|| true` 把 find 的失败吞掉。
    nrec=$( { find "$d/records/frames" -name '*.png' 2>/dev/null || true; } | wc -l | tr -d ' ')
    log "  records/frames 已有 ${nrec} 张（本脚本不碰 records/）"
    if [ "$nrec" -eq 0 ] && [ "${FORCE:-0}" != "1" ]; then
        log "  ❌ records/frames 是空的 —— 删了源图归因包就永远做不出来了。**跳过**。"
        log "     先查记录器为什么没落盘（补丁 0002/0013 + NAVFORGE_RECORD_DIR）。"
        continue
    fi

    # 体积分布
    sz_all=$(dsize "$res")
    sz_f=0; sz_s=0; sz_v=0
    for sub in $(find "$res" -type d -name frontier 2>/dev/null); do sz_f=$((sz_f+$(dsize "$sub"))); done
    for sub in $(find "$res" -type d -name snapshot 2>/dev/null); do sz_s=$((sz_s+$(dsize "$sub"))); done
    for sub in $(find "$res" -type d -name visualization 2>/dev/null); do sz_v=$((sz_v+$(dsize "$sub"))); done
    printf '  results 合计 %-10s ｜ frontier %-10s snapshot %-10s 俯视图 %-10s 其余 %s\n' \
        "$(human $((sz_all*1024)))" "$(human $((sz_f*1024)))" "$(human $((sz_s*1024)))" \
        "$(human $((sz_v*1024)))" "$(human $(( (sz_all-sz_f-sz_s-sz_v)*1024 )))"

    victims="$sz_f $sz_s"
    free_kb=$((sz_f + sz_s))
    dirs="frontier snapshot"
    if [ "$KEEP_TOPDOWN" != "1" ]; then dirs="$dirs visualization"; free_kb=$((free_kb+sz_v)); fi

    if [ "${DRY_RUN:-0}" = "1" ]; then
        log "  DRY_RUN ⇒ 会删 [$dirs] 下的图，释放约 $(human $((free_kb*1024)))"
        [ "$KEEP_TOPDOWN" = "1" ] && log "  （俯视图 $(human $((sz_v*1024))) 保留，论文配图要用；KEEP_TOPDOWN=0 可一并删）"
    else
        n=0
        for name in $dirs; do
            while IFS= read -r sub; do
                [ -d "$sub" ] || continue
                c=$( { find "$sub" -type f \( -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' \) -delete -print 2>/dev/null || true; } | wc -l | tr -d ' ')
                n=$((n+c))
            done < <(find "$res" -type d -name "$name" 2>/dev/null)
        done
        after=$(dsize "$res")
        freed=$(( (sz_all - after) * 1024 ))
        total_free=$((total_free + freed))
        log "  已删 ${n} 张图，释放 $(human "$freed")　results 现为 $(human $((after*1024)))"
        [ "$KEEP_TOPDOWN" = "1" ] && log "  （俯视图保留）"
    fi
done

echo
[ "$found" -eq 1 ] || { log "在 $RUN_DIR/eval/ 下没找到 *_${GROUP}_s* 的 results/"; exit 0; }
if [ "${DRY_RUN:-0}" = "1" ]; then
    log "DRY_RUN 结束，什么都没删。"
else
    log "共释放 $(human "$total_free")"
    log "★ records/ 一张没动 —— 归因包与 per-subtask 成绩不受影响。"
fi
