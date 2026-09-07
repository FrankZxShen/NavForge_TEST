#!/bin/bash
# report.sh — 出数（闸门数一律实算，不读手写汇总）
#   用法: bin/report.sh [group]
. "$(dirname "$0")/../lib/common.sh"
load_setup
GROUP="${1:-discovery}"
cd "$ROOT"

for p in pi0 piD piR; do
    R="$RUN_DIR/eval/${p}_${GROUP}/records/decisions.jsonl"
    [ -f "$R" ] || { log "⚠ 缺 $R，跳过 $p"; continue; }
    "$PY_EVAL" -m tools.stage_a.sage_decisions stats \
        --records "$R" --out "$RUN_DIR/eval/${p}_${GROUP}_facts.json" \
        && log "✅ ${p} facts"
done

for pair in "D_vs_0:piD:pi0" "R_vs_0:piR:pi0" "D_vs_R:piD:piR"; do
    IFS=':' read -r name a b <<< "$pair"
    A="$RUN_DIR/eval/${a}_${GROUP}.jsonl"; B="$RUN_DIR/eval/${b}_${GROUP}.jsonl"
    [ -f "$A" ] && [ -f "$B" ] || { log "⚠ 缺 $a/$b 的 jsonl，跳过 $name"; continue; }
    "$PY_EVAL" -m tools.stage_a.eval_compare compare \
        --a "$A" --b "$B" \
        --split "$ROOT/eval_split.json" --group "$GROUP" \
        --out "$RUN_DIR/eval/cmp_${name}.json" && log "✅ cmp_${name}"
done

log "=== 出数完成 ==="
log "★ 本轮 π_0 只跑一次 ⇒ 噪声地板未知 ⇒ 所有比较一律按 UNDERPOWERED 解读，"
log "  主表状态写 DEFERRED（没测），不是 INCONCLUSIVE（测了没结论）。"
