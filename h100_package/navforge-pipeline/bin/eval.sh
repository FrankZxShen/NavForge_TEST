#!/bin/bash
# ─────────────────────────────────────────────────────────────
# eval.sh — 按 SAGE 原生方式评一个策略
#   用法: bin/eval.sh <policy> [group] [split]
#     policy : pi0 | piD | piR
#     group  : discovery（默认）| heldout
#     split  : 1（默认，每场景第 1 个 episode）| 2..10 | 0（满 10 个）
#
# ★ 与 SAGE 原生的唯一差别：两个环境变量开决策落盘。
#   单进程、单卡、save_visualization 保持 SAGE 默认的 true。
#   （设 false 会让 SAGE 每个 subtask `rm -r` 自己的目录，
#     先删决策帧、又删 image_goal.png —— 我们在这上面栽过两次。）
#
# ★ 2026-08-22 改：产物路径带 `_s<SPLIT>` 后缀。
#   原因：旧版 `OUT="$RUN_DIR/eval/${POLICY}_${GROUP}"` 不含 split，
#   跑完 split=1 再跑 split=2 会把成绩文件覆盖成只剩 split 2，
#   而 records/ 里的决策却是两份 —— **决策两份、成绩一份的静默不一致**，
#   report.sh 照样出数，数是错的。
#   多个 split 跑完后用 `bin/pool_splits.sh` 合成 report.sh 读的规范路径。
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

POLICY="${1:?用法: bin/eval.sh <pi0|piD|piR> [group] [split]}"
GROUP="${2:-discovery}"
SPLIT="${3:-1}"
case "$SPLIT" in ''|*[!0-9]*) die "split 只能是 0..10 的整数，给的是 '$SPLIT'" ;; esac
[ "$SPLIT" -le 10 ] || die "split 只能是 0..10，给的是 $SPLIT"
TAG="${POLICY}_${GROUP}_s${SPLIT}"

# ★ 解析 checkpoint（2026-08-21 改，2026-08-24 改为优先选 best_global_step）。
#   两种布局都认：
#   ① r1b：ckpt/piD 本身是指向 .../actor/huggingface 的软链
#   ② r2 ：ckpt/piD/ 是真目录，里面有 global_step_*/actor/huggingface
#          —— 这一层还放着 experiment_log.jsonl（有效步数的证据），不能被软链覆盖，
#             所以由这里自动挑 checkpoint。
#   ★ 优先选 checkpoint_tracker.json 中记录的 best_global_step（val reward 最高的 step），
#     如果没有 tracker 文件或 best checkpoint 没有权重，才 fallback 到步数最大的。
resolve_ckpt() {
    local base="$1"
    [ -e "$base" ] || die "权重不存在: $base"
    # ⚠ `ls a b` 只要有一个不存在就返回非零 —— 即使另一个列出来了。
    #    所以两种权重文件必须分开判，不能写在同一条 ls 里。
    _hasw() {
        # ★ 必须有 config.json：vLLM 认的是"HF 模型目录"，光有权重文件不算。
        [ -f "$1/config.json" ] || return 1
        ls "$1"/*.safetensors      >/dev/null 2>&1 && return 0
        ls "$1"/pytorch_model*.bin >/dev/null 2>&1 && return 0
        return 1
    }
    # ① 直接就是模型目录
    if _hasw "$base"; then
        echo "$base"; return
    fi
    # ② 优先从 checkpoint_tracker.json 读 best_global_step
    local tracker="$base/checkpoint_tracker.json"
    if [ -f "$tracker" ]; then
        local best_step
        best_step=$(python3 -c "import json; print(json.load(open('$tracker'))['best_global_step'])" 2>/dev/null)
        if [ -n "$best_step" ]; then
            local best_hf="$base/global_step_${best_step}/actor/huggingface"
            if [ -d "$best_hf" ] && _hasw "$best_hf"; then
                log "★ 选 best checkpoint: global_step_${best_step}（val reward 最高）" >&2
                echo "$best_hf"; return
            else
                log "⚠ best_global_step=${best_step} 的 checkpoint 没有权重，fallback 到步数最大" >&2
            fi
        fi
    fi
    # ③ fallback：找 global_step_N 里步数最大、且**确实有权重**的那个
    local best="" bestn=-1 n hf
    for d in "$base"/global_step_*; do
        [ -d "$d" ] || continue
        n="${d##*global_step_}"
        case "$n" in ''|*[!0-9]*) continue ;; esac
        hf="$d/actor/huggingface"
        _hasw "$hf" || continue
        [ "$n" -gt "$bestn" ] && { bestn="$n"; best="$hf"; }
    done
    [ -n "$best" ] || die "在 $base 下找不到含权重的 checkpoint —— 先跑 bin/merge_ckpt.sh"
    echo "$best"
}

case "$POLICY" in
    pi0) MODEL_DIR="$BASE_MODEL" ;;
    piD) MODEL_DIR="$(resolve_ckpt "$RUN_DIR/ckpt/piD")" ;;
    piR) MODEL_DIR="$(resolve_ckpt "$RUN_DIR/ckpt/piR")" ;;
    *)   die "未知策略: $POLICY" ;;
esac
[ -d "$MODEL_DIR" ] || die "权重不存在: $MODEL_DIR"
# ★ 起 vLLM 要几十秒才会报错，这里先把它要的东西查掉，省得白等
[ -f "$MODEL_DIR/config.json" ] || die "$MODEL_DIR 里没有 config.json —— vLLM 会报
  'Invalid repository ID or local directory specified'。
  它要的是 HF 模型目录（形如 .../global_step_N/actor/huggingface），不是 ckpt/<policy> 那一层。"
log "权重: $MODEL_DIR"
case "$GROUP" in discovery|heldout) ;; *) die "未知组: $GROUP" ;; esac

OUT="$RUN_DIR/eval/${TAG}"
mkdir -p "$OUT"/{records,results}

# ★ 同一个 (策略, 组, split) 重跑会污染 records/（记录器是追加写）。
#   但「上次跑完了」和「上次跑一半崩了」要区别对待：
#     · 跑完了  ⇒ records 是成品，重跑会让决策翻倍而成绩不变 ⇒ **拦住**
#     · 崩掉了  ⇒ records 是半截垃圾，本来就该丢 ⇒ **自动归档后继续**
#   判据用 `$RUN_DIR/eval/<TAG>.jsonl` 在不在：它只在 reconstruct 成功后才写，
#   是「这一格真的跑完了」的唯一凭据。
#   2026-08-22 加这一层的起因：崩在第 12 条决策上，重跑被自己的闸门挡住，
#   而那 12 条本来就是废的 —— 闸门对，粒度太粗。
_DONE_MARK="$RUN_DIR/eval/${TAG}.jsonl"
if [ -s "$OUT/records/decisions.jsonl" ]; then
    _n="$(wc -l < "$OUT/records/decisions.jsonl" | tr -d ' ')"
    if [ "${FORCE_RERUN:-0}" = "1" ] || [ ! -s "$_DONE_MARK" ]; then
        bak="$OUT/records.$(date +%Y%m%d_%H%M%S).bak"
        mv "$OUT/records" "$bak" && mkdir -p "$OUT/records"
        if [ -s "$_DONE_MARK" ]; then
            log "FORCE_RERUN=1 ⇒ 旧记录（${_n} 行）已归档到 $(basename "$bak")"
        else
            log "上次没跑完（没有 $(basename "$_DONE_MARK")）⇒ 半截记录 ${_n} 行已归档到 $(basename "$bak")，继续"
        fi
    else
        die "$OUT/records/decisions.jsonl 已有 ${_n} 行，且 $(basename "$_DONE_MARK") 也在
     —— 这一格**上次是跑完的**。记录器是追加写，直接重跑会让决策数翻倍而成绩数不变。
     真要重跑加 FORCE_RERUN=1（旧记录挪成 .bak，不删）。"
    fi
fi

# ── cfg：从 SAGE 的模板改 4 处，写进本仓库，不碰 SAGE 目录 ──
CFG="$OUT/eval.yaml"
sed -e "s#^exp_name:.*#exp_name: \"${TAG}\"#" \
    -e "s#^output_parent_dir:.*#output_parent_dir: \"$OUT/results\"#" \
    -e "s#^test_data_dir:.*#test_data_dir: \"$SAGE_SRC/data/goat_bench_val_split/${GROUP}/content/\"#" \
    -e "s#^scene_data_path:.*#scene_data_path: \"$HM3D_DIR\"#" \
    "$SAGE_SRC/cfg/eval_goatbench.yaml" > "$CFG"

for k in exp_name output_parent_dir test_data_dir scene_data_path; do
    grep -q "^$k:" "$CFG" || die "cfg 缺 ${k}（SAGE 模板变了？）"
done
grep -q '^save_visualization: *true' "$CFG" || die "save_visualization 必须是 true，见本文件头注释"
log "cfg: $CFG"

# ── 权重指纹，先记下来 ──
find "$MODEL_DIR" \( -name '*.safetensors' -o -name '*.bin' \) -exec sha256sum {} \; \
    > "$OUT/weights.sha256" 2>/dev/null || true

vllm_start "$MODEL_DIR" "$POLICY"
trap 'vllm_stop' EXIT INT TERM
vllm_probe "$POLICY"

cat > "$OUT/provenance.json" <<PROV
{"policy":"$POLICY","group":"$GROUP","split":$SPLIT,
 "model_dir":"$MODEL_DIR","vlm_base":"http://localhost:$VLLM_PORT/v1",
 "vlm_model":"$POLICY","gpu_eval":"$GPU_EVAL","gpu_vllm":"$GPU_VLLM",
 "started":"$(date -Iseconds)"}
PROV

log "开始评测 $POLICY / $GROUP / split=${SPLIT}（单进程，GPU${GPU_EVAL}）"
cd "$SAGE_SRC"
NAVFORGE_RECORD_DIR="$OUT/records" \
NAVFORGE_RECORD_TAG="" \
NAVFORGE_CODE="$ROOT" \
NAVFORGE_VLM_BASE="http://localhost:$VLLM_PORT/v1" \
NAVFORGE_VLM_MODEL="$POLICY" \
CUDA_VISIBLE_DEVICES="$GPU_EVAL" \
    "$PY_EVAL" run_goatbench_evaluation.py -cf "$CFG" --split "$SPLIT" \
    2>&1 | tee "$RUN_DIR/logs/eval_${TAG}.log"

vllm_stop; trap - EXIT INT TERM

# ── 转 per-subtask JSONL ──
"$PY_EVAL" "$ROOT/tools/stage_a/reconstruct_subtasks.py" \
    --results "$OUT/results/${TAG}" \
    --out "$RUN_DIR/eval/${TAG}.jsonl" || log "⚠ reconstruct 失败，原始产物仍在 $OUT/results"

log "=== $POLICY / $GROUP / split=$SPLIT 完成 ==="
for f in "$OUT/records/episodes.jsonl" "$OUT/records/decisions.jsonl"; do
    [ -f "$f" ] && log "  $(basename "$f"): $(wc -l < "$f") 行" || log "  ⚠ 缺 $(basename "$f")"
done
log "  帧: $(find "$OUT/records/frames" -name '*.png' 2>/dev/null | wc -l) 张"
N014=$(grep -c "patch0014" "$RUN_DIR/logs/eval_${TAG}.log" 2>/dev/null || echo 0)
[ "$N014" -gt 0 ] && log "  ⚠ 补丁0014 兜底了 $N014 次缺失帧（可视化，不影响判分，但要记进回执）"
log "  盘: results $(du -sh "$OUT/results" 2>/dev/null | cut -f1) ｜ records $(du -sh "$OUT/records" 2>/dev/null | cut -f1)"
log "★ 多个 split 都跑完后： bin/pool_splits.sh ${GROUP}"
log "★ 回收可视化占的盘（records 不动）： DRY_RUN=1 bin/prune_results.sh ${GROUP}"
