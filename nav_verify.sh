#!/bin/bash
# =============================================================================
# nav_verify.sh — 导航验证（GOAT-Bench / A-EQA）+ 决策记录 + 失败包导出
# -----------------------------------------------------------------------------
# 让一个（裸/微调）VLM 在 SAGE 栈上跑一轮导航验证，产出与执行卡同一形式的产物：
#   · sage_records/  决策与 episode 结局 JSONL（记录器原始数据）
#   · *_goat_stats.json   四个数 + verdict
#   · *_attrib_pack_v2.json + *_attrib_frames_v2.tar.gz   可归因失败包
# 与具体执行卡解耦，可在控制台手动执行；模型路径可自定义。
#
# 用法：
#   ./nav_verify.sh <phase>            # phase 见下方 PHASES，默认 all
#   ./nav_verify.sh all --model /path/to/Qwen3-VL-2B-Instruct --tag c48
#   MODEL_PATH=/path/to/model ./nav_verify.sh all
#   ./nav_verify.sh --help
#
# PHASES（可单独跑也可 all 串起来）：
#   selfcheck     两工具 selftest（recorder 15/15、decisions 25/25）
#   patch         打 patches/0002 决策记录器（幂等）
#   placeholder   填三处占位符（const.py MODEL_NAME + 两个 yaml 的 HM3D 路径）
#   vllm          起 vLLM 服务（后台，等 /v1/models 就绪）
#   smoke         冒烟：1 场景，判 decisions_smoke.jsonl > 0
#   full          全量 GOAT（N 路并行）
#   aeqa          A-EQA（41 题，只出评测数）
#   stats         四个数 + verdict（gate 不过退出码 2）
#   export        导出失败包 + 打包归因帧
#   all           按序跑 selfcheck→patch→placeholder→vllm→smoke→full→aeqa→stats→export
#
# 关键环境事实（A100 落地实测，已写死为默认值）：
#   · 评测 env = sagenav（habitat-sim 0.2.5 + python 3.9），vLLM env = szxnzero
#   · vLLM --limit-mm-per-prompt 要 JSON：'{"image": 64}'
#   · GPU：vLLM 占 GPU0，评测用 GPU1..N
# =============================================================================
set -u

# ---------------------------- 可配置项（均可用 env 覆盖） --------------------
NAVFORGE="${NAVFORGE:-/workdir/szx/NavForge_TEST}"      # NavForge 仓库根
SAGE_ROOT="${SAGE_ROOT:-$NAVFORGE/SAGE}"                # SAGE 评测代码根
WORK="${WORK:-/workdir/szx/navforge_work}"              # 工作目录（落盘记录/日志）
HM3D="${HM3D:-/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2}"
MODEL_PATH="${MODEL_PATH:-/workdir/szx/LLM_data/Qwen3-VL-2B-Instruct}"  # ★ 模型路径自定义
SERVED_NAME="${SERVED_NAME:-qwen3vl2b}"                 # vLLM 服务名 = const.py MODEL_NAME
PORT="${PORT:-31512}"
PARALLEL="${PARALLEL:-3}"                               # 全量 GOAT 并行路数（vLLM 吞吐受限）
TAG="${TAG:-run}"                                       # 产物文件名前缀（每次跑给个唯一 tag，如 c48）
EVAL_ENV="${EVAL_ENV:-sagenav}"                         # 评测 conda env
VLLM_ENV="${VLLM_ENV:-szxnzero}"                        # vLLM conda env
CONDA_SH="${CONDA_SH:-/workdir/anaconda3/etc/profile.d/conda.sh}"

REC_DIR="$WORK/sage_records"                            # 全量 GOAT 记录
REC_DIR_SMOKE="$WORK/sage_records_smoke"
REC_DIR_AEQA="$WORK/sage_records_aeqa"
STATS_OUT="$WORK/${TAG}_goat_stats.json"
PACK_OUT="$WORK/${TAG}_attrib_pack_v2.json"
FRAMES_OUT="$WORK/${TAG}_attrib_frames_v2.tar.gz"

# -------------------------------- 工具函数 ---------------------------------
log()  { printf '\n\033[1;36m[%s]\033[0m %s\n' "$(date +%H:%M:%S)" "$*"; }
die()  { printf '\033[1;31m[FAIL]\033[0m %s\n' "$*" >&2; exit 1; }

# 在指定 conda env 里跑命令（前台）
run_in() {
  local env="$1"; shift
  # shellcheck disable=SC1090
  source "$CONDA_SH" || die "找不到 conda：$CONDA_SH"
  conda activate "$env" || die "conda env 不存在：$env"
  "$@"
}

usage() {
  sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

# -------------------------------- 各阶段 -----------------------------------
do_selfcheck() {
  log "PART 1.1 · 自检（不装依赖就该过）"
  cd "$NAVFORGE/code" || die "无 $NAVFORGE/code"
  run_in "$EVAL_ENV" python -m tools.stage_a.sage_recorder --selftest  || die "sage_recorder selftest 失败"
  run_in "$EVAL_ENV" python -m tools.stage_a.sage_decisions --selftest  || die "sage_decisions selftest 失败"
  log "自检通过"
}

do_patch() {
  log "PART 1.2 · 打决策记录器 patch 0002"
  cd "$NAVFORGE" || die "无 $NAVFORGE"
  if [ "$(grep -c '_nf_rec\.' SAGE/run_goatbench_evaluation.py)" = "5" ]; then
    log "patch 0002 已打（grep=5），跳过"
    return 0
  fi
  git apply --check patches/0002-sage-decision-recorder.patch || die "patch --check 失败"
  git apply patches/0002-sage-decision-recorder.patch             || die "patch apply 失败"
  [ "$(grep -c '_nf_rec\.' SAGE/run_goatbench_evaluation.py)" = "5" ] || die "grep -c 不是 5"
  log "patch 0002 已打，grep=5"
}

do_placeholder() {
  log "PART 1.3 · 填三处占位符"
  cd "$NAVFORGE" || die "无 $NAVFORGE"
  sed -i "s|^MODEL_NAME = .*|MODEL_NAME = \"$SERVED_NAME\"|"          SAGE/src/const.py
  sed -i "s|^openai_api_base = .*|openai_api_base = \"http://localhost:$PORT/v1\"|" SAGE/src/const.py
  sed -i "s|^scene_data_path:.*|scene_data_path: \"$HM3D\"|"          SAGE/cfg/eval_goatbench.yaml
  sed -i "s|^scene_data_path:.*|scene_data_path: \"$HM3D\"|"          SAGE/cfg/eval_aeqa.yaml
  log "已填：MODEL_NAME=$SERVED_NAME · api_base=localhost:$PORT · HM3D=$HM3D"
  grep -nE '^(MODEL_NAME|openai_api_base)' SAGE/src/const.py
  grep -n 'scene_data_path' SAGE/cfg/eval_goatbench.yaml SAGE/cfg/eval_aeqa.yaml
}

do_vllm() {
  log "PART 1.4 · 起 vLLM（env=$VLLM_ENV，模型=$MODEL_PATH，服务名=$SERVED_NAME，端口=$PORT）"
  if curl -sf "localhost:$PORT/v1/models" >/dev/null 2>&1; then
    log "端口 $PORT 已有服务，跳过启动"
    return 0
  fi
  # shellcheck disable=SC1090
  source "$CONDA_SH" || die "找不到 conda"
  conda activate "$VLLM_ENV" || die "conda env 不存在：$VLLM_ENV"
  nohup python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" \
      --port "$PORT" --limit-mm-per-prompt '{"image": 64}' --max-model-len 32768 \
      > "$WORK/vllm.log" 2>&1 &
  echo $! > "$WORK/vllm.pid"
  log "vLLM pid=$(cat "$WORK/vllm.pid")，等就绪…"
  for _ in $(seq 1 120); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null 2>&1 && { log "vLLM 就绪"; return 0; }
    sleep 5
  done
  die "vLLM 超时未就绪，见 $WORK/vllm.log"
}

do_smoke() {
  log "PART 2 · 冒烟（1 场景 ≈ 1/36）"
  cd "$SAGE_ROOT" || die "无 $SAGE_ROOT"
  mkdir -p "$REC_DIR_SMOKE"
  run_in "$EVAL_ENV" env HF_HUB_OFFLINE=1 \
    NAVFORGE_RECORD_DIR="$REC_DIR_SMOKE" NAVFORGE_RECORD_TAG=smoke \
    python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml \
      --start_ratio 0.0 --end_ratio 0.028 --split 1
  local n; n=$(wc -l < "$REC_DIR_SMOKE/decisions_smoke.jsonl" 2>/dev/null || echo 0)
  [ "$n" -gt 0 ] || die "冒烟不过：decisions_smoke.jsonl 为 0 行 → 查 NAVFORGE_RECORD_DIR / patch"
  log "冒烟通过，decisions_smoke.jsonl = $n 行"
}

do_full() {
  log "PART 3 · 全量 GOAT（N=$PARALLEL 路并行，vLLM 占 GPU0，评测用 GPU1..N）"
  cd "$SAGE_ROOT" || die "无 $SAGE_ROOT"
  # shellcheck disable=SC1090
  source "$CONDA_SH" || die "找不到 conda"
  conda activate "$EVAL_ENV" || die "conda env 不存在：$EVAL_ENV"
  rm -rf results/exp_eval_goatbench
  mkdir -p results "$REC_DIR"
  local pids=()
  for i in $(seq 0 $((PARALLEL-1))); do
    local s e
    s=$(python -c "print($i/$PARALLEL)"); e=$(python -c "print(($i+1)/$PARALLEL)")
    CUDA_VISIBLE_DEVICES=$((i+1)) HF_HUB_OFFLINE=1 \
      NAVFORGE_RECORD_DIR="$REC_DIR" NAVFORGE_RECORD_TAG="goat_r0_$i" \
      nohup python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml \
        --start_ratio "$s" --end_ratio "$e" --split 1 \
        > "$WORK/goat_$i.log" 2>&1 &
    pids+=($!)
    log "启动 GOAT 切片 $i（pid=${pids[$i]}，GPU $((i+1))，$s–$e）"
  done
  for i in $(seq 0 $((PARALLEL-1))); do wait "${pids[$i]}"; log "GOAT 切片 $i 完成"; done
  log "全量 GOAT 完成"
}

do_aeqa() {
  log "PART 4 · A-EQA（41 题，只出评测数，不进归因）"
  cd "$SAGE_ROOT" || die "无 $SAGE_ROOT"
  rm -rf results/exp_eval_aeqa
  mkdir -p "$REC_DIR_AEQA"
  run_in "$EVAL_ENV" env CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 \
    NAVFORGE_RECORD_DIR="$REC_DIR_AEQA" NAVFORGE_RECORD_TAG=aeqa_r0 \
    python run_aeqa_evaluation.py -cf cfg/eval_aeqa.yaml > "$WORK/aeqa.log" 2>&1
  log "A-EQA 完成（见 $WORK/aeqa.log）"
}

do_stats() {
  log "PART 5 · 四个数 + verdict"
  cd "$NAVFORGE/code" || die "无 $NAVFORGE/code"
  run_in "$EVAL_ENV" python -m tools.stage_a.sage_decisions stats \
    --records "$REC_DIR" --out "$STATS_OUT"
  local rc=$?
  log "stats → $STATS_OUT（exit=$rc，2=gate 不过）"
  [ -f "$STATS_OUT" ] && python -c "import json;d=json.load(open('$STATS_OUT'));print('verdict =',d.get('verdict'),'| parse_ok',d.get('parse_ok_rate'),'| abort',d.get('abort_rate'),'| multi_cand',d.get('multi_cand_rate'),'| n_regret_pos',d.get('n_regret_pos'))"
  return $rc
}

do_export() {
  log "PART 6 · 导出失败包 + 打包归因帧（--per-subtask-cap 5）"
  cd "$NAVFORGE/code" || die "无 $NAVFORGE/code"
  run_in "$EVAL_ENV" python -m tools.stage_a.sage_decisions export \
    --records "$REC_DIR" --frames-root "$SAGE_ROOT/results/exp_eval_goatbench" \
    --out "$PACK_OUT" --top 200 --per-subtask-cap 5 || die "export 失败"
  # 打包帧（纯 stdlib，用当前 python 即可）
  python - "$PACK_OUT" "$FRAMES_OUT" <<'PY'
import json, os, tarfile, sys
pack = json.load(open(sys.argv[1]))
paths = {im["path"] for it in pack["items"] for im in it["candidate_images"]
         if im["path"] and os.path.isfile(im["path"])}
missing = sum(1 for p in paths if not os.path.isfile(p))
with tarfile.open(sys.argv[2], "w:gz") as t:
    for p in sorted(paths):
        t.add(p, arcname=os.path.relpath(p, pack["frames_root"]))
print(f"打包 {len(paths)} 张帧，缺失 {missing} → {sys.argv[2]}")
PY
  log "导出完成：$PACK_OUT + $FRAMES_OUT"
  shasum -a 256 "$PACK_OUT" "$FRAMES_OUT" 2>/dev/null
}

# --------------------------------- 调度 ------------------------------------
declare -a PHASES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)      MODEL_PATH="$2"; shift 2;;
    --model-path) MODEL_PATH="$2"; shift 2;;
    --work)       WORK="$2"; shift 2;;
    --hm3d)       HM3D="$2"; shift 2;;
    --parallel)   PARALLEL="$2"; shift 2;;
    --served-name)SERVED_NAME="$2"; shift 2;;
    --port)       PORT="$2"; shift 2;;
    --tag)        TAG="$2"; shift 2;;
    -h|--help)    usage;;
    *)            PHASES+=("$1"); shift;;
  esac
done

# 重新计算依赖 TAG/WORK 的派生路径（处理 --tag/--work 覆盖）
STATS_OUT="$WORK/${TAG}_goat_stats.json"
PACK_OUT="$WORK/${TAG}_attrib_pack_v2.json"
FRAMES_OUT="$WORK/${TAG}_attrib_frames_v2.tar.gz"

[ ${#PHASES[@]} -eq 0 ] && PHASES=(all)
[ "${PHASES[0]}" = "all" ] && PHASES=(selfcheck patch placeholder vllm smoke full aeqa stats export)

log "NavForge=$NAVFORGE | SAGE=$SAGE_ROOT | WORK=$WORK | model=$MODEL_PATH | N=$PARALLEL"
mkdir -p "$WORK"

for ph in "${PHASES[@]}"; do
  case "$ph" in
    selfcheck)   do_selfcheck;;
    patch)       do_patch;;
    placeholder) do_placeholder;;
    vllm)        do_vllm;;
    smoke)       do_smoke;;
    full)        do_full;;
    aeqa)        do_aeqa;;
    stats)       do_stats;;
    export)      do_export;;
    *) die "未知阶段：$ph（见 --help）";;
  esac
done

log "完成。回执需人工（PART 7）：$STATS_OUT 四数、SR/SPL、outcome_hist 等见各记录与日志。"
