#!/bin/bash
# ─────────────────────────────────────────────────────────────
# eval_aeqa.sh — 一键跑零样本 A-EQA 评测
#   用法: RUN=r2c bin/eval_aeqa.sh <pi0|piD|piR> [41|184]
#
#   RUN=r2c nohup bin/eval_aeqa.sh piD 41 > runs/r2c/logs/eval_piD_aeqa41.log 2>&1 &
#
#   ⚠ RUN 必须显式给：common.sh 的默认值是 r1b，不给就会去 runs/r1b/ 找权重。
#
# ★ 不改 SAGE 一个字节，不打任何补丁。
#   - 解码已经是 greedy（src/eval_utils_gpt_aeqa.py:55 就是 temperature=0.0）
#   - 判分不走 SAGE 的 run_aeqa_llm_match_evaluation.py（它的 api_key/base_url/model
#     硬编码成字面量 "xxx"，原样跑不起来），改用 tools/stage_a/aeqa_llm_match.py，
#     读 SAGE 自己的产物、用 SAGE 自己的公式。
#
# 环境变量（判分需要；不设就只跑导航，最后打印补跑命令）：
#   NAVFORGE_JUDGE_BASE / NAVFORGE_JUDGE_API_KEY / NAVFORGE_JUDGE_MODEL
#
# 输出 $RUN_DIR/eval_aeqa/<policy>_<variant>/
#   results/<policy>_aeqa_<variant>/   SAGE 原生产物（success_list.pkl / gpt_answer.json …）
#   llm_match_results.json             判分结果
#   summary.json                       汇总（含 64 图删失计数，见下）
# ─────────────────────────────────────────────────────────────
set -euo pipefail
. "$(dirname "$0")/../lib/common.sh"
load_setup

POLICY="${1:?用法: RUN=r2c bin/eval_aeqa.sh <pi0|piD|piR> [41|184]}"
VARIANT="${2:-41}"
case "$VARIANT" in 41|184) ;; *) die "未知题目子集: ${VARIANT}（只支持 41 / 184）" ;; esac

# ★ 解析 checkpoint（2026-08-21 改）。两种布局都认：
#   ① r1b：ckpt/piD 本身是指向 .../actor/huggingface 的软链
#   ② r2 ：ckpt/piD/ 是真目录，里面有 global_step_*/actor/huggingface
#          —— 这一层还放着 experiment_log.jsonl（有效步数的证据），不能被软链覆盖，
#             所以由这里自动挑**名义步最大**的那个 checkpoint。
resolve_ckpt() {
    local base="$1"
    [ -e "$base" ] || die "权重不存在: $base"
    # ⚠ `ls a b` 只要有一个不存在就返回非零 —— 即使另一个列出来了。
    #    所以两种权重文件必须分开判，不能写在同一条 ls 里。
    _hasw() {
        ls "$1"/*.safetensors      >/dev/null 2>&1 && return 0
        ls "$1"/pytorch_model*.bin >/dev/null 2>&1 && return 0
        return 1
    }
    # ① 直接就是模型目录
    if _hasw "$base"; then
        echo "$base"; return
    fi
    # ② 找 global_step_N 里步数最大、且**确实有权重**的那个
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

# CKPT=<路径> 可直接指定权重目录，绕过上面的自动解析
if [ -n "${CKPT:-}" ]; then
    MODEL_DIR="$CKPT"
else
    case "$POLICY" in
        pi0) MODEL_DIR="$BASE_MODEL" ;;
        piD) MODEL_DIR="$(resolve_ckpt "$RUN_DIR/ckpt/piD")" ;;
        piR) MODEL_DIR="$(resolve_ckpt "$RUN_DIR/ckpt/piR")" ;;
        *)   die "未知策略: $POLICY" ;;
    esac
fi
[ -d "$MODEL_DIR" ] || die "权重目录不存在: $MODEL_DIR"
log "RUN=$RUN  权重: $MODEL_DIR"


Q_JSON="$SAGE_SRC/data/aeqa_questions-${VARIANT}.json"
[ -f "$Q_JSON" ] || die "缺 $Q_JSON —— AEQA 题目文件本机没有。先确认它的来源，脚本不猜下载地址"

OUT="$RUN_DIR/eval_aeqa/${POLICY}_${VARIANT}"
mkdir -p "$OUT/results"

# ── 0. 预检：AEQA 按 scene_id<800 走 HM3D train/，GOAT 从来只用 val/ ──
#    scene_aeqa.py:100 是 assert，缺场景会直接崩，别等跑到一半才发现
log "预检 HM3D 场景可用性（AEQA 需要 train/ 和 val/ 两个 split）"
"$PY_EVAL" - "$Q_JSON" "$HM3D_DIR" <<'PY' || die "场景预检未通过，见上面的缺失清单"
import json, os, sys
q_json, hm3d = sys.argv[1], sys.argv[2]
scenes = {q["episode_history"] for q in json.load(open(q_json))}
missing, by_split, unparsable = [], {"train": 0, "val": 0}, []
for sid in sorted(scenes):
    # scene_aeqa.py:78 用的就是这个式子；这里解析不了，SAGE 那边同样会崩
    try:
        split = "train" if int(sid.split("-")[0]) < 800 else "val"
    except (ValueError, IndexError):
        unparsable.append(sid)
        continue
    by_split[split] += 1
    stem = sid.split("-")[1]
    for suffix in (".basis.glb", ".basis.navmesh"):
        p = os.path.join(hm3d, split, sid, stem + suffix)
        if not os.path.exists(p):
            missing.append(p)
print(f"  题目涉及 {len(scenes)} 个场景：train {by_split['train']} / val {by_split['val']}")
if unparsable:
    print(f"  ❌ {len(unparsable)} 个 scene_id 解析不出 split（scene_aeqa.py:78 会同样崩）：{unparsable[:5]}")
    sys.exit(1)
if missing:
    print(f"  ❌ 缺 {len(missing)} 个必需文件（scene_aeqa.py 会 assert 崩掉），前 10 条：")
    for p in missing[:10]:
        print("    ", p)
    sys.exit(1)
print("  ✅ 场景文件齐全")
PY

# ── 1. cfg：从 SAGE 模板改 5 处，写进本仓库，不碰 SAGE 目录 ──
#
# ★ save_visualization 默认改成 false，与本机既有的 eval_aeqa_{41,184}_train.yaml 一致。
#   这与 GOAT 侧「必须保持 true」的教训**不冲突**，因为两边 rm 的不是一个东西：
#     GOAT：save_visualization=false 会让 SAGE rm 掉自己后面还要用的文件（栽过两次）
#     AEQA：run_aeqa_evaluation.py:368 rm 的是 episode_dir = output_dir/<question_id>，
#           里面只有逐步图；success_list.pkl / gpt_answer.json 在上一层，不受影响
#           （logger_aeqa.py:330 与 aggregate_results 已核对）
#   代价：true 时逐题保留 ~200-400 张 1280×1280 PNG，41 题约 16-33 GB、184 题约 74-147 GB。
#   要留图做可视化：AEQA_SAVE_VIZ=1 bin/eval_aeqa.sh ...
AEQA_SAVE_VIZ="${AEQA_SAVE_VIZ:-0}"
if [ "$AEQA_SAVE_VIZ" = "1" ]; then _viz=true; else _viz=false; fi

CFG="$OUT/eval_aeqa.yaml"
sed -e "s#^exp_name:.*#exp_name: \"${POLICY}_aeqa_${VARIANT}\"#" \
    -e "s#^output_parent_dir:.*#output_parent_dir: \"$OUT/results\"#" \
    -e "s#^scene_data_path:.*#scene_data_path: \"$HM3D_DIR\"#" \
    -e "s#^questions_list_path:.*#questions_list_path: '$Q_JSON'#" \
    -e "s#^save_visualization:.*#save_visualization: ${_viz}#" \
    "$SAGE_SRC/cfg/eval_aeqa.yaml" > "$CFG"

for k in exp_name output_parent_dir scene_data_path questions_list_path save_visualization; do
    grep -q "^$k:" "$CFG" || die "cfg 缺 ${k}（SAGE 模板变了？）"
done
log "cfg: $CFG  (save_visualization=${_viz})"

# ── 1.5 断点续跑保护 ──
# Logger.__init__ 会从 output_dir 读回上次的 success/fail 列表接着跑，并且带 5 条 assert
# （logger_aeqa.py:123-137）。上次跑崩留下的半截产物如果彼此对不上，这些 assert 会在
# **加载完 YOLO/SAM/CLIP、起完 vLLM 之后**才炸，白等一轮。所以先在这里核一遍。
RESULT_DIR="$OUT/results/${POLICY}_aeqa_${VARIANT}"
if [ -d "$RESULT_DIR" ] && ls "$RESULT_DIR"/*.pkl >/dev/null 2>&1; then
    if [ "${FORCE_RERUN:-0}" = "1" ]; then
        bak="$RESULT_DIR.$(date +%Y%m%d_%H%M%S).$$.bak"   # 带 PID：同一秒内两次归档不会互相套娃
        mv "$RESULT_DIR" "$bak"
        log "FORCE_RERUN=1 ⇒ 旧产物已归档到 $(basename "$bak")"
    elif "$PY_EVAL" - "$RESULT_DIR" <<'PY'
import os, sys, json, pickle
d = sys.argv[1]
def pkl(n):
    p = os.path.join(d, n)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else []
def js(n):
    p = os.path.join(d, n)
    return json.load(open(p)) if os.path.exists(p) else []
t = "0.0_1.0"
ns, nf = len(pkl(f"success_list_{t}.pkl")), len(pkl(f"fail_list_{t}.pkl"))
ok = (ns == len(pkl(f"path_length_list_{t}.pkl"))
      and ns == len(js(f"gpt_answer_{t}.json"))
      and ns + nf == len(js(f"n_filtered_snapshots_{t}.json"))
      and ns + nf == len(js(f"n_total_snapshots_{t}.json"))
      and ns + nf == len(js(f"n_total_frames_{t}.json")))
print(f"  上次进度：{ns} 成功 / {nf} 失败，一致性 {'OK' if ok else '不一致'}")
sys.exit(0 if ok else 1)
PY
    then
        log "  ⇒ 续跑（已完成的题会跳过）。要从头重跑：FORCE_RERUN=1"
    else
        bak="$RESULT_DIR.$(date +%Y%m%d_%H%M%S).$$.bak"   # 带 PID：同一秒内两次归档不会互相套娃
        mv "$RESULT_DIR" "$bak"
        log "  ⇒ 半截产物不一致（会触发 Logger 的 assert），已归档到 $(basename "$bak")，从头跑"
    fi
fi

find "$MODEL_DIR" \( -name '*.safetensors' -o -name '*.bin' \) -exec sha256sum {} \; \
    > "$OUT/weights.sha256" 2>/dev/null || true

# ── 2. 起 vLLM，跑导航+回答 ──
vllm_start "$MODEL_DIR" "$POLICY"
trap 'vllm_stop' EXIT INT TERM
vllm_probe "$POLICY"

cat > "$OUT/provenance.json" <<PROV
{"policy":"$POLICY","variant":"$VARIANT","run":"$RUN","model_dir":"$MODEL_DIR",
 "questions_list_path":"$Q_JSON","vlm_base":"http://localhost:$VLLM_PORT/v1",
 "vlm_model":"$POLICY","gpu_eval":"$GPU_EVAL","gpu_vllm":"$GPU_VLLM",
 "sage_patched":false,"vllm_image_limit":64,"started":"$(date -Iseconds)"}
PROV

EVAL_LOG="$RUN_DIR/logs/eval_aeqa_${POLICY}_${VARIANT}.log"
log "开始 AEQA 评测 $POLICY / variant=${VARIANT}（单进程，GPU${GPU_EVAL}）"
cd "$SAGE_SRC"
NAVFORGE_VLM_BASE="http://localhost:$VLLM_PORT/v1" \
NAVFORGE_VLM_MODEL="$POLICY" \
CUDA_VISIBLE_DEVICES="$GPU_EVAL" \
    "$PY_EVAL" run_aeqa_evaluation.py -cf "$CFG" 2>&1 | tee "$EVAL_LOG"

vllm_stop; trap - EXIT INT TERM

RESULT_DIR="$OUT/results/${POLICY}_aeqa_${VARIANT}"
[ -d "$RESULT_DIR" ] || die "没找到结果目录 ${RESULT_DIR}，看 $EVAL_LOG"

# ── 3. LLM-match 判分 ──
SCORER="$ROOT/tools/stage_a/aeqa_llm_match.py"
if [ -n "${NAVFORGE_JUDGE_BASE:-}" ]; then
    log "判分（judge=${NAVFORGE_JUDGE_MODEL:-未设} @ ${NAVFORGE_JUDGE_BASE}）"
    "$PY_EVAL" "$SCORER" --exp_dir "$RESULT_DIR" --questions "$Q_JSON" \
        2>&1 | tee "$RUN_DIR/logs/aeqa_llm_match_${POLICY}_${VARIANT}.log"
else
    log "⚠ 未设 NAVFORGE_JUDGE_BASE，跳过判分。导航产物已在 $RESULT_DIR"
    log "  补跑： NAVFORGE_JUDGE_BASE=... NAVFORGE_JUDGE_API_KEY=... NAVFORGE_JUDGE_MODEL=... \\"
    log "         \"$PY_EVAL\" \"$SCORER\" --exp_dir \"$RESULT_DIR\" --questions \"$Q_JSON\""
fi

# ── 4. 汇总（含 64 图删失计数）──
"$PY_EVAL" - "$RESULT_DIR" "$OUT" "$Q_JSON" "$EVAL_LOG" <<'PY'
import json, pickle, os, re, sys
result_dir, out_dir, q_json, eval_log = sys.argv[1:5]

def load_pkl(*names):
    for n in names:
        p = os.path.join(result_dir, n)
        if os.path.exists(p):
            return pickle.load(open(p, "rb"))
    return []

success = load_pkl("success_list.pkl", "success_list_0.0_1.0.pkl")
fail = load_pkl("fail_list.pkl", "fail_list_0.0_1.0.pkl")
n_q = len(json.load(open(q_json)))
attempted = len(success) + len(fail)

# ★ 64 图上限的删失（见 memory: navforge-vllm-64-image-censoring）。
#   AEQA 的 call_openai_api 把这个异常吞掉重试 5 次后返回 None，
#   episode 就静默变成一个普通 fail —— 在 fail_list 里跟真正的导航失败无法区分，
#   只能从日志里数。
log_text = open(eval_log, errors="replace").read() if os.path.exists(eval_log) else ""
n_img_limit = len(re.findall(r"At most \d+ image", log_text))
n_vlm_none = len(re.findall(r"query_vlm_for_response failed", log_text))

summary = {
    "n_questions_total": n_q,
    "n_attempted": attempted,
    "n_arrived_at_target": len(success),
    "n_failed": len(fail),
    # 注意：这是"走到目标"的比例，不是答对的比例
    "target_arrival_rate": (len(success) / attempted) if attempted else None,
    "censoring": {
        "n_image_limit_errors": n_img_limit,
        "n_episodes_vlm_returned_none": n_vlm_none,
        "note": ("64 图上限触发的 episode 会静默计入 fail_list，与真实导航失败不可区分。"
                 "n_episodes_vlm_returned_none > 0 时，SR 与失败组成都被删失污染，"
                 "报数前必须写明口径。"),
    },
}
p = os.path.join(result_dir, "llm_match_results.json")
if os.path.exists(p):
    summary["llm_match_overall"] = json.load(open(p))["overall"]

json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2, ensure_ascii=False))
if n_vlm_none:
    print(f"\n⚠ {n_vlm_none} 个 episode 因 VLM 返回 None 提前中止"
          f"（其中 {n_img_limit} 次命中图片数上限）—— 见 censoring 字段")
PY

log "=== $POLICY / AEQA-$VARIANT 完成 → $OUT/summary.json ==="
