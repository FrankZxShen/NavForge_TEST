#!/bin/bash
# doctor.sh — 开跑前自检。不改任何东西，只查。
. "$(dirname "$0")/../lib/common.sh"
load_setup
FAIL=0
ok(){ echo "  ✅ $*"; }; bad(){ echo "  ❌ $*"; FAIL=1; }; warn(){ echo "  ⚠  $*"; }

echo "── 路径 ──"
for v in SAGE_SRC HM3D_DIR BASE_MODEL PY_EVAL PY_TRAIN; do
    [ -e "${!v}" ] && ok "$v = ${!v}" || bad "$v 不存在: ${!v}"
done
ok "产物目录 = $RUN_DIR （仓库内）"

echo "── 残留进程（EGL 报错的头号原因）──"
n=$(pgrep -fc "run_goatbench_evaluation" 2>/dev/null || echo 0)
[ "$n" -eq 0 ] && ok "无评测残留" || bad "还有 $n 个评测进程在跑，先 pkill -9 -f run_goatbench_evaluation"
n=$(pgrep -fc "vllm.entrypoints" 2>/dev/null || echo 0)
[ "$n" -eq 0 ] && ok "无 vLLM 残留" || warn "有 $n 个 vLLM 在跑（若非本轮的，先杀掉）"

echo "── GPU ──"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'
[ "$GPU_EVAL" != "$GPU_VLLM" ] && ok "GPU_EVAL=$GPU_EVAL, GPU_VLLM=$GPU_VLLM 不冲突" || bad "两者不能同卡"

echo "── SAGE 侧必须成立的三件事 ──"
grep -q "NAVFORGE_VLM_MODEL" "$SAGE_SRC/src/const.py" \
    && ok "const.py 读 NAVFORGE_VLM_MODEL" \
    || bad "const.py 没走环境变量 —— 会去请求硬编码的模型名（404 风暴的根因）"
grep -q "^save_visualization: *true" "$SAGE_SRC/cfg/eval_goatbench.yaml" \
    && ok "SAGE 模板 save_visualization=true" \
    || bad "模板不是 true —— 设 false 会让 SAGE rm -r 掉决策帧和 image_goal.png"
grep -rq "feature" "$ROOT/tools/stage_a/sage_recorder.py" \
    && ok "sage_recorder 存在" || warn "检查 sage_recorder"

echo "── 数据 ──"
for g in discovery heldout; do
    d="$SAGE_SRC/data/goat_bench_val_split/$g/content"
    [ -d "$d" ] && ok "$g: $(ls "$d" | wc -l) 个场景" || bad "缺 $d"
done
[ -f "$ROOT/eval_split.json" ] && ok "eval_split.json 在仓库内" || bad "缺 eval_split.json"

echo "── 工具自测 ──"
for t in eval_compare sage_decisions sage_recorder; do
    r=$("$PY_EVAL" -m tools.stage_a.$t --selftest 2>&1 | tail -1)
    case "$r" in *selftest*) ok "$t: $r" ;; *) bad "$t: $r" ;; esac
done

echo
[ $FAIL -eq 0 ] && echo "✅ 自检通过，可以开跑" || { echo "❌ 有 ${FAIL} 类问题，修完再跑"; exit 1; }
