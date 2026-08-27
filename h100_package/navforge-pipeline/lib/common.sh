#!/bin/bash
# navforge-pipeline 公共函数
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT

log()  { echo "[$(date '+%H:%M:%S')] $*" >&2; }
die()  { echo "[$(date '+%H:%M:%S')] ❌ $*" >&2; exit 1; }

load_setup() {
    [ -f "$ROOT/setup.env" ] || die "缺 setup.env（从 setup.env.example 复制）"

    # ★ 2026-08-22：让命令行传进来的**卡与端口**盖过 setup.env。
    #   原来是 `set -a; . setup.env; set +a` —— setup.env 里写的是裸赋值
    #   `GPU_EVAL=1` / `VLLM_PORT=31512`，会把你 `GPU_EVAL=3 bin/eval.sh ...`
    #   传进来的值**覆盖掉**。并行评测要给每条泳道一套独立的卡和端口，
    #   端口撞了 `vllm_start` 会 kill 掉对方的 vLLM（README 记过的那次事故）。
    #   只放开这四个「本机资源」变量；SAGE_SRC / HM3D_DIR / BASE_MODEL /
    #   PY_* 仍以 setup.env 为准 —— 那些是环境事实，不该按次覆盖。
    local _o_ge="${GPU_EVAL:-}" _o_gv="${GPU_VLLM:-}" _o_gt="${GPU_TRAIN:-}" _o_vp="${VLLM_PORT:-}"
    set -a; . "$ROOT/setup.env"; set +a
    # ⚠ 写成 if 而不是 `[ ] && x=y`：后者在 set -e 下若恰好是函数最后一句
    #   会让整个 load_setup 返回 1（实测过）。写 if 就跟位置无关了。
    if [ -n "$_o_ge" ]; then GPU_EVAL="$_o_ge"; fi
    if [ -n "$_o_gv" ]; then GPU_VLLM="$_o_gv"; fi
    if [ -n "$_o_gt" ]; then GPU_TRAIN="$_o_gt"; fi
    if [ -n "$_o_vp" ]; then VLLM_PORT="$_o_vp"; fi
    export GPU_EVAL GPU_VLLM GPU_TRAIN VLLM_PORT
    for v in SAGE_SRC HM3D_DIR BASE_MODEL PY_EVAL PY_TRAIN; do
        [ -n "${!v:-}" ] || die "setup.env 缺 $v"
        [ -e "${!v}" ]   || die "$v 指向的路径不存在: ${!v}"
    done
    : "${GPU_EVAL:=1}" "${GPU_VLLM:=0}" "${GPU_TRAIN:=2,3}" "${VLLM_PORT:=31512}"
    [ "$GPU_EVAL" != "$GPU_VLLM" ] || die "GPU_EVAL 和 GPU_VLLM 不能是同一张卡"

    RUN="${RUN:-r1b}"
    RUN_DIR="$ROOT/runs/$RUN"
    mkdir -p "$RUN_DIR"/{logs,eval,attrib,ckpt}
    export RUN RUN_DIR
    # habitat 在 A100 上的已知修正
    unset __EGL_VENDOR_LIBRARY_DIRS || true
    export HF_HUB_OFFLINE=1
    export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
    export PYTHONUNBUFFERED=1
}

# ── vLLM：只管自己起的那个进程，绝不 pkill 全机 ────────────────
VLLM_PIDFILE=""

vllm_start() {
    local model_dir="$1" name="$2"
    VLLM_PIDFILE="$RUN_DIR/logs/vllm_${name}.pid"

    # 只清占着本端口的进程，不误伤别人
    if command -v lsof >/dev/null; then
        local stale; stale="$(lsof -ti tcp:"$VLLM_PORT" 2>/dev/null || true)"
        [ -n "$stale" ] && { log "清掉占用 $VLLM_PORT 的进程: $stale"; kill $stale 2>/dev/null || true; sleep 5; }
    fi

    log "起 vLLM: $name (GPU$GPU_VLLM, port $VLLM_PORT)"
    # ★ 2026-08-22：必须 `env -u VLLM_PORT`。
    #   我们这个变量名跟 **vLLM 自己的环境变量重名**：vLLM 读 $VLLM_PORT 当作
    #   它内部 zmq/engine-core 通信端口的**起始值**，于是 EngineCore 会去抢
    #   API server 正在监听的那个端口，日志里就是那句
    #       "Port 31513 is already in use, trying port 31514"
    #   串行时它自动 +1 就绕过去了；两条泳道端口只差 1 时，
    #   一条的 engine core 会抢走另一条 API server 要用的端口 ⇒ 起不来。
    #   ⇒ 端口只经 `--port` 显式传，不让 vLLM 从环境里读。
    CUDA_VISIBLE_DEVICES="$GPU_VLLM" nohup env -u VLLM_PORT "$PY_TRAIN" \
        -m vllm.entrypoints.openai.api_server \
        --model "$model_dir" --served-model-name "$name" \
        --port "$VLLM_PORT" --gpu-memory-utilization 0.85 \
        --limit-mm-per-prompt '{"image": 64}' --max-model-len 32768 \
        > "$RUN_DIR/logs/vllm_${name}.log" 2>&1 &
    echo $! > "$VLLM_PIDFILE"

    local pid; pid="$(cat "$VLLM_PIDFILE")"
    for _ in $(seq 1 60); do
        sleep 10
        curl -s --connect-timeout 2 "http://localhost:$VLLM_PORT/v1/models" 2>/dev/null \
            | grep -q "$name" && { log "✅ vLLM $name 就绪"; return 0; }
        kill -0 "$pid" 2>/dev/null || {
            tail -30 "$RUN_DIR/logs/vllm_${name}.log" >&2
            die "vLLM 进程已退出，见 logs/vllm_${name}.log"; }
    done
    die "vLLM $name 启动超时（10 分钟）"
}

vllm_stop() {
    [ -n "${VLLM_PIDFILE:-}" ] && [ -f "$VLLM_PIDFILE" ] || return 0
    local pid; pid="$(cat "$VLLM_PIDFILE")"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$VLLM_PIDFILE"
    log "vLLM 已停"
}

# 多图探针：GOAT 的 prompt 一次带十几张图，某些 vLLM 版本默认 image=1 会静默截断
vllm_probe() {
    local name="$1"
    "$PY_EVAL" - "$name" "$VLLM_PORT" <<'PY'
import base64, io, sys
from openai import OpenAI
from PIL import Image
name, port = sys.argv[1], sys.argv[2]
b = io.BytesIO(); Image.new("RGB", (64, 64), (128, 128, 128)).save(b, "PNG")
u = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
c = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{port}/v1")
r = c.chat.completions.create(model=name, temperature=0, max_tokens=16,
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "How many images?"},
        *({"type": "image_url", "image_url": {"url": u}} for _ in range(4))]}])
print("  多图探针 OK:", (r.choices[0].message.content or "")[:40])
PY
}
