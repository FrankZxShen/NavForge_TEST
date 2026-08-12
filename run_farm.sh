#!/usr/bin/env bash
# NavForge · mac 场景农场 —— 一条命令后台跑一晚，结束出一个可直接上传的 tar
#
#   ./run_farm.sh              后台启动（推荐）
#   ./run_farm.sh fg           前台跑，看得见输出
#   ./run_farm.sh status       看进度
#   ./run_farm.sh tail         跟日志
#   ./run_farm.sh package      只重新打包（生成已完成时用）
#   ./run_farm.sh stop         停掉后台任务
#
# 中断了直接再敲一次 ./run_farm.sh —— 已生成的会跳过，接着跑。

set -uo pipefail            # 故意不加 -e：单栋失败不能让整个农场退出

# ---- 路径（按需改这三行）------------------------------------------------
NAVFORGE="${NAVFORGE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORK="${WORK:-$HOME/navforge_work}"
CONDA_ENV="${CONDA_ENV:-holodeck-mac}"
# -------------------------------------------------------------------------

CONFIG="$WORK/farm_config.json"
PIDFILE="$WORK/farm.pid"
OUT="$WORK/farm.out"
CMD="${1:-bg}"

mkdir -p "$WORK"

activate() {
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate "$CONDA_ENV" 2>/dev/null || {
    echo "!! conda 环境 $CONDA_ENV 激活失败，用当前 python 继续" >&2; }
  export NAVFORGE WORK
  cd "$NAVFORGE/code" || { echo "!! 找不到 $NAVFORGE/code"; exit 1; }
}

preflight() {
  echo "== 开跑前自检 =="
  local bad=0
  python -m tools.stage_a.recipe_farm --selftest >/dev/null 2>&1 \
    && echo "  [OK]   recipe_farm 自测" || { echo "  [FAIL] recipe_farm 自测"; bad=1; }
  python -m tools.stage_a.scene_pack  --selftest >/dev/null 2>&1 \
    && echo "  [OK]   scene_pack 自测"  || { echo "  [FAIL] scene_pack 自测";  bad=1; }
  [ -f "$HOME/.navforge/credentials" ] \
    && echo "  [OK]   凭据在 ~/.navforge/credentials" \
    || { echo "  [FAIL] 缺 ~/.navforge/credentials"; bad=1; }

  # ★ 权重离线自检：第一次跑批 27 次失败里 21 次是 HF 联网校验 SSL 挂掉
  python -c "
import sys; sys.path.insert(0,'.')
from tools.stage_a.recipe_farm import check_weights
ok,_ = check_weights('.')
sys.exit(0 if ok else 1)" >/dev/null 2>&1 \
    && echo "  [OK]   CLIP / SBERT 权重可离线加载" \
    || { echo "  [FAIL] 权重离线加载失败 —— 见下方 ModelScope 兜底"; bad=1; }

  # 配置不存在就生成一份默认的
  [ -f "$CONFIG" ] || python -m tools.stage_a.recipe_farm init --config "$CONFIG" \
      --work "$WORK" --repo "$NAVFORGE" >/dev/null

  python - "$CONFIG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
for key in ("asset_root", "holodeck_repo", "corpus"):
    p = cfg[key]
    print("  [%s] %-14s %s" % ("OK  " if os.path.exists(p) else "FAIL", key, p))
found = [p for p in cfg["clusters"] if os.path.isfile(p)]
print("  [%s] recipe 来源    %d/%d 个文件在" %
      ("OK  " if found else "FAIL", len(found), len(cfg["clusters"])))
sys.exit(0 if (found and all(os.path.exists(cfg[k]) for k in
               ("asset_root", "holodeck_repo"))) else 1)
PY
  [ $? -ne 0 ] && bad=1
  echo "  配置：$CONFIG"
  if [ "$bad" -ne 0 ]; then
    echo "!! 自检没过。改好 $CONFIG 里的路径再跑。"
    echo "   权重缺失时（在 $CONDA_ENV 里跑）："
    echo "     pip install modelscope"
    echo "     modelscope download --model AI-ModelScope/CLIP-ViT-L-14-laion2B-s32B-b82K"
    echo "     modelscope download --model AI-ModelScope/all-mpnet-base-v2"
    return 1
  fi
  python -m tools.stage_a.recipe_farm status --config "$CONFIG"
  return 0
}

case "$CMD" in
  status)  activate; python -m tools.stage_a.recipe_farm status --config "$CONFIG" ;;
  tail)    tail -f "$OUT" ;;
  package) activate; python -m tools.stage_a.recipe_farm package --config "$CONFIG" ;;
  stop)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      kill "$(cat "$PIDFILE")" && echo "已停 PID $(cat "$PIDFILE")（已生成的不丢，可续跑）"
      rm -f "$PIDFILE"
    else
      echo "没有在跑的农场"
    fi ;;
  fg)
    activate; preflight || exit 1
    python -m tools.stage_a.recipe_farm run --config "$CONFIG" ;;
  bg)
    activate; preflight || exit 1
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "!! 已经有一个农场在跑（PID $(cat "$PIDFILE")）。先 ./run_farm.sh stop"; exit 1
    fi
    echo "== 后台启动 =="
    nohup python -m tools.stage_a.recipe_farm run --config "$CONFIG" > "$OUT" 2>&1 &
    echo $! > "$PIDFILE"
    echo "  PID   $(cat "$PIDFILE")"
    echo "  日志  $OUT"
    echo "  进度  ./run_farm.sh status      跟日志  ./run_farm.sh tail"
    echo "  停止  ./run_farm.sh stop"
    echo
    echo "跑完会在 $WORK/navforge_farm_pack.tar.gz 出一个可直接上传的包。"
    ;;
  *) echo "用法: ./run_farm.sh [bg|fg|status|tail|package|stop]"; exit 1 ;;
esac
