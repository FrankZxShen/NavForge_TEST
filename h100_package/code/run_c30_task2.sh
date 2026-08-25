#!/usr/bin/env bash
# 卡 30 Task 2 启动器。
# key 来源（优先级）：credentials.json（红线已由 PI 解除）> 已 export 的环境变量 > 交互输入。
# 凭据文件在 <项目根>/credentials.json，可增删替换 provider（credential_store --set <name>）。
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$CODE_DIR")"
CRED_FILE="${NAVFORGE_CREDENTIALS:-$PROJECT_ROOT/credentials.json}"
WORK_DIR="${C30_WORK:-/tmp/c30_work}"

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  if [[ -f "$CRED_FILE" ]]; then
    DEEPSEEK_API_KEY="$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
v = (d.get('providers', {}).get('deepseek', {}).get('api_key') or '').strip()
print(v if v and v != '__PASTE_KEY_HERE__' else '')
" "$CRED_FILE")"
    if [[ -n "$DEEPSEEK_API_KEY" ]]; then
      echo "[c30] deepseek key 从 $CRED_FILE 载入"
    fi
  fi
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -rsp '[c30] DEEPSEEK_API_KEY: ' DEEPSEEK_API_KEY
  echo
fi
[[ -n "$DEEPSEEK_API_KEY" ]] || { echo "[c30] 空 key，退出。" >&2; exit 1; }
export DEEPSEEK_API_KEY
# Holodeck 端到 DeepSeek 需要这三个：后端开关 + 模型名 + key
export HOLODECK_LLM_BACKEND="${HOLODECK_LLM_BACKEND:-deepseek}"
export HOLODECK_LLM_MODEL="${HOLODECK_LLM_MODEL:-deepseek-chat}"

source /workdir/anaconda3/etc/profile.d/conda.sh
conda activate szxnzero
cd "$CODE_DIR"
exec python -m tools.stage_a.run_card30_task2 --work "$WORK_DIR"
