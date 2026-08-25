#!/bin/bash
set -euo pipefail
rm -rf /tmp/c30_bare
mkdir -p /tmp/c30_bare
source /workdir/anaconda3/etc/profile.d/conda.sh
conda activate szxnzero
cd /workdir/szx/NavForge_TEST/code

# read key directly from credentials.json
KEY=$(python3 -c "
import json
d = json.load(open('/workdir/szx/NavForge_TEST/credentials.json'))
print(d['providers']['deepseek']['api_key'].strip())
")

export DEEPSEEK_API_KEY="$KEY"
export HOLODECK_LLM_BACKEND=deepseek
export HOLODECK_LLM_MODEL=deepseek-chat
export PYTHONPATH=/workdir/szx/navforge_work/Holodeck
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "starting Holodeck bare test at $(date)"
timeout 900 /workdir/anaconda3/envs/holodeck/bin/python \
  /workdir/szx/navforge_work/Holodeck/ai2holodeck/main.py \
  --mode generate_single_scene \
  --query "An apartment with 1 bathroom, 3 bedrooms, 1 kitchen, 1 hallway. Place exactly one toilet in the bathroom. Do not place any toilet in the bedrooms." \
  --save_dir /tmp/c30_bare > /tmp/c30_bare/stdout.log 2>&1
RC=$?
echo "exit code: $RC"
echo "=== json files ==="
find /tmp/c30_bare -name "*.json"
echo "=== last 30 lines ==="
tail -30 /tmp/c30_bare/stdout.log
