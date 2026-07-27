#!/usr/bin/env bash
# stage_a/collect_results.sh — 把 Stage A 的全部产物打包，供回传分析
#
# 用法（Ubuntu，跑完 a1/a2/a3 之后）：
#   bash $REPO/code/tools/stage_a/collect_results.sh
# 产物：$NAVFORGE_OUT/stage_a_handback_<日期>.tar.gz
#
# 打包内容 = 结论所需的最小充分集：JSON 报告 + 逐条 rollout + 冻结判据 +
# agent 写的判据源码 + 终端日志 + 环境指纹。**不含大文件**（无场景、无图像）。

set -euo pipefail

OUT="${NAVFORGE_OUT:-$HOME/navforge_out}/stage_a"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
STAMP="$(date +%Y%m%d_%H%M)"
STAGE="${OUT}/_handback_${STAMP}"

echo "[collect] OUT=$OUT"
[ -d "$OUT" ] || { echo "!! $OUT 不存在——还没跑过 Stage A？"; exit 1; }

mkdir -p "$STAGE"/{reports,rollouts,frozen,code,logs}

# 1) A+B 报告与清单
for f in a1_inventory.json \
         a2_deadend_topo_calibration.json \
         a3_failure_evidence.json; do
  [ -f "$OUT/$f" ] && cp "$OUT/$f" "$STAGE/reports/" && echo "  + $f"
done
for f in "$OUT"/a3_*_calibration.json; do
  [ -e "$f" ] && cp "$f" "$STAGE/reports/" && echo "  + $(basename "$f")"
done

# 2) 逐条 rollout（体量最大但最有分析价值——失败机制都在这里）
for f in "$OUT"/*_rollouts.json; do
  [ -e "$f" ] && cp "$f" "$STAGE/rollouts/" && echo "  + $(basename "$f")"
done

# 3) 冻结判据（源码 + SHA256 + 标定报告）
[ -d "$OUT/frozen" ] && cp -r "$OUT/frozen/." "$STAGE/frozen/" 2>/dev/null && echo "  + frozen/"

# 4) Agent 写的判据源码（这是 Stage A ③ 的核心产物）
[ -f "$REPO/code/tools/stage_a/agent_criteria.py" ] && \
  cp "$REPO/code/tools/stage_a/agent_criteria.py" "$STAGE/code/" && echo "  + agent_criteria.py"

# 5) 终端日志（若按手册用 tee 存过）
for f in "$OUT"/run_*.log; do
  [ -e "$f" ] && cp "$f" "$STAGE/logs/" && echo "  + $(basename "$f")"
done
# 6) 实验记录
for f in "$REPO"/logs/stage_a_log_*.md; do
  [ -e "$f" ] && cp "$f" "$STAGE/logs/" && echo "  + $(basename "$f")"
done

# 7) 环境指纹（复现与排障必需）
{
  echo "=== date ===";        date -Is
  echo "=== host ===";        uname -a
  echo "=== conda env ===";   echo "${CONDA_DEFAULT_ENV:-?}"
  echo "=== python ===";      python -V 2>&1
  echo "=== packages ===";    python - <<'PY' 2>&1 || true
for m in ("numpy","scipy","networkx","habitat_sim"):
    try:
        mod=__import__(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e: print(m,"MISSING",e)
PY
  echo "=== env vars ==="
  for v in HM3D_ROOT HM3D_SPLIT NAVFORGE_OUT REPO SAGE_ROOT CUDA_VISIBLE_DEVICES; do
    echo "$v=${!v:-<unset>}"
  done
  echo "=== hm3d scene count ==="
  ls -1 "${HM3D_ROOT:-/nonexistent}/${HM3D_SPLIT:-val}" 2>/dev/null | wc -l
  echo "=== git ==="
  git -C "$REPO" rev-parse HEAD 2>/dev/null || echo "no git"
  git -C "$REPO" status --porcelain 2>/dev/null | head -40 || true
} > "$STAGE/ENVIRONMENT.txt" 2>&1
echo "  + ENVIRONMENT.txt"

TAR="${NAVFORGE_OUT:-$HOME/navforge_out}/stage_a_handback_${STAMP}.tar.gz"
tar -czf "$TAR" -C "$(dirname "$STAGE")" "$(basename "$STAGE")"
rm -rf "$STAGE"

echo
echo "[collect] 打包完成: $TAR"
du -h "$TAR"
echo "[collect] 若 >20MB，多半是 rollouts 太大，可只回传 reports/ + frozen/ + code/ + ENVIRONMENT.txt"
