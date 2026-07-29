#!/usr/bin/env bash
# NavForge Stage A — 可直接调用的工作流驱动（W0–W3）
#
# 设计原则（2026-07-29 定，回应 EXP-042 的教训）：
#   ① **不做小代价赌注**。本机 128 core / 2×H100 / 42 TB，一次全量普查 ~5 分钟。
#      "先用小样本试一下"只会得到噪声区间里的估计，然后还要重跑——直接跑满。
#   ② **每一步都是幂等的、可断点续跑的、带闸门的**。闸门不过就停，不往下带脏数据。
#   ③ **不新增自建生成**（D7 已结案）。W3 复现 Holodeck，不重造。
#
# 用法:
#   source env.ubuntu.sh
#   bash code/tools/stage_a/workflow.sh w0        # 环境与不变量自检（~3 min）
#   bash code/tools/stage_a/workflow.sh w1        # 全量普查 + 缺陷①记账（~12 min）
#   bash code/tools/stage_a/workflow.sh w2        # 观察 vs 干预统计层，放满样本（~40 min）
#   bash code/tools/stage_a/workflow.sh all
set -u -o pipefail

REPO="${REPO:-/mnt/data/joey_tr/zhixuan/NavForge_TEST}"
OUT="${NAVFORGE_OUT:-$REPO/out_stage_a}/stage_a"
SHARDS="${STAGE_A_SHARDS:-32}"
ENVNAME="${STAGE_A_ENV:-sagenav}"
CODE="$REPO/code"
RUN="conda run --no-capture-output -n $ENVNAME"
mkdir -p "$OUT"

hr(){ printf '=%.0s' {1..76}; echo; }
step(){ hr; echo "## $*"; hr; }

# ---------------------------------------------------------------------------
# W0 — 环境与不变量自检。无数据依赖，任何机器上第一件事。
# ---------------------------------------------------------------------------
w0(){
  step "W0 环境与不变量自检"
  echo "--- 依赖版本闸门（numpy 被顶到 2.x 会静默毁掉 habitat）---"
  $RUN python - <<'PY' || return 1
import sys
import numpy, habitat_sim
print("numpy", numpy.__version__, "| habitat_sim", habitat_sim.__version__)
assert numpy.__version__.startswith("1.23"), "numpy 必须是 1.23.x（habitat-sim 0.2.5 要求 <1.24）"
print("OK 版本闸门通过")
PY
  echo
  echo "--- 冻结执行体自测（E1/E2/E3 契约 + EXP-041 三处修复）---"
  ( cd "$CODE" && $RUN python -m tools.stage_a.selftest_body ) | tail -4 || return 1
  echo
  echo "--- 生成器 DSL 自测（三条对应踩过的生成器坑）---"
  ( cd "$CODE" && $RUN python -m tools.stage_a.selftest_dsl ) | tail -3 || return 1
  echo
  echo "--- 数据资产 ---"
  echo "HM3D_ROOT=$HM3D_ROOT (split=$HM3D_SPLIT)"
  ( cd "$CODE" && $RUN python - <<'PY'
from tools.stage_a import hm3d_scenes as H
a = H.list_scenes(annotated_only=True); b = H.list_scenes()
print("带官方语义标注: %d 栋 / 共 %d 栋" % (len(a), len(b)))
assert len(a) >= 100, "标注场景太少——检查 HM3D_SPLIT 是否含 train,val"
print("OK 数据闸门通过")
PY
  ) || return 1
}

# ---------------------------------------------------------------------------
# W1 — 全量普查 + 缺陷①记账。
#   MIGRATION §3.5 的硬前置：EXP-041 缺陷① 是正确性 bug，此前全部 HM3D 结果
#   都是带着它跑出来的。放量前必须用修好的执行体重跑，并量化缺陷挪动了多少。
#   这里比原计划更进一步：不是"与 mac 上那份 20 栋 L2 产物比"（那份产物不在本机，
#   且 L2 检测本身带 27–39% 误报），而是**同场景同 seed 只换执行体版本的 A/B**。
# ---------------------------------------------------------------------------
census(){   # $1=tag  $2=代码树
  local tag="$1" tree="$2" pids=()
  echo "[census] tag=$tag tree=$tree shards=$SHARDS"
  for i in $(seq 0 $((SHARDS-1))); do
    ( cd "$tree" && $RUN python -u -m tools.stage_a.semantic_task \
        --semantics l1 --n-per-scene 30 --seed 0 \
        --shard "$i" --n-shards "$SHARDS" --tag "$tag" --skip-existing \
        > "$OUT/log_census${tag}_s$i.txt" 2>&1 ) &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  echo "[census] 分片完成，失败 $fail 个"
  return 0
}

w1(){
  step "W1 全量 L1 普查（181 栋带标注建筑）+ 缺陷①记账"

  echo ">>> W1a 修复后执行体（当前 HEAD）"
  census "_fixed041" "$CODE"

  echo
  echo ">>> W1b 修复前执行体（EXP-041 之前，5962aa2）—— 只为记账，不作科学结论"
  local shadow="$OUT/_shadow_prefix041"
  if [ ! -d "$shadow/tools" ]; then
    mkdir -p "$shadow"
    cp -r "$CODE/tools" "$shadow/tools"
    # 只把执行体换成修复前那一版；其余代码、场景、seed、episode 生成全同。
    ( cd "$REPO" && git show 5962aa2:code/tools/stage_a/reference_body.py ) \
        > "$shadow/tools/stage_a/reference_body.py" || return 1
    rm -rf "$shadow/tools/stage_a/__pycache__"
  fi
  census "_prefix041" "$shadow"

  echo
  step "W1c 合并 + 执行体健康度闸门"
  ( cd "$CODE" && $RUN python -m tools.stage_a.census_merge --tag _fixed041 ) || return 1
  echo
  step "W1d 缺陷①记账：修复前 vs 修复后"
  ( cd "$CODE" && $RUN python -m tools.stage_a.census_merge --compare _prefix041 _fixed041 )
}

# ---------------------------------------------------------------------------
# W2 — 观察 vs 干预的统计层，放满样本。
#   EXP-042 用 150 对做了"最小代价"版本，结论是干预效应 0.54 < 观察 0.71。
#   那个结论的**方向**已经很稳（n=7031，p=1e-9），但既然放满几乎不要钱，就放满，
#   免得日后再有人说"是不是样本不够"。
# ---------------------------------------------------------------------------
w2(){
  step "W2 观察 vs 干预（放满样本）"
  ( cd "$CODE" && $RUN python -u -m tools.stage_a.exp_intervention \
      --n-pairs "${W2_PAIRS:-600}" 2>&1 | tee "$OUT/log_w2_intervention.txt" | tail -30 )
}

# ---------------------------------------------------------------------------
# W3 — Holodeck 复现（D7：不自建生成器）。
#   分两级，先做**不需要渲染**的那一级 —— 这是本工作流最大的提速点：
#   Holodeck 产出的是 ProcTHOR 式 house JSON（rooms/walls/doors/objects），
#   而 FrontierBody 只要"可通行栅格 + 带类别标签的物体位置"。
#   → 取栅格与物体**根本不需要 Unity / AI2-THOR / GPU**，只要解析 JSON。
#   渲染那一级（critic 看图）留到真的需要视觉证据时再上。
# ---------------------------------------------------------------------------
w3(){
  step "W3 Holodeck 复现（占位：见 WORKFLOW_STAGE_A_v9.md §W3，需 LLM key 与资产）"
  echo "本步骤依赖尚未在本机就位的两样东西，见文档："
  echo "  1) Holodeck 的 LLM 后端（原版要 gpt-4o）"
  echo "  2) objathor 标注/特征包（物体检索用；3D 资产仅渲染才需要）"
}

case "${1:-all}" in
  w0) w0 ;;
  w1) w1 ;;
  w2) w2 ;;
  w3) w3 ;;
  all) w0 && w1 && w2 ;;
  *) echo "用法: $0 {w0|w1|w2|w3|all}"; exit 2 ;;
esac
