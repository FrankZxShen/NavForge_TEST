#!/usr/bin/env bash
# NavForge · mac 侧渲 CG-DATA（双臂，各自独立数据集）
#
#   ./render_arms.sh            两臂全渲（D 先 R 后）
#   ./render_arms.sh D          只渲 D 臂
#   ./render_arms.sh status     看进度
#
# ★ 两臂各渲各的，**绝不合并** —— 合了就分不清哪条样本属于哪臂，两臂实验作废。
# ★ 一栋一进程：THOR 的 Controller 有已知内存泄漏（卡 36/37 实测每 1–2 栋就挂）。
# ★ 断点续：已渲过的 eps_ 目录直接跳过，中断了重敲同一条命令。
#
# 渲染方法与 origin/h100/render-train-code-2026-08-14 对齐
# （Teleport 带 forceAction + lastActionSuccess fail-fast）。

set -uo pipefail

ROUND="${ROUND:-1}"
NAVFORGE="${NAVFORGE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# 绝对路径的自身：activate() 会 cd 到 code/，相对路径的 $0 会失效
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
WORK="${WORK:-$HOME/navforge_work}"
R="$WORK/round$ROUND"                       # 工作目录（场景、账本、日志）
# ★ 渲染产物统一落在论文数据目录，按轮次分开 —— 工作目录可以乱，paper/ 必须干净
PAPER="${PAPER:-$WORK/paper/rounds/r$ROUND}"
CORPUS="${CORPUS:-$WORK/corpus}"
ASSETS="${ASSETS:-$WORK/holodeck_mac/objathor-assets/2023_09_23/assets}"
THOR_COMMIT=8524eadda94df0ab2dbb2ef5a577e4d37c712897
CONDA_ENV="${CONDA_ENV:-holodeck-mac}"

# ---- 五条渲染约定，一条都不能改（`HANDOFF_UBUNTU` §三）----
FOV=120                 # 三视角要平铺 360°；90 会留 90° 盲区（卡 21）
PX=512                  # 对齐 SAGE
SEEDS="${SEEDS:-0 1}"   # 每栋几个 seed
VAL_FRAC="${VAL_FRAC:-0.2}"      # 每臂内部 train/val 切分（仅训练期监控，非论文指标）
# 目录名必须含 CG-DATA：data_loader.py:64 靠这个字符串分流到 NavDataset，
# 不含就走错读取器，**照样吐样本一条不少，但全是错的**。

say() { printf "\n\033[1m== %s\033[0m\n" "$*"; }

activate() {
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate "$CONDA_ENV" 2>/dev/null || echo "!! 未能激活 $CONDA_ENV" >&2
  cd "$NAVFORGE/code" || exit 1
}

# 把某臂的场景按 house_id 找出来，切 train/val，逐栋渲
render_arm() {
  local arm="$1"
  local sdir="$R/scenes_$arm"
  [ -d "$sdir" ] || { echo "  跳过 $arm（无 $sdir）"; return 0; }

  # 场景文件 → 语料库里的 house_id（红线 5：房子只从语料库取；
  # 且 house_id 必须是真哈希——卡 37 有 360 条 rollout 是 MD5("")）
  local map="$R/houseid_$arm.tsv"
  python - "$sdir" "$CORPUS" "$map" <<'PY'
import sys, os, glob, hashlib
sdir, corpus, out = sys.argv[1:4]
idx = {}
for f in glob.glob(os.path.join(corpus, "houses", "*.json")):
    idx[hashlib.sha256(open(f, "rb").read()).hexdigest()] = f
miss = []
with open(out, "w") as fh:
    for s in sorted(glob.glob(os.path.join(sdir, "*.json"))):
        h = hashlib.sha256(open(s, "rb").read()).hexdigest()
        p = idx.get(h)
        if p:
            fh.write("%s\t%s\n" % (os.path.basename(p)[:-5], p))
        else:
            miss.append(os.path.basename(s))
print("  %s: 语料库命中 %d 栋%s" % (os.path.basename(sdir),
      sum(1 for _ in open(out)), ("  ★ 未命中 %d: %s" % (len(miss), miss[:3])) if miss else ""))
if miss:
    sys.exit(3)          # 有房子不在语料库里 ⇒ 停，别产出 house_id 对不上的数据
PY
  [ $? -ne 0 ] && { echo "!! $arm 臂有场景不在语料库，停"; return 3; }

  local n; n=$(wc -l < "$map" | tr -d ' ')
  local n_val; n_val=$(python -c "print(max(1,round($n*$VAL_FRAC)))")
  echo "  $arm: $n 栋 → train $((n-n_val)) / val $n_val"

  local i=0 ok=0 fail=0
  while IFS=$'\t' read -r hid hpath; do
    i=$((i+1))
    local split="train"; [ $i -gt $((n-n_val)) ] && split="val"
    local root="$PAPER/CG-DATA-HD-$arm-$split"   # ★ 落在 paper/rounds；目录名含 CG-DATA
    for seed in $SEEDS; do
      mkdir -p "$root"
      if [ -d "$root/eps_${arm}_${hid}/seed_$seed" ]; then continue; fi   # 断点续
      if python -m tools.stage_a.thor_render_poses --render \
           --corpus "$CORPUS" --house "$hpath" \
           --scene-id "${arm}_${hid}" --seed "$seed" \
           --commit-id "$THOR_COMMIT" --objaverse-dir "$ASSETS" \
           --fov $FOV --width $PX --height $PX --label-mode seg \
           --out-root "$root" >> "$R/render_$arm.log" 2>&1; then
        ok=$((ok+1))
      else
        fail=$((fail+1)); echo "$arm $hid seed$seed" >> "$R/render_fail_$arm.txt"
      fi
    done
    [ $((i % 5)) -eq 0 ] && echo "    $i/$n  成功 $ok  失败 $fail"
  done < "$map"
  echo "  $arm 完成：成功 $ok ｜ 失败 $fail ｜ 日志 $R/render_$arm.log"
}

CMD="${1:-all}"
case "$CMD" in
  status)
    for a in D R; do
      for s in train val; do
        d="$PAPER/CG-DATA-HD-$a-$s"
        [ -d "$d" ] && echo "  $a-$s: $(ls -d $d/eps_* 2>/dev/null | wc -l | tr -d ' ') 栋 ｜ $(find $d -name '*.png' 2>/dev/null | wc -l | tr -d ' ') 帧 ｜ $(du -sh $d 2>/dev/null | cut -f1)"
      done
    done ;;
  D|R) activate; say "渲 $CMD 臂"; render_arm "$CMD" ;;
  all)
    activate
    for a in D R; do say "渲 $a 臂"; render_arm "$a"; done
    say "两臂完成"; "$SELF" status
    echo
    echo "★ 下一步：用 SAGE 自己的读取器验收，再过闸门"
    echo "  python -m tools.stage_a.check_navdataset --data-root $PAPER/CG-DATA-HD-D-train --sage-root \$SAGE_ROOT"
    echo "  产物目录：$PAPER"
    ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
