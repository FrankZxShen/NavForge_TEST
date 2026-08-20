#!/usr/bin/env bash
# NavForge · 整理 $WORK —— 把散落的卡产物归位，建立论文数据目录
#
#   ./tidy_work.sh plan     只打印会做什么，**不动任何文件**（先跑这个）
#   ./tidy_work.sh apply    真正执行
#   ./tidy_work.sh undo     撤销（读 tidy_manifest.tsv 原路移回）
#
# ★ 本脚本**只移动，从不删除**。判定为冗余的东西移进 `_trash/`，
#   附一份 `_trash/WHY.md` 说明每一项为什么可删 —— **删不删由你决定**。
#
# ★ 不碰这三个：holodeck_mac/（22G，所有脚本都指着它）、corpus/（红线 5：
#   房子只从语料库取）、round*/（run_round.sh 正在用）。

set -uo pipefail

WORK="${WORK:-$HOME/navforge_work}"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MANIFEST="$WORK/tidy_manifest.tsv"
CMD="${1:-plan}"
DRY=1; [ "$CMD" = apply ] && DRY=0

cd "$WORK" 2>/dev/null || { echo "找不到 $WORK"; exit 1; }

n_move=0; n_skip=0
say() { printf "\n\033[1m== %s\033[0m\n" "$*"; }

# move <源> <目标目录>
mv_to() {
  local src="$1" dst="$2"
  [ -e "$src" ] || { n_skip=$((n_skip+1)); return 0; }
  if [ "$DRY" = 1 ]; then
    printf "  %-52s → %s\n" "$src" "$dst/"
  else
    mkdir -p "$dst"
    mv "$src" "$dst/" && printf "%s\t%s\n" "$dst/$(basename "$src")" "$src" >> "$MANIFEST"
    printf "  移入 %-46s → %s/\n" "$src" "$dst"
  fi
  n_move=$((n_move+1))
}

# glob_to <目标目录> <模式...>
glob_to() { local dst="$1"; shift; for p in "$@"; do for f in $p; do mv_to "$f" "$dst"; done; done; }

if [ "$CMD" = undo ]; then
  [ -f "$MANIFEST" ] || { echo "没有 ${MANIFEST}，无法撤销"; exit 1; }
  while IFS=$'\t' read -r now was; do
    [ -e "$now" ] && mkdir -p "$(dirname "$was")" && mv "$now" "$was" && echo "  还原 $was"
  done < <(tac "$MANIFEST" 2>/dev/null || tail -r "$MANIFEST")
  rm -f "$MANIFEST"
  rm -f paper/README.md _trash/WHY.md 2>/dev/null
  # 清掉整理时新建、现已空掉的目录（-d 只删空目录，删不掉就说明还有东西，留着）
  for d in scenes paper/baselines paper/rounds paper/figures paper archive rebuildable \
           _trash failure_frames archive/c39 archive/c40 archive/c41 archive/c42 \
           archive/c43 archive/c44 archive/farm; do rmdir "$d" 2>/dev/null; done
  rmdir archive paper 2>/dev/null
  echo "已撤销"; exit 0
fi

[ "$DRY" = 1 ] && echo "【预演】只打印，不动任何文件。确认无误后跑： ./tidy_work.sh apply"
[ "$DRY" = 0 ] && : > "$MANIFEST"

# ---------------------------------------------------------------- 1 场景 JSON
# 全部实验的原始产物里最珍贵的一类：小（~20 MB）、不可重建（要 LLM + 一整晚）。
say "1 · 场景 JSON 集中到 scenes/（98 栋，最珍贵的一类：小、不可重建）"
mv_to c43_scenes   scenes      # 22 栋 initial
mv_to c43_targeted scenes      #  7 栋 长 recipe 定向
mv_to c44_targeted scenes      # 14 栋 ★ 视觉归因定向（唯一一批看图驱动的）
mv_to farm_scenes  scenes      # 55 栋 农场

# ---------------------------------------------------------------- 2 论文数据
say "2 · 论文数据 paper/（每个进论文的数都能在这里溯源）"
[ "$DRY" = 0 ] && mkdir -p paper/baselines paper/rounds paper/figures
# 卡 47：π_0 在 GOAT / A-EQA 上的基线 —— 论文表 1 的那一行。
# A100 产物还在 tar 里，解到 baselines/（帧太大，只解小文件）。
TRANSFER="${TRANSFER:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/transfer/A100_data+code}"
A100_TAR="${A100_TAR:-$TRANSFER/A100_RUN_CARD_47_artifacts.tar}"
if [ -f "$A100_TAR" ]; then
  if [ "$DRY" = 1 ]; then
    echo "  解 $(basename "$A100_TAR") 的小文件 → paper/baselines/"
    echo "    （c47_*.json/md/txt + sage_records/ + *.log；★ 帧 tar 不解，太大）"
  else
    mkdir -p paper/baselines
    tar xf "$A100_TAR" -C paper/baselines \
      --exclude='*attrib_frames*' 2>/dev/null
    echo "  解出 $(ls paper/baselines | wc -l | tr -d ' ') 项 → paper/baselines/"
    # 帧包单独放，不塞进 paper/（490 MB）
    mkdir -p failure_frames
    # BSD tar 没有 --include，直接点名成员
    tar xf "$A100_TAR" -C failure_frames c47_attrib_frames_v2.tar.gz 2>/dev/null
    [ -f failure_frames/c47_attrib_frames_v2.tar.gz ] && \
      echo "  帧包 → failure_frames/（490 MB，不进 paper/）"
  fi
else
  echo "  ⚠ 找不到 $A100_TAR —— baselines 留空，手工拷进去"
fi
glob_to paper/baselines c47_goat_stats.json c47_receipt.md c47_attrib_pack_v2.json \
                        c47_blocked.txt c47_notes.md
mv_to sage_records paper/baselines

# ---------------------------------------------------------------- 3 历史归档
say "3 · 卡 39–44 的散落产物 → archive/（过程史，git 里有回执，这里留原始件）"
glob_to archive/c39 "a2_*.json" "a2_render_logs" "rt_stubs" "navdataset_check.json" \
                    "spawnable_categories.json" "thor_*.json" "rt_scene_house*.json" \
                    "c39_*"
glob_to archive/c40 "c40_*.txt" "c40_*.json" "c40_*.md" "c40_grid_stubs" "procthor_c40" \
                    "split_index.jsonl" "split_facts.json"
glob_to archive/c41 "c41_*.txt" "c41_*.json" "c41_*.md"
glob_to archive/c42 "c42_*.txt" "c42_*.json" "c42_*.md"
glob_to archive/c43 "c43_*.txt" "c43_*.json" "c43_*.jsonl" "c43_*.log" "c43_*.md"
glob_to archive/c44 "c44_*.txt" "c44_*.json" "c44_*.jsonl" "c44_*.log" "c44_*.md" "c44_frames"
glob_to archive/farm "farm_ledger.jsonl" "farm_config.json" "farm.log" "farm.out"

# ---------------------------------------------------------------- 4 可重建
say "4 · 可重建的大件 → rebuildable/（scenes + assets 组装即可，1.5 G）"
glob_to rebuildable c43_scene_pack c43_targeted_pack c44_scene_pack farm_scene_pack

# ---------------------------------------------------------------- 5 待删
say "5 · 冗余 → _trash/（★ 我不替你删，看 _trash/WHY.md 自己决定）"
glob_to _trash "navforge_card3*_receipt.tar.gz" "navforge_card4*_receipt.tar.gz" \
               "navforge_farm_pack.tar.gz" \
               "CG-DATA-RT-pilot-invalid-name-visibility" \
               "CG-DATA-RT-train" "CG-DATA-RT-val"

if [ "$DRY" = 0 ]; then
  mkdir -p _trash
  cat > _trash/WHY.md <<'EOF'
# _trash —— 判定冗余，但**没有替你删**

删之前自己核一眼。确认后： `rm -rf ~/navforge_work/_trash`

| 项 | 为什么可删 | 省 |
|---|---|---|
| `navforge_card39–44_receipt.tar.gz` | **md5 与 git 仓库 `receipts/_tarballs/` 下逐一相同**，已受版本控制 | 4.5 M |
| `navforge_farm_pack.tar.gz` | 农场 55 栋的旧包，已被 `navforge_upload_2026-08-13.tar.gz`（77 栋）取代 | 370 M |
| `CG-DATA-RT-pilot-invalid-name-visibility` | 目录名自述 invalid —— 卡 39 目录名不含 `CG-DATA` 导致走错读取器那次的废数据 | 116 M |
| `CG-DATA-RT-train` / `CG-DATA-RT-val` | 空目录（0 B） | — |

## 不在这里、但也该考虑的

- `CG-DATA-RT/`（841 M）—— 卡 37 那轮的渲染。**卡 37 结论已作废**（答案恒 Image 0 +
  目标 86% 是 AlarmClock），这批数据本身也没有再用的场景。
  **但它是唯一一份 RoboTHOR 渲染产物**，真要删之前想清楚。留在原地没动。
- `navforge_upload_2026-08-13.tar.gz`（462 M）—— 已上传 H100。
  本地留一份作备份是合理的；`scenes/` + `holodeck_mac/` 也能重新打出来。
EOF
  echo "  写了 _trash/WHY.md"
fi

# ---------------------------------------------------------------- 收尾
if [ "$DRY" = 0 ]; then
  cat > paper/README.md <<'EOF'
# paper/ —— 进论文的每一个数，都能在这里溯源

> 规矩：**论文里出现的任何数字，都要能指到本目录下的一个文件。**
> 指不到的，就是还没做实验。

## 目录

```
baselines/     π_0（裸 Qwen3-VL-2B）在 GOAT-Bench / A-EQA 上的基线
rounds/rN/     第 N 轮闭环的全部产物
figures/       出图用的中间数据
```

## baselines/ —— 卡 47，已完成

| 文件 | 内容 |
|---|---|
| `c47_goat_stats.json` | 四个闸门数 + outcome 分布 + regret 分布 |
| `c47_attrib_pack_v2.json` | 169 个可归因失败决策（56 subtask / 29 scene） |
| `sage_records/` | **原始** decisions/episodes JSONL —— 所有统计都从这里算 |
| `c47_receipt.md` | A100 回执（含环境落地偏差、两处工具 bug 的定位） |

已进论文的数（**都可用 `tools.stage_a.sage_decisions stats` 从原始 JSONL 复算**）：

```
GOAT    278 subtask / 36 scene    SR 0.295
        SAGE 原生 success_by_distance 33.45 ｜ SPL 19.16
A-EQA   28/41 = 0.683
失败池   1119 决策 / 899 可算 regret / 548 regret>0
```

## rounds/rN/ —— 每轮一个，结构固定

```
failures/      A100 来的失败包 + 帧索引（帧本体太大，不进这里）
attribution/   decisions.jsonl · clusters_D.json · clusters_R.json · arm_check.json
arm_D/         scenes/ · ledger.jsonl · pack manifest（★ 不含 assets 副本）
arm_R/         同上
results/       H100 训练日志 + A100 两臂评测数
```

**★ D 与 R 必须成对存在。** 只有 D 没有 R 的轮次，`GOALS` 的 ③ 拿不到。

`run_round.sh` 的产物在 `$WORK/roundN/`，跑完把上面五类拷进
`paper/rounds/rN/` —— **工作目录可以乱，paper/ 必须干净。**

## 溯源纪律

1. **闸门数一律用工具复算，不许读手写汇总**（这一条被绕过两次）
2. 每轮记下：git commit、模型、seed、场景数、训练步数
3. 结论性产物**当天**回传并 commit（2026-08-10 掉线的教训）
EOF
  echo "  写了 paper/README.md"
fi

say "结果"
echo "  移动 $n_move 项，跳过（不存在）$n_skip 项"
if [ "$DRY" = 1 ]; then
  echo "  这是预演。执行： ./tidy_work.sh apply"
else
  echo "  清单 ${MANIFEST}（撤销： ./tidy_work.sh undo）"
  echo
  du -sh "$WORK"/*/ 2>/dev/null | sort -rh | head -12
fi
