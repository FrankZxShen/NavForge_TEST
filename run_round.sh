#!/usr/bin/env bash
# NavForge · mac 侧一轮闭环 —— 归因 → D/R 双臂 recipe → 生成 → 打包
#
# 卡 48 是第 1 轮。**以后每一轮只改下面【配置区】的三行**，其余全部自动推导。
#
#   ./run_round.sh preflight     开跑前自检（不改任何东西）
#   ./run_round.sh all           跑完整一轮（归因→聚类→R臂→核对→生成→打包）
#   ./run_round.sh bg            同 all，但后台跑（生成那段要几小时）
#   ./run_round.sh status        看进度
#   ./run_round.sh tail          跟日志
#   ./run_round.sh stop          停掉后台任务
#
# 也可以单跑某一段（都能断点续，重跑已完成的会跳过）：
#   ./run_round.sh attribute | cluster | random | check | generate | package | render
#
# 强制重做某一段：  ./run_round.sh redo <段名>
#
# ★ check 是硬闸门：双臂不可比就**不会**往下生成。这是故意的 ——
#   两臂不可比的话，后面 H100 训两次全部白费。

set -uo pipefail          # 故意不加 -e：单步失败要能落到日志并给出明确退出码

# ============================ 配置区（每轮只改这里）============================
ROUND="${ROUND:-1}"                       # 轮次
# 跨机传输区：默认从本仓库上一级推导（NavForge/repo → NavForge/transfer），
# 目录搬家不用再改这里。也可用环境变量覆盖：TRANSFER=/别的路径 ./run_round.sh
TRANSFER="${TRANSFER:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/transfer/A100_data+code}"
PACK="${PACK:-$TRANSFER/A100_RUN_CARD_47_artifacts/c47_attrib_pack_v2.json}"          # A100 来的失败包
FRAMES_TAR="${FRAMES_TAR:-$TRANSFER/A100_RUN_CARD_47_artifacts/c47_attrib_frames_v2.tar.gz}"

# 下面这些一般不用动
K_CLUSTERS="${K_CLUSTERS:-5}"             # D 臂聚几类
PER_RECIPE="${PER_RECIPE:-10}"            # 每条 recipe 造几栋
MIN_HOUSES="${MIN_HOUSES:-20}"            # 每臂最少成功栋数（判据）
MAX_ARM_SKEW="${MAX_ARM_SKEW:-20}"        # 两臂栋数差上限 %（判据）
CONDA_ENV="${CONDA_ENV:-holodeck-mac}"
# 跑到哪一段就停（空 = 一路跑完）。例：STOP_AFTER=attribute ./run_round.sh bg
#   可选：frames attribute cluster random check generate package render
STOP_AFTER="${STOP_AFTER:-}"
# ==============================================================================

NAVFORGE="${NAVFORGE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
WORK="${WORK:-$HOME/navforge_work}"
THOR_COMMIT=8524eadda94df0ab2dbb2ef5a577e4d37c712897

R="$WORK/round$ROUND"                     # 本轮所有产物都在这
FRAMES="$R/frames"
CORPUS="${CORPUS:-$WORK/corpus}"
ASSETS="${ASSETS:-$WORK/holodeck_mac/objathor-assets/2023_09_23/assets}"
HOLODECK="${HOLODECK:-$WORK/holodeck_mac/Holodeck}"

DEC="$R/decisions.jsonl"
CL_D="$R/clusters_D.json"
CL_R="$R/clusters_R.json"
ARMCHK="$R/arm_check.json"
STAMPS="$R/.stamps"
OUT="$R/round.out"
PIDFILE="$R/round.pid"

mkdir -p "$R" "$STAMPS"

# ------------------------------------------------------------------ 小工具
say()  { printf "\n\033[1m== %s\033[0m\n" "$*"; }
ok()   { printf "  [OK  ] %s\n" "$*"; }
bad()  { printf "  [FAIL] %s\n" "$*"; }
die()  { printf "\n!! %s\n" "$*"; exit "${2:-1}"; }
done_p()  { [ -f "$STAMPS/$1" ]; }
mark()    { date +%Y-%m-%dT%H:%M:%S > "$STAMPS/$1"; }   # BSD date 不认 -Is
skip_msg(){ echo "  （$1 已完成，跳过；要重做： ./run_round.sh redo $1）"; }

activate() {
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate "$CONDA_ENV" 2>/dev/null || \
    echo "!! conda 环境 $CONDA_ENV 激活失败，用当前 python 继续" >&2
  cd "$NAVFORGE/code" || die "找不到 $NAVFORGE/code"
}

py() { python -m "tools.stage_a.$@"; }

# ------------------------------------------------------------------ 自检
preflight() {
  say "开跑前自检 · 第 $ROUND 轮"
  local bad_n=0

  py decision_attribution --selftest >/dev/null 2>&1 \
    && ok "decision_attribution 自测" || { bad "decision_attribution 自测"; bad_n=1; }
  py recipe_farm    --selftest >/dev/null 2>&1 \
    && ok "recipe_farm 自测"   || { bad "recipe_farm 自测";   bad_n=1; }
  py scene_pack     --selftest >/dev/null 2>&1 \
    && ok "scene_pack 自测"    || { bad "scene_pack 自测";    bad_n=1; }

  [ -f "$PACK" ] && ok "失败包 $(basename "$PACK")" \
                 || { bad "找不到失败包 $PACK"; bad_n=1; }
  [ -f "$FRAMES_TAR" ] || [ -d "$FRAMES" ] \
    && ok "帧（tar 或已解压目录）" || { bad "找不到帧 $FRAMES_TAR"; bad_n=1; }

  [ -f "$HOME/.navforge/credentials" ] && ok "凭据" \
    || { bad "缺 ~/.navforge/credentials"; bad_n=1; }
  [ -d "$ASSETS" ]   && ok "Objaverse 资产" || { bad "缺 $ASSETS"; bad_n=1; }
  [ -d "$HOLODECK" ] && ok "Holodeck 仓库"  || { bad "缺 $HOLODECK"; bad_n=1; }

  # ★ 权重离线自检：第一次跑批 27 次失败里 21 次是 HF 联网校验 SSL 挂掉
  python -c "
import sys; sys.path.insert(0,'.')
from tools.stage_a.recipe_farm import check_weights
sys.exit(0 if check_weights('.')[0] else 1)" >/dev/null 2>&1 \
    && ok "CLIP / SBERT 可离线加载" \
    || { bad "权重离线加载失败 —— 见文末 ModelScope 兜底"; bad_n=1; }

  echo "  产物目录：$R"
  if [ "$bad_n" -ne 0 ]; then
    echo
    echo "!! 自检没过。权重缺失时（在 $CONDA_ENV 里跑）："
    echo "     pip install modelscope"
    echo "     modelscope download --model AI-ModelScope/CLIP-ViT-L-14-laion2B-s32B-b82K"
    echo "     modelscope download --model AI-ModelScope/all-mpnet-base-v2"
    return 1
  fi
  return 0
}

# ------------------------------------------------------------------ 各段
stage_frames() {
  done_p frames && { skip_msg frames; return 0; }
  say "解帧"
  mkdir -p "$FRAMES"
  if [ -f "$FRAMES_TAR" ]; then tar xzf "$FRAMES_TAR" -C "$FRAMES"; fi
  local n; n=$(find "$FRAMES" -name '*.png' | wc -l | tr -d ' ')
  echo "  帧 $n 张 / $(ls "$FRAMES" | wc -l | tr -d ' ') 个 episode 目录"
  [ "$n" -gt 0 ] || die "一张帧都没有，检查 FRAMES_TAR"
  # 和失败包里引用的帧数对一下
  python - "$PACK" "$n" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
need = {im["path"] for it in p["items"] for im in it["candidate_images"]}
print(f"  失败包引用 {len(need)} 个帧文件，实际解出 {sys.argv[2]} 张")
PY
  mark frames
}

stage_attribute() {
  done_p attribute && { skip_msg attribute; return 0; }
  say "决策级归因（可断点续，中断了重敲同一条命令）"
  py decision_attribution attribute --pack "$PACK" --frames-dir "$FRAMES" --out "$DEC" \
    || die "归因失败，看 $DEC 和上面的报错"
  # 判据：valid_json 率 ≥ 0.80
  python - "$DEC" <<'PY' || exit 21
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = sum(1 for r in rows if r.get("valid_json"))
rate = ok / max(len(rows), 1)
print(f"  valid_json {ok}/{len(rows)} = {rate:.3f}   判据 ≥ 0.80")
if rate < 0.80:
    print("  !! 不过。把 5 条 raw_response 抄进回执后停下报告，不要自行改 prompt。")
    for r in [x for x in rows if not x.get("valid_json")][:5]:
        print("    -", str(r.get("raw_response") or r.get("error"))[:160])
    sys.exit(1)
PY
  mark attribute
}

stage_cluster() {
  done_p cluster && { skip_msg cluster; return 0; }
  say "聚类出 D 臂 recipe"
  py decision_attribution cluster --decisions "$DEC" --out "$CL_D" --k "$K_CLUSTERS" \
    || die "聚类失败"
  python - "$CL_D" <<'PY' || exit 22
import json, sys
d = json.load(open(sys.argv[1])); cs = d.get("clusters", [])
print(f"  类数 {len(cs)}   判据 3–6")
bad = 0
if not 3 <= len(cs) <= 6: print("  !! 类数不在 3–6"); bad = 1
for c in cs:
    w = len(str(c.get("scene_recipe", "")).split())
    if w > 20 or not c.get("failure_reason"):
        print(f"  !! recipe {w} 词 / failure_reason 空"); bad = 1
sys.exit(bad)
PY
  mark cluster
}

stage_random() {
  done_p random && { skip_msg random; return 0; }
  say "★ R 臂 recipe（同模型、同格式、不给看任何失败）"
  py decision_attribution random-arm --like "$CL_D" --out "$CL_R" || die "R 臂生成失败"
  mark random
}

stage_check() {
  say "★ 双臂可比性核对（硬闸门）"
  py decision_attribution check-arms --d "$CL_D" --r "$CL_R" --out "$ARMCHK"
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo
    echo "!! 双臂不可比。**不会往下生成。**"
    echo "   最常见是模型给的条数不齐，重跑 R 臂即可："
    echo "     ./run_round.sh redo random && ./run_round.sh check"
    exit 23
  fi
  mark check
}

# 造一份 farm 配置：$1=臂名(D/R)  $2=clusters 路径
write_farm_cfg() {
  local arm="$1" clusters="$2" cfg="$R/farm_$1.json"
  [ -f "$cfg" ] || py recipe_farm init --config "$cfg" --work "$WORK" --repo "$NAVFORGE" >/dev/null
  python - "$cfg" "$clusters" "$R" "$arm" "$PER_RECIPE" "$CORPUS" "$ASSETS" "$HOLODECK" "$ROUND" <<'PY'
import json, sys
cfg_p, clusters, root, arm, per, corpus, assets, hd, rnd = sys.argv[1:10]
c = json.load(open(cfg_p))
c.update({
    "clusters":      [clusters],
    "per_recipe":    int(per),
    "tag":           f"r{rnd}_{arm}",
    "scene_dir":     f"{root}/scenes_{arm}",
    "ledger":        f"{root}/ledger_{arm}.jsonl",
    "log":           f"{root}/farm_{arm}.log",
    "pack_dir":      f"{root}/pack_{arm}",
    "tar":           f"{root}/navforge_r{rnd}_{arm}.tar.gz",
    "corpus":        corpus,
    "asset_root":    assets,
    "holodeck_repo": hd,
})
json.dump(c, open(cfg_p, "w"), ensure_ascii=False, indent=2)
print(f"  farm 配置 {arm}: {cfg_p}")
PY
}

stage_generate() {
  done_p generate && { skip_msg generate; return 0; }
  say "生成两臂场景（这一段最久，几小时）"
  for arm in D R; do
    local cl; [ "$arm" = D ] && cl="$CL_D" || cl="$CL_R"
    write_farm_cfg "$arm" "$cl"
  done
  for arm in D R; do
    echo
    echo "---- $arm 臂 ----"
    py recipe_farm run --config "$R/farm_$arm.json"
  done
  # ★ 健康筛 + 精确裁齐（卡 48 第 1 轮补：顺序必须是【先筛健康，再裁齐】）
  #   退化场景（GetReachablePositions 只有个位数）会占掉 matched budget 的名额
  #   却不贡献任何可导航区域。第 1 轮实测 D 3/45、R 5/49 退化；
  #   若先裁后筛，会随机裁掉好房子却把退化的留在包里 —— 我们就这么错过一次。
  #   论文要 exactly matched，闸门的 ≤20% 不够，这里裁到相等。
  say "健康筛 + 精确裁齐"
  python -m tools.stage_a.arm_filter --work "$R" --seed "${FILTER_SEED:-47}" \
      --commit-id "$THOR_COMMIT" --asset-root "$ASSETS" || exit 25

  # 判据：各臂 ≥ MIN_HOUSES，且两臂栋数差 ≤ MAX_ARM_SKEW%
  python - "$R" "$MIN_HOUSES" "$MAX_ARM_SKEW" <<'PY' || exit 24
import glob, os, sys
root, lo, skew = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
n = {a: len(glob.glob(os.path.join(root, f"scenes_{a}", "*.json"))) for a in ("D", "R")}
print(f"  成功栋数  D {n['D']}  R {n['R']}   判据 各 ≥ {lo}")
bad = 0
for a, v in n.items():
    if v < lo: print(f"  !! {a} 臂只有 {v} 栋"); bad = 1
if min(n.values()) > 0:
    d = abs(n['D'] - n['R']) / max(n.values()) * 100
    print(f"  栋数差 {d:.1f}%   判据 ≤ {skew}%")
    if d > skew:
        print("  !! 两臂栋数差太大 —— 多的那边随机裁到齐，否则不可比")
        bad = 1
sys.exit(bad)
PY

  # ★ 尺度闸门（2026-08-21 r1c 补）。round2 踩过：D 臂 recipe 写成单个房间的特写，
  #   Holodeck 照字面造出 45% 单间房，D 1.66 房 vs R 3.79 房 —— 两臂尺度差 Cohen d=2.9，
  #   任何 π_D vs π_R 的差别都可以被“房子大小不同”解释掉，整个对照作废。
  #   生成前没有可靠代理（recipe 点名的房间类型数在好坏两轮都是 2.20），只能在产物上判。
  say "★ 双臂尺度闸门"
  if ! py decision_attribution check-scale \
      --d-ledger "$R/ledger_D.jsonl" --r-ledger "$R/ledger_R.jsonl" \
      --out "$R/scale_check.json"; then
    # recipe_farm 每臂跑完会自己打一个 tar。闸门没过时那个 tar 必须显式作废 ——
    # 否则它躺在盘上和好的长得一模一样，随时会被误传到 A100。闸门被绕过两次都是这么来的。
    for t in "$R"/navforge_r*_[DR].tar.gz; do
      [ -e "$t" ] || continue
      mv "$t" "$t.REJECTED_BY_SCALE_GATE" && echo "  已作废 $t"
    done
    exit 27
  fi
  mark generate
}

# ★ 渲染：接 render_arms.sh，自带指纹检查 / 单栋重试 / 渲完验收
stage_render() {
  done_p render && { skip_msg render; return 0; }
  say "渲 CG-DATA（两臂各自独立数据集）"
  ROUND="$ROUND" WORK="$WORK" NAVFORGE="$NAVFORGE" CORPUS="$CORPUS" \
    ASSETS="$ASSETS" "$NAVFORGE/render_arms.sh" all || exit 26
  mark render
}

stage_package() {
  done_p package && { skip_msg package; return 0; }
  say "打包（★ 两臂分开，绝不合并）"
  for arm in D R; do
    py scene_pack build --scenes "$R/scenes_$arm" --asset-root "$ASSETS" \
       --out "$R/pack_$arm" --thor-commit "$THOR_COMMIT" || die "$arm 臂打包失败"
    # 对应臂的 recipe 放进包里，免得到了 H100 分不清哪个包是哪臂
    local cl; [ "$arm" = D ] && cl="$CL_D" || cl="$CL_R"
    cp "$cl" "$R/pack_$arm/clusters_$arm.json"
    cp "$ARMCHK" "$R/pack_$arm/arm_check.json" 2>/dev/null
    py scene_pack check --pack "$R/pack_$arm" || die "$arm 臂 check 不过"
    tar czf "$R/navforge_r${ROUND}_${arm}.tar.gz" -C "$R" "pack_$arm"
    echo "  $arm: $(du -h "$R/navforge_r${ROUND}_${arm}.tar.gz" | cut -f1)  sha256 $(shasum -a 256 "$R/navforge_r${ROUND}_${arm}.tar.gz" | cut -c1-16)…"
  done
  mark package
  echo
  echo "★ 传给 H100 的是两个【分开的】包："
  ls -1 "$R"/navforge_r${ROUND}_*.tar.gz
  echo "  合并会让两臂实验作废。"
}

status() {
  say "第 $ROUND 轮 · 进度"
  for s in frames attribute cluster random check generate package render; do
    if done_p "$s"; then printf "  [完成] %-10s %s\n" "$s" "$(cat "$STAMPS/$s")"
    else printf "  [ -- ] %s\n" "$s"; fi
  done
  [ -f "$DEC" ] && echo "  归因记录 $(wc -l < "$DEC" | tr -d ' ') 行"
  for a in D R; do
    [ -d "$R/scenes_$a" ] && echo "  $a 臂场景 $(ls "$R/scenes_$a"/*.json 2>/dev/null | wc -l | tr -d ' ') 栋"
  done
  [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null \
    && echo "  后台任务在跑 PID $(cat "$PIDFILE")"
}

# 到达 STOP_AFTER 指定的段就收工
halt_here() {
  [ -n "$STOP_AFTER" ] && [ "$1" = "$STOP_AFTER" ] || return 1
  rm -f "$PIDFILE"
  say "已跑到 [$1]，按 STOP_AFTER 停在这里"
  status
  echo
  echo "  继续跑： ./run_round.sh bg          （不设 STOP_AFTER 就一路到底）"
  echo "  或分段： ./run_round.sh cluster / random / check / generate / package"
  exit 0
}

run_all() {
  preflight || die "自检没过，先修好再跑" 10
  stage_frames    ; halt_here frames
  stage_attribute ; halt_here attribute
  stage_cluster   ; halt_here cluster
  stage_random    ; halt_here random
  stage_check     ; halt_here check
  stage_generate  ; halt_here generate
  stage_package   ; halt_here package
  stage_render
  rm -f "$PIDFILE"        # 后台跑完就摘掉，免得 status 一直显示"在跑"
  say "第 $ROUND 轮完成"
  status
}

# ------------------------------------------------------------------ 分发
CMD="${1:-help}"
case "$CMD" in
  preflight) activate; preflight ;;
  frames)    activate; stage_frames ;;
  attribute) activate; stage_frames; stage_attribute ;;
  cluster)   activate; stage_cluster ;;
  random)    activate; stage_random ;;
  check)     activate; stage_check ;;
  generate)  activate; stage_check; stage_generate ;;   # 生成前必过闸门
  package)   activate; stage_package ;;
  render)    activate; stage_render ;;
  all)       activate; run_all ;;
  status)    status ;;
  tail)
    [ -f "$OUT" ] || { echo "还没有日志 $OUT —— 先 ./run_round.sh bg"; exit 1; }
    tail -f "$OUT" ;;
  redo)
    [ -n "${2:-}" ] || die "用法: ./run_round.sh redo <frames|attribute|cluster|random|check|generate|package>"
    rm -f "$STAMPS/$2"; echo "已清除 $2 的完成标记，下次会重做"
    [ "$2" = attribute ] && { rm -f "$DEC"; echo "（并清空 ${DEC}）"; }
    ;;
  stop)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      kill "$(cat "$PIDFILE")" && echo "已停 PID $(cat "$PIDFILE")（已完成的段不丢，可续跑）"
      rm -f "$PIDFILE"
    else echo "没有在跑的任务"; fi ;;
  bg)
    activate
    preflight || die "自检没过" 10
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      die "已经有一个在跑（PID $(cat "$PIDFILE")）。先 ./run_round.sh stop"
    fi
    echo "== 后台启动 第 $ROUND 轮 =="
    ROUND="$ROUND" PACK="$PACK" FRAMES_TAR="$FRAMES_TAR" STOP_AFTER="$STOP_AFTER" \
      nohup "$SELF" all > "$OUT" 2>&1 &     # ★ 必须绝对路径：activate 会 cd 走
    echo $! > "$PIDFILE"
    echo "  PID  $(cat "$PIDFILE")"
    echo "  日志 $OUT"
    echo "  进度 ./run_round.sh status    跟日志 ./run_round.sh tail" ;;
  *)
    awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0" ;;
esac
