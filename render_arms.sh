#!/usr/bin/env bash
# NavForge · mac 侧渲 CG-DATA（双臂，各自独立数据集）
#
#   ./render_arms.sh            两臂全渲（D 先 R 后）
#   ./render_arms.sh D          只渲 D 臂
#   ./render_arms.sh status     看进度
#   ./render_arms.sh verify     只跑验收
#   ./render_arms.sh kill       清理残留的 THOR 进程（孤儿会满载空转）
#
# ★ 指纹：渲染口径（渲染器源码 + fov/分辨率/相机常量/THOR commit）变了会自动
#   识别并把旧数据挪到 _stale_<旧指纹>/，不用人记得"我改过代码所以要重渲"。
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
# ★ 第 2 轮：题面类型按 seed 分（PI 2026-08-16 定：只训 description + image，
#   停掉 object —— object 是裸模型已答得最好的一类，最没有可训空间；
#   停掉后它在评测里自动成为干净的"未训练对照类"）。
#   seed 0 → description ｜ seed 1 → imagegoal，比例≈评测的 420:392。
GOAL_FORMAT_0="${GOAL_FORMAT_0:-description}"
GOAL_FORMAT_1="${GOAL_FORMAT_1:-imagegoal}"
goal_format_for() { case "$1" in 0) echo "$GOAL_FORMAT_0";; *) echo "$GOAL_FORMAT_1";; esac; }
VAL_FRAC="${VAL_FRAC:-0.2}"      # 每臂内部 train/val 切分（仅训练期监控，非论文指标）
# 目录名必须含 CG-DATA：data_loader.py:64 靠这个字符串分流到 NavDataset，
# 不含就走错读取器，**照样吐样本一条不少，但全是错的**。

RETRIES="${RETRIES:-2}"          # 单栋失败重试次数（THOR 有偶发崩溃）

# ★ 中断时连 THOR 本体一起收尸。
#   python 子进程被 kill 后，它启动的 thor-OSXIntel64 会被 launchd 收养成孤儿，
#   继续满载空转 —— 2026-08-15 实测 4 个孤儿吃掉 8 核、累计 84 分钟 CPU。
#   pkill -f thor_render_poses 只杀 python，杀不到 Unity 本体。
cleanup_thor() {
  pkill -f "thor-OSXIntel64-${THOR_COMMIT}" 2>/dev/null
  sleep 1
  pkill -9 -f "thor-OSXIntel64-${THOR_COMMIT}" 2>/dev/null
  return 0
}
trap 'echo; echo "  中断 —— 清理 THOR 进程"; cleanup_thor; exit 130' INT TERM

say() { printf "\n\033[1m== %s\033[0m\n" "$*"; }

fp_args() {
  echo --code-dir "$NAVFORGE/code" --fov "$FOV" --width "$PX" --height "$PX" \
       --label-mode seg --thor-commit "$THOR_COMMIT" --asset-root "$ASSETS"
}

read_fp() {   # 读目录里已盖的指纹，没有则输出 none
  python -c "import json,os,sys; p=os.path.join(sys.argv[1],'.render_fingerprint.json'); \
print(json.load(open(p)).get('fingerprint','none') if os.path.isfile(p) else 'none')" "$1" 2>/dev/null || echo none
}

# ★ 指纹不一致 ⇒ 旧数据挪到 _stale_<旧指纹>/，不删。
#   第 1 轮踩过两次：相机高度改了、W26-005d 判据加了，旧数据盘上看不出是旧的。
ensure_fingerprint() {
  local d="$1"
  [ -d "$d" ] || return 0
  if python -m tools.stage_a.render_fingerprint check --dir "$d" $(fp_args) >/dev/null 2>&1; then
    return 0
  fi
  local old; old="$(read_fp "$d")"
  echo "  ★ $(basename "$d") 指纹过期（${old}）⇒ 移入 _stale_${old}/ 并重渲"
  python -m tools.stage_a.render_fingerprint check --dir "$d" $(fp_args) 2>&1 \
    | sed -n '2,6p' | sed 's/^/    /'
  mkdir -p "$PAPER/_stale_$old"
  mv "$d" "$PAPER/_stale_$old/" 2>/dev/null
}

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
  [ -d "$sdir" ] || { echo "  跳过 ${arm}（无 ${sdir}）"; return 0; }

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

  for sp in train val; do ensure_fingerprint "$PAPER/CG-DATA-HD-$arm-$sp"; done
  # 失败清单按本次运行重置 —— 上一轮的计数留着会误导；详情仍在 render_$arm.log
  : > "$R/render_fail_$arm.txt"

  local i=0 ok=0 fail=0
  while IFS=$'\t' read -r hid hpath; do
    i=$((i+1))
    local split="train"; [ $i -gt $((n-n_val)) ] && split="val"
    local root="$PAPER/CG-DATA-HD-$arm-$split"   # ★ 落在 paper/rounds；目录名含 CG-DATA
    for seed in $SEEDS; do
      mkdir -p "$root"
      if [ -d "$root/eps_${arm}_${hid}/seed_$seed" ]; then continue; fi   # 断点续
      # 单栋重试：THOR 有偶发崩溃，一次失败不该永久丢这栋。
      # 但判据类失败（房子本身的性质）不重试 —— 重试一百次也一样。
      local try=0 done_ok=0
      while [ $try -le $RETRIES ]; do
        if PYTHONUNBUFFERED=1 python -m tools.stage_a.thor_render_poses --render \
             --corpus "$CORPUS" --house "$hpath" \
             --scene-id "${arm}_${hid}" --seed "$seed" \
             --commit-id "$THOR_COMMIT" --objaverse-dir "$ASSETS" \
             --fov $FOV --width $PX --height $PX --label-mode seg \
             --goal-format "$(goal_format_for "$seed")" \
             --out-root "$root" >> "$R/render_$arm.log" 2>&1; then
          done_ok=1; break
        fi
        # ★ 200 行不是 40 行：python 的 stdout 重定向后是块缓冲、stderr 不缓冲，
        #   traceback 会先落盘，随后几百行缓冲的 stdout 一次性刷出把它挤出 tail。
        #   （已同时加 PYTHONUNBUFFERED=1，两道都留着。）
        if tail -200 "$R/render_$arm.log" \
           | grep -qE '轨迹太短|没有一个候选目标是看得见|正对着都拍不到|同时具备唯一描述|没有任何具备唯一描述的物体|渲不出 image goal'; then
          break
        fi
        try=$((try+1)); sleep 3
      done
      if [ "$done_ok" -eq 1 ]; then
        ok=$((ok+1))
      else
        fail=$((fail+1)); echo "$arm $hid seed$seed try=$try" >> "$R/render_fail_$arm.txt"
      fi
    done
    # 兜底：正常退出时 THOR 会自己走；崩溃/超时那次可能留下本体
    pgrep -f "thor-OSXIntel64-${THOR_COMMIT}" >/dev/null 2>&1 && cleanup_thor
    [ $((i % 5)) -eq 0 ] && echo "    $i/$n  成功 $ok  失败 $fail"
  done < "$map"
  for sp in train val; do
    [ -d "$PAPER/CG-DATA-HD-$arm-$sp" ] && \
      python -m tools.stage_a.render_fingerprint stamp \
        --dir "$PAPER/CG-DATA-HD-$arm-$sp" $(fp_args) >/dev/null
  done
  echo "  $arm 完成：成功 $ok ｜ 失败 $fail ｜ 日志 $R/render_$arm.log"
}

# ★ 渲完自动验收：SAGE 自己的读取器 + top_goal_share + 两臂对称性
verify() {
  local bad=0
  say "验收"
  for a in D R; do
    for sp in train val; do
      local d="$PAPER/CG-DATA-HD-$a-$sp"
      [ -d "$d" ] || continue
      if python -m tools.stage_a.check_navdataset --data-root "$d" \
           --sage-root "$NAVFORGE/SAGE" >"$R/verify_${a}_${sp}.txt" 2>&1; then
        printf "  [OK  ] %s-%-5s check_navdataset\n" "$a" "$sp"
      else
        printf "  [FAIL] %s-%-5s check_navdataset  → %s\n" "$a" "$sp" "$R/verify_${a}_${sp}.txt"
        grep -m3 'FAIL' "$R/verify_${a}_${sp}.txt" | sed 's/^/         /'
        bad=1
      fi
    done
  done
  python - "$PAPER" <<'PYX' || bad=1
import json, glob, os, sys, collections
P = sys.argv[1]; bad = 0; stat = {}
for a in ("D", "R"):
    goals, fmts, eps = [], [], 0
    n_img, n_img_distinct, n_crop, n_crop_goal = 0, 0, 0, 0
    for f in glob.glob(f"{P}/CG-DATA-HD-{a}-*/eps_*/seed_*/seed_*.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        # ★ 第2轮起 objectgoal 对 description/image 轮次是空串（防止 NavDataset
        #   凭空拼出 object 类样本），目标名看 goal_name。
        goals.append(d.get("goal_name") or d.get("objectgoal") or "?")
        fmts.append(d.get("task_format", "?"))
        eps += 1
        if d.get("image_goal"):
            n_img += 1
            n_img_distinct += int(bool((d.get("image_goal_info") or {})
                                       .get("distinct_from_terminal")))
        n_crop += int(d.get("n_object_crops") or 0)
        n_crop_goal += int(d.get("n_object_crops_are_goal") or 0)
    if not goals:
        print(f"  [FAIL] {a} 臂一个 episode 都没有"); bad = 1; continue
    c = collections.Counter(goals)
    share = c.most_common(1)[0][1] / len(goals)
    fc = collections.Counter(fmts)
    stat[a] = {"episodes": eps, "n_goals": len(c),
               "top_goal_share": round(share, 4),
               "task_format": dict(fc),
               "n_image_goal": n_img, "n_image_goal_distinct": n_img_distinct,
               "n_object_crops": n_crop, "n_object_crops_are_goal": n_crop_goal}
    mark = "OK  " if share <= 0.35 else "FAIL"
    print(f"  [{mark}] {a}: {eps} episode ｜ {len(c)} 个目标 ｜ top_goal_share {share:.3f} ≤ 0.35")
    if share > 0.35:
        bad = 1
    print(f"         题面 {dict(fc)}")
    if n_img:
        # ★ 目标图与终点同视角 ⇒ 题目退化成「找一模一样的图」（EXCLUSION_RULES §3.4）
        r = n_img_distinct / n_img
        m = "OK  " if r >= 0.90 else "WARN"
        print(f"  [{m}] {a}: image goal 异视角 {n_img_distinct}/{n_img} = {r:.2f} ≥ 0.90")
    if n_crop:
        print(f"         Object 0 裁图 {n_crop} 张，其中命中目标 {n_crop_goal}"
              f" ({n_crop_goal/n_crop:.2f})")
if len(stat) == 2:
    d, r = stat["D"]["episodes"], stat["R"]["episodes"]
    skew = abs(d - r) / max(d, r) if max(d, r) else 0
    mark = "OK  " if skew <= 0.10 else "WARN"
    print(f"  [{mark}] 两臂 episode 数 {d} vs {r}（差 {skew:.1%}；>10% 需在论文里报告）")
    # ★ 两臂的题面类型配比必须一致，否则 D/R 的差可能只是「练了哪类题」
    fd, fr = stat["D"]["task_format"], stat["R"]["task_format"]
    keys = sorted(set(fd) | set(fr))
    worst = 0.0
    for k in keys:
        pd_ = fd.get(k, 0) / max(d, 1); pr_ = fr.get(k, 0) / max(r, 1)
        worst = max(worst, abs(pd_ - pr_))
    m = "OK  " if worst <= 0.05 else "FAIL"
    print(f"  [{m}] ★ 两臂题面类型配比最大偏差 {worst:.3f} ≤ 0.05  D={fd} R={fr}")
    if worst > 0.05:
        bad = 1
json.dump({"schema": "navforge.render_verify.v2", "per_arm": stat},
          open(os.path.join(P, "render_verify.json"), "w"), ensure_ascii=False, indent=2)
sys.exit(bad)
PYX
  [ "$bad" -eq 0 ] && echo "  ★ 验收通过" || echo "  ★ 验收未过 —— 看上面的 FAIL"
  return $bad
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
  D|R)    activate; say "渲 $CMD 臂"; render_arm "$CMD" ;;
  verify) activate; verify ;;
  kill)   echo "清理 THOR 进程"; cleanup_thor;
          pgrep -fl "thor-OSXIntel64" || echo "  ✅ 已清空" ;;
  all)
    activate
    for a in D R; do say "渲 $a 臂"; render_arm "$a"; done
    say "两臂完成"; "$SELF" status
    verify || exit 26
    echo
    echo "★ 下一步：用 SAGE 自己的读取器验收，再过闸门"
    echo "  python -m tools.stage_a.check_navdataset --data-root $PAPER/CG-DATA-HD-D-train --sage-root \$SAGE_ROOT"
    echo "  产物目录：$PAPER"
    ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
