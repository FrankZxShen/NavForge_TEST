#!/usr/bin/env bash
# ============================================================================
# NavForge · 渲染(THOR/CG-DATA) + 训练(SAGE GRPO / Qwen3-VL-2B) 一键复现脚本
# 来源：/mnt/data/joey_tr/zhixuan 上跑通过的真实流水线（2026-08-13/14 快照），
#       非设计稿——同一套命令已产出过 checkpoint（global_step_745, val_reward 0.7252）。
#
# 用法：
#   1) 改下面 "0. 配置" 一节的路径（或用同名环境变量覆盖）
#   2) bash navforge_pipeline.sh all          # 整条流水线跑到底
#   3) bash navforge_pipeline.sh <stage>      # 只跑一个阶段，可断点续做
#      stage ∈ {envs, unpack, patch, corpus, render, postprocess, gate, train, train_watchdog, merge}
#
#   train        跑固定 $TRAIN_MAX_STEPS 步就结束，前台阻塞，适合冒烟/复现验证
#   train_watchdog  本机正式规模训练实际用的方式：生成 watchdog 脚本并后台启动（nohup+setsid），
#                   立刻返回；watchdog 自己管 wall-clock 上限/崩溃自动重启/进度快照，见 §6
#   merge        把多轮渲染产物用符号链接合并成一个"累计场景"目录，配合 TRAIN_DATA_DIR/
#                VAL_DATA_DIR 实现"π_N = 裸模型在累计到第N轮的全部场景上训"，见下方§多轮实验说明
#
# 多轮/多臂实验（π_D/π_R/π_1..π_N，每轮都从裸 $MODEL_PATH 重头训，绝不接上一轮 checkpoint）：
#   每轮换一个新 EXPERIMENT_NAME（决定 checkpoint 目录，同名会被 _assert_fresh_round 拦下）；
#   render 前设 CORPUS_TAG=本轮标签；训练前用 TRAIN_DATA_DIR/VAL_DATA_DIR 指到本轮或 merge
#   出来的累计目录——不改代码，纯靠改这几个环境变量指路径。
#
# 输入：  $PACK_TAR（77栋Holodeck场景+资产，tar.gz）+ $MODEL_PATH（Qwen3-VL-2B-Instruct）
# 输出：  $WORK/checkpoints/$EXPERIMENT_NAME/global_step_<N>/actor  ← 这就是训出来的模型
# ============================================================================
set -euo pipefail

# ---------------------------- 0. 配置：改这里 ----------------------------
export NAVFORGE="${NAVFORGE:-$HOME/NavForge_TEST}"                     # git clone 下来的仓库(带 code/tools/stage_a/、patches/)
export SAGE_ROOT_PARENT="${SAGE_ROOT_PARENT:-$HOME/SAGE_Pro}"          # 独立仓库，与 NAVFORGE 平级
export SAGE_ROOT="$SAGE_ROOT_PARENT/SAGE"
export WORK="${WORK:-$HOME/navforge_work}"                              # 所有中间产物+输出都在这
export CORPUS="$WORK/corpus"
export PACK_TAR="${PACK_TAR:-$HOME/navforge_upload_2026-08-13.tar.gz}"  # 输入①：场景+资产包
export PACK_SHA256="${PACK_SHA256:-271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555}"  # 换新数据包要覆盖这个变量，不然 unpack 会因为校验和对不上而拒绝
export SKIP_PACK_SHA_CHECK="${SKIP_PACK_SHA_CHECK:-0}"                 # 1=跳过 sha256 校验（新包不知道校验和时应急用，正常别开）
export MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3-VL-2B-Instruct}"    # 输入②：底模本地目录 —— 每一轮训练永远从这里起，脚本不会自动指向任何 checkpoint
export THOR_COMMIT="8524eadda94df0ab2dbb2ef5a577e4d37c712897"          # 加载这批 Holodeck 房子必须是这个 commit build，release 5.0.0 不行
export N_SEEDS_PER_HOUSE="${N_SEEDS_PER_HOUSE:-4}"                     # 每栋房子渲几条 episode
export RENDER_PARALLEL="${RENDER_PARALLEL:-4}"                         # 渲染并发进程数(每栋一个进程,渲完即退)
export VAL_HOUSE_FRAC="${VAL_HOUSE_FRAC:-0.2}"                          # 房子级 train/val 切分比例(按场景族分层)
export CORPUS_TAG="${CORPUS_TAG:-hd77}"                                # 本轮入库房子打什么标签（多轮/多臂实验建议每轮换一个，如 D_round1/D_round2/R_round1）
export CORPUS_TAGS_INCLUDE="${CORPUS_TAGS_INCLUDE:-$CORPUS_TAG}"       # 本轮训练用哪些标签的房子（冒号分隔，累计轮次就把历史标签都列上，如 D_round1:D_round2）
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-navforge_repro_$(date +%Y-%m-%d)}"  # 每轮训练必须换一个新名字——它同时决定 checkpoint 目录，重名=可能被当成续训
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-$WORK/CG-DATA-HD-train}"      # 训练读这里——想用"简单指定路径"喂新数据，改这个（和下面 VAL_DATA_DIR）就够
export VAL_DATA_DIR="${VAL_DATA_DIR:-$WORK/CG-DATA-HD-val}"
export TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-20}"                        # 复现/冒烟先给小值；正式放量按 §6 说明改大+套 wall-clock 看门狗
export ROLLOUT_N="${ROLLOUT_N:-5}"                                     # GRPO 组内轨迹数，红线：别为省显存降
export N_GPUS="${N_GPUS:-2}"
export CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
export SAVE_FREQ="${SAVE_FREQ:-5}"
export VAL_FREQ="${VAL_FREQ:-5}"
export TRAIN_WATCHDOG_MAX_HOURS="${TRAIN_WATCHDOG_MAX_HOURS:-20}"          # 只用于 train_watchdog 阶段：wall-clock 硬上限
export TRAIN_WATCHDOG_MAX_RESTARTS="${TRAIN_WATCHDOG_MAX_RESTARTS:-3}"     # 崩溃自动重启次数上限
export TRAIN_WATCHDOG_CHECK_INTERVAL_SEC="${TRAIN_WATCHDOG_CHECK_INTERVAL_SEC:-300}"
export TRAIN_WATCHDOG_STALL_MINUTES="${TRAIN_WATCHDOG_STALL_MINUTES:-30}"  # 日志超过这么久没更新只报警不杀
export TRAIN_WATCHDOG_GRACE_PERIOD_SEC="${TRAIN_WATCHDOG_GRACE_PERIOD_SEC:-120}"

mkdir -p "$WORK" "$WORK/logs" "$WORK/logs/render"
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

log() { echo -e "\n[$(date +%H:%M:%S)] === $* ===\n"; }

# ---------------------------- envs：两个 conda 环境 ----------------------------
stage_envs() {
  log "envs · 渲染 env thor-render(py3.10)"
  conda create -n thor-render python=3.10 -y || true
  conda activate thor-render
  pip install -r "$NAVFORGE/requirements-thor-env.txt"
  pip uninstall -y ai2thor || true
  pip install --extra-index-url https://ai2thor-pypi.allenai.org \
      "ai2thor==0+${THOR_COMMIT}"
  conda deactivate

  log "envs · 训练 env szxnzero(py3.9)"
  conda create -n szxnzero python=3.9 -y || true
  conda activate szxnzero
  pip install -r "$SAGE_ROOT/Evolution/requirements.txt"
  pip install "transformers==4.57.0"   # 踩坑 pin，见 constraints_szxnzero.txt
  conda deactivate
  log "envs done"
}

# ---------------------------- unpack：解包+校验数据包 ----------------------------
stage_unpack() {
  log "unpack · 校验场景包"
  if [ "$SKIP_PACK_SHA_CHECK" = "1" ]; then
    echo "  SKIP_PACK_SHA_CHECK=1，跳过校验和核对（换新数据包且还不知道 sha256 时用）"
  else
    local got
    got="$(sha256sum "$PACK_TAR" | awk '{print $1}')"
    if [ "$got" != "$PACK_SHA256" ]; then
      echo "!! sha256 不匹配：期望 $PACK_SHA256，实际 $got —— 停下，别继续" >&2
      echo "   换了新数据包？用 export PACK_SHA256=\$got 或 export SKIP_PACK_SHA_CHECK=1" >&2
      exit 1
    fi
  fi
  tar xzf "$PACK_TAR" -C "$WORK"
  conda activate thor-render
  ( cd "$WORK/navforge_upload" && python -m tools.scene_pack check --pack . )
  conda deactivate
  log "期望输出: PASS · 77 scenes · 1073 assets · 0 missing · 0 tampered"
  [ -d "$MODEL_PATH" ] || { echo "!! 底模目录不存在: $MODEL_PATH —— 先拷/下载 Qwen3-VL-2B-Instruct" >&2; exit 1; }
}

# ---------------------------- patch：打两个必打的 SAGE 补丁 ----------------------------
stage_patch() {
  log "patch · 打 SAGE 补丁（不打，训练要么结论作废要么 step0 就崩）"
  for p in 0001-sage-navdataset-global-choice-index 0002-sage-ray-trainer-save-step-freq; do
    local pf="$NAVFORGE/patches/${p}.patch"
    if patch -p1 -N --dry-run -d "$SAGE_ROOT_PARENT" < "$pf" >/dev/null 2>&1; then
      patch -p1 -d "$SAGE_ROOT_PARENT" < "$pf"
      echo "  applied: $p"
    else
      echo "  $p 已应用或不适用，跳过"
    fi
  done
  grep -n "choice_index" "$SAGE_ROOT/Evolution/verl/utils/nav_dataset.py" | head -1
  grep -n "save_step_freq" "$SAGE_ROOT/Evolution/verl/trainer/ray_trainer.py" && \
    { echo "!! 0002 补丁貌似没生效（save_step_freq 仍存在）" >&2; exit 1; } || echo "  0002 校验通过"
}

# ---------------------------- corpus：房子入库 ----------------------------
stage_corpus() {
  log "corpus · 房子入库（内容寻址，只从 corpus list 取，不许直接 glob 目录），本轮标签=$CORPUS_TAG"
  conda activate thor-render
  cd "$NAVFORGE/code"
  python -m tools.stage_a.corpus --root "$CORPUS" add \
      "$WORK"/navforge_upload/scenes/*.json --tag "$CORPUS_TAG"
  python -m tools.stage_a.corpus --root "$CORPUS" verify
  local n
  n=$(python -m tools.stage_a.corpus --root "$CORPUS" list --tag "$CORPUS_TAG" | wc -l)
  echo "corpus houses tagged $CORPUS_TAG: $n"
  conda deactivate
}

# ---------------------------- 房子 train/val 切分（按场景族分层，不整族划） ----------------------------
_gen_house_split() {
python3 - <<'PY'
import json, os, random, hashlib

work = os.environ["WORK"]
corpus = os.environ["CORPUS"]
val_frac = float(os.environ["VAL_HOUSE_FRAC"])
tags_include = set(t for t in os.environ.get("CORPUS_TAGS_INCLUDE", "").split(":") if t)

man = [json.loads(l) for l in open(os.path.join(corpus, "manifest.jsonl"), encoding="utf-8")]
if tags_include:
    man = [r for r in man if r.get("tag") in tags_include]
print(f"corpus 里符合 CORPUS_TAGS_INCLUDE={sorted(tags_include)} 的房子: {len(man)} 条")
# src 文件名前缀(farm_/initial_/...)当场景族；同一 hash 只留一条
by_hash = {}
for r in man:
    by_hash[r["hash"]] = os.path.basename(r.get("src", "")).split("_")[0] or "unknown"

families = {}
for h, fam in by_hash.items():
    families.setdefault(fam, []).append(h)

rng = random.Random(20260813)
train, val = [], []
for fam, hashes in families.items():
    hashes = sorted(hashes)
    rng.shuffle(hashes)
    n_val = max(1, round(len(hashes) * val_frac)) if len(hashes) > 1 else 0
    val += hashes[:n_val]
    train += hashes[n_val:]

out = {"train": sorted(train), "val": sorted(val), "families": {k: len(v) for k, v in families.items()}}
with open(os.path.join(work, "house_split.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print(f"train={len(train)} val={len(val)} families={out['families']}")
PY
}

# ---------------------------- render：渲 CG-DATA ----------------------------
_render_one() {
  # 参数: house_json|out_root|seed|scene_id
  IFS='|' read -r HOUSE_PATH OUT_ROOT SEED SCENE_ID <<< "$1"
  local LOG="$WORK/logs/render/${SCENE_ID}_seed${SEED}.log"
  local run_once
  run_once() {
    timeout 240 python3 -m tools.stage_a.thor_render_poses \
      --house "$HOUSE_PATH" --corpus "$CORPUS" \
      --commit-id "$THOR_COMMIT" \
      --objaverse-dir "$WORK/navforge_upload/assets" \
      --fov 120 --width 512 --height 512 \
      --platform cloudrendering \
      --out-root "$OUT_ROOT" --render --seed "$SEED" \
      --scene-id "$SCENE_ID" > "$LOG" 2>&1
  }
  if run_once; then echo "OK   $SCENE_ID seed=$SEED"
  elif run_once; then echo "OK   $SCENE_ID seed=$SEED (retry)"
  else echo "FAIL $SCENE_ID seed=$SEED : $(tail -3 "$LOG" | tr '\n' ' ')"; fi
}
export -f _render_one

stage_render() {
  log "render · 生成 train/val 房子切分"
  _gen_house_split

  log "render · 生成渲染任务列表（输出目录名必须含 CG-DATA，见 §4 硬约定）"
  for d in "$TRAIN_DATA_DIR" "$VAL_DATA_DIR"; do
    case "$(basename "$d")" in *CG-DATA*) ;; *)
      echo "!! $d 的目录名不含 'CG-DATA'，SAGE 的读取器会静默走错分流（不报错、全部读错）——改名再跑" >&2
      exit 1 ;;
    esac
  done
  python3 - <<'PY' > "$WORK/render_tasks.txt"
import json, os
work = os.environ["WORK"]; corpus = os.environ["CORPUS"]
n_seeds = int(os.environ["N_SEEDS_PER_HOUSE"])
out_roots = {"train": os.environ["TRAIN_DATA_DIR"], "val": os.environ["VAL_DATA_DIR"]}
split = json.load(open(os.path.join(work, "house_split.json")))
for tag, houses in (("train", split["train"]), ("val", split["val"])):
    out_root = out_roots[tag]
    for h in houses:
        hp = os.path.join(corpus, "houses", h + ".json")
        for s in range(n_seeds):
            print(f"{hp}|{out_root}|{s}|{h}")
PY
  local n; n=$(wc -l < "$WORK/render_tasks.txt")
  echo "render tasks: $n"

  log "render · 跑渲染（并发 $RENDER_PARALLEL，一栋一进程，渲染时别同时训练）"
  conda activate thor-render
  cd "$NAVFORGE/code"
  xargs -a "$WORK/render_tasks.txt" -P "$RENDER_PARALLEL" -I{} bash -c '_render_one "$1"' _ {} \
      | tee "$WORK/logs/render_all.log"
  conda deactivate

  local n_ok n_fail
  n_ok=$(grep -c '^OK' "$WORK/logs/render_all.log" || true)
  n_fail=$(grep -c '^FAIL' "$WORK/logs/render_all.log" || true)
  echo "render done: OK=$n_ok FAIL=$n_fail (产量低于 ~800 条建议停下核查，别硬凑)"
}

# ---------------------------- postprocess：trim + force-split + 建索引 ----------------------------
stage_postprocess() {
  log "postprocess · 挪走起点即可见目标的 episode（不用探索就能蒙对，不参与训练）"
  python3 - <<'PY'
import json, os, shutil
work = os.environ["WORK"]
hold = os.path.join(work, "trimmed_visible_at_start")
roots = [os.environ["TRAIN_DATA_DIR"], os.environ["VAL_DATA_DIR"]]
n_moved = n_kept = 0
for root in roots:
    if not os.path.isdir(root):
        continue
    for eps_dir in sorted(os.listdir(root)):
        eps_path = os.path.join(root, eps_dir)
        if not os.path.isdir(eps_path):
            continue
        for seed_dir in sorted(os.listdir(eps_path)):
            seed_path = os.path.join(eps_path, seed_dir)
            json_path = os.path.join(seed_path, seed_dir + ".json")
            if not os.path.isfile(json_path):
                continue
            d = json.load(open(json_path, encoding="utf-8"))
            if d.get("goal_visible_at_start"):
                dest = os.path.join(hold, os.path.basename(root), eps_dir)
                os.makedirs(dest, exist_ok=True)
                shutil.move(seed_path, os.path.join(dest, seed_dir))
                n_moved += 1
            else:
                n_kept += 1
        if not os.listdir(eps_path):
            os.rmdir(eps_path)
print(f"moved={n_moved} kept={n_kept}")
PY

  log "postprocess · 建 split_index.jsonl（供闸门用）"
  python3 - "$WORK/split_index.jsonl" <<'PY'
import json, os, sys
work = os.environ["WORK"]
roots = [("train", os.environ["TRAIN_DATA_DIR"]), ("val", os.environ["VAL_DATA_DIR"])]
rows = []
for split, root in roots:
    if not os.path.isdir(root):
        continue
    for eps_dir in sorted(os.listdir(root)):
        eps_path = os.path.join(root, eps_dir)
        if not os.path.isdir(eps_path):
            continue
        for seed_dir in sorted(os.listdir(eps_path)):
            seed_path = os.path.join(eps_path, seed_dir)
            json_path = os.path.join(seed_path, seed_dir + ".json")
            if not os.path.isfile(json_path):
                continue
            d = json.load(open(json_path, encoding="utf-8"))
            rows.append({"split": split, "house_id": d.get("house_id"),
                         "objectgoal": d.get("objectgoal"), "eps_dir": eps_path})
out_path = sys.argv[1]
with open(out_path, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} rows -> {out_path}")
PY

  log "postprocess · 给目录改名，绕开 SAGE NavDataset 自己按 md5(eps_dir) 重切 train/val 的行为"
  python3 - <<'PY'
import hashlib, os
work = os.environ["WORK"]
THRESHOLD = 0.5  # 须与训练时 data.val_ratio 一致

def norm_hash(name):
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    return (h % 10000) / 10000.0

def force(root, want_is_val):
    n_ok = n_renamed = 0
    if not os.path.isdir(root):
        return 0, 0
    for eps_dir in sorted(os.listdir(root)):
        path = os.path.join(root, eps_dir)
        if not os.path.isdir(path):
            continue
        name = eps_dir
        tries = 0
        while (norm_hash(name) < THRESHOLD) != want_is_val:
            tries += 1
            name = f"{eps_dir}__r{tries}"
            if tries > 10000:
                raise RuntimeError(f"couldn't satisfy hash condition for {eps_dir}")
        if name != eps_dir:
            os.rename(path, os.path.join(root, name))
            n_renamed += 1
        n_ok += 1
    return n_ok, n_renamed

n_ok, n_ren = force(os.environ["TRAIN_DATA_DIR"], want_is_val=False)
print(f"train: {n_ok} eps, renamed {n_ren}")
n_ok, n_ren = force(os.environ["VAL_DATA_DIR"], want_is_val=True)
print(f"val: {n_ok} eps, renamed {n_ren}")
PY
}

# ---------------------------- gate：闸门，不过不许开训 ----------------------------
stage_gate() {
  log "gate · derive_facts split（闸门数必须由此算出，不许读手写汇总）"
  conda activate thor-render   # 只需 stdlib+numpy 级依赖，两个 env 都够用
  cd "$NAVFORGE/code"
  python -m tools.stage_a.derive_facts split \
      --index "$WORK/split_index.jsonl" --out "$WORK/split_facts.json"
  conda deactivate
  python3 - <<'PY'
import json, os, sys
f = json.load(open(os.path.join(os.environ["WORK"], "split_facts.json")))
checks = [
    ("disjoint==1", f.get("disjoint") == 1),
    ("n_val_houses>0", f.get("n_val_houses", 0) > 0),
    ("goal_balance_ok==1", f.get("goal_balance_ok") == 1),
    ("top_goal_share<=0.35", f.get("top_goal_share", 1) <= 0.35),
    ("contradictions==[]", f.get("contradictions") == []),
]
ok = True
for name, good in checks:
    print(("PASS " if good else "FAIL ") + name)
    ok &= good
if not ok:
    print("\n!! 闸门未过，停下，不要开训。看 split_facts.json 里哪条不满足。", file=sys.stderr)
    sys.exit(1)
print("\n闸门全过，可以训练。")
PY
}

# ---------------------------- 每轮训练前的保险丝：从裸模型起、不误接旧 checkpoint ----------------------------
# 设计要求（用户 2026-08-14 明确的实验协议）：π_N 必须是"场景集合"的纯函数——每一轮永远从
# 裸 $MODEL_PATH 重头训，绝不接着上一轮/上一次任何 checkpoint。这里只做结构性保证：
#   ① $MODEL_PATH 必须是个真的 HF 模型目录（有 config.json），不能手滑指向了某个 checkpoint
#   ② 本轮 checkpoint 目录（$WORK/checkpoints/$EXPERIMENT_NAME）必须是全新的、目前是空的——
#      同一个 EXPERIMENT_NAME 只能用一次；已经非空说明要么重名撞了要么就是想续跑同一轮
#      （续跑同一轮用 train_watchdog 自己的崩溃重启，不要重新调这个阶段）
_assert_fresh_round() {
  [ -f "$MODEL_PATH/config.json" ] || {
    echo "!! \$MODEL_PATH 不像一个 HF 模型目录（缺 config.json）: $MODEL_PATH" >&2
    echo "   每一轮必须从裸底模起，不能指向某个 checkpoint 目录。" >&2
    exit 1
  }
  local ckpt_dir="$WORK/checkpoints/$EXPERIMENT_NAME"
  if [ -d "$ckpt_dir" ] && [ -n "$(ls -A "$ckpt_dir" 2>/dev/null)" ]; then
    echo "!! checkpoint 目录已存在且非空: $ckpt_dir" >&2
    echo "   本流程要求『每轮从裸模型重头训，不接着任何 checkpoint』——同一个" >&2
    echo "   EXPERIMENT_NAME 只能用一次。换一个新的 EXPERIMENT_NAME 再跑这一轮；" >&2
    echo "   如果你是想续跑*同一轮*被打断的训练，那不是这个阶段的用途，去看" >&2
    echo "   train_watchdog 自己的崩溃自动重启（同一个 EXPERIMENT_NAME 内合法）。" >&2
    exit 1
  fi
  for d in "$TRAIN_DATA_DIR" "$VAL_DATA_DIR"; do
    [ -d "$d" ] || { echo "!! 训练数据目录不存在: $d（先 render/postprocess，或 merge 出这一轮的累计场景）" >&2; exit 1; }
  done
  echo "  保险丝检查通过：底模=$MODEL_PATH（有 config.json）｜ checkpoint 目录全新=$ckpt_dir"
  echo "  本轮训练数据：train=$TRAIN_DATA_DIR  val=$VAL_DATA_DIR"
}

# ---------------------------- train：GRPO 训练 ----------------------------
stage_train() {
  log "train · 启动 GRPO 训练（模型=$MODEL_PATH, reward=nav_v1.py, 实验名=$EXPERIMENT_NAME）"
  _assert_fresh_round
  conda activate szxnzero
  # ★ cwd 不能是 SAGE_ROOT/Evolution：`python -m` 会把 cwd 塞进 sys.path[0]，
  # SAGE_ROOT/Evolution/verl(没有 models/) 会抢在 pip 装的完整合并包前面被解析到。
  cd "$WORK"
  CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python3 -m verl.trainer.main \
    config="$SAGE_ROOT/Evolution/examples/config_low_mem.yaml" \
    data.train_files="$TRAIN_DATA_DIR" \
    data.val_files="$VAL_DATA_DIR" \
    data.val_ratio=0.5 \
    data.usage_ratio=1 \
    worker.actor.model.model_path="$MODEL_PATH" \
    worker.rollout.n="$ROLLOUT_N" \
    worker.reward.reward_function="$SAGE_ROOT/Evolution/examples/reward_function/nav_v1.py:compute_score" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.save_checkpoint_path="$WORK/checkpoints/$EXPERIMENT_NAME" \
    trainer.logger='[console]' \
    trainer.max_steps="$TRAIN_MAX_STEPS" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.val_freq="$VAL_FREQ" \
    2>&1 | tee "$WORK/logs/train.log"
  conda deactivate
  log "训练结束（或达到 max_steps）。输出模型在：$WORK/checkpoints/$EXPERIMENT_NAME/global_step_*/actor"
  echo "steps_completed 请从上面 verl 真实输出 / checkpoint_tracker.json 取，不要手写。"
}

# ---------------------------- train_watchdog：生产用后台看门狗训练 ----------------------------
# 与 stage_train 的区别：stage_train 前台跑固定 max_steps，跑完/中断就结束，适合冒烟。
# 这是本机跑正式规模训练实际用的方式——max_steps 给到 100000，真正的停止时机由
# wall-clock 上限（TRAIN_WATCHDOG_MAX_HOURS）决定；训练进程崩了自动重启（封顶
# TRAIN_WATCHDOG_MAX_RESTARTS 次，靠 verl 的 find_last_checkpoint=true 从最新 checkpoint 续训）；
# 全程往 $WORK/watchdog_status.txt（覆盖式快照）+ $WORK/watchdog_report.log（追加式时间线）写人话。
# ★ 本阶段后台启动 watchdog 后立刻返回，不阻塞、不等训练结束——不要把它接进 `all` 顺序执行链。
stage_train_watchdog() {
  log "train_watchdog · 生成看门狗脚本 -> $WORK/train_watchdog.sh（实验名=$EXPERIMENT_NAME）"
  _assert_fresh_round
  cat > "$WORK/train_watchdog.sh" <<EOF
#!/usr/bin/env bash
set -u
export NAVFORGE="$NAVFORGE"
export WORK="$WORK"
export SAGE_ROOT="$SAGE_ROOT"
export CORPUS="$CORPUS"

MAX_HOURS=$TRAIN_WATCHDOG_MAX_HOURS
MAX_RESTARTS=$TRAIN_WATCHDOG_MAX_RESTARTS
CHECK_INTERVAL_SEC=$TRAIN_WATCHDOG_CHECK_INTERVAL_SEC
STALL_MINUTES=$TRAIN_WATCHDOG_STALL_MINUTES
GRACE_PERIOD_SEC=$TRAIN_WATCHDOG_GRACE_PERIOD_SEC

EXPERIMENT_NAME=$EXPERIMENT_NAME
CKPT_DIR="\$WORK/checkpoints/\$EXPERIMENT_NAME"
TRAIN_LOG="\$WORK/logs/train_watchdog_run.log"
STATUS_FILE="\$WORK/watchdog_status.txt"
REPORT_LOG="\$WORK/watchdog_report.log"
STOP_FILE="\$WORK/STOP_TRAINING"
PIDFILE="\$WORK/train_watchdog.pid"

mkdir -p "\$WORK/logs" "\$CKPT_DIR"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
report() { echo "[\$(ts)] \$*" | tee -a "\$REPORT_LOG"; }

write_status() {
    local phase="\$1"
    local now_ts elapsed_h last_step last_reward last_log_age_min proc_alive
    now_ts=\$(date +%s)
    elapsed_h=\$(awk -v s="\$START_TS" -v n="\$now_ts" 'BEGIN{printf "%.2f", (n-s)/3600}')
    last_step="unknown"; last_reward="unknown"
    if [ -f "\$CKPT_DIR/checkpoint_tracker.json" ]; then
        last_step=\$(python3 -c "import json;print(json.load(open('\$CKPT_DIR/checkpoint_tracker.json')).get('last_global_step','unknown'))" 2>/dev/null || echo unknown)
        last_reward=\$(python3 -c "import json;print(json.load(open('\$CKPT_DIR/checkpoint_tracker.json')).get('best_val_reward_score','unknown'))" 2>/dev/null || echo unknown)
    fi
    local live_step="unknown"
    if [ -f "\$TRAIN_LOG" ]; then
        live_step=\$(grep -oP 'Running step \d+:\s+\d+%\|.*?\|\s*\K[\d.]+(?=/[\d.]+)' "\$TRAIN_LOG" 2>/dev/null | tail -1)
        [ -z "\$live_step" ] && live_step="unknown"
    fi
    if [ -f "\$TRAIN_LOG" ]; then
        last_log_age_min=\$(awk -v m="\$(stat -c %Y "\$TRAIN_LOG" 2>/dev/null || echo 0)" -v n="\$now_ts" 'BEGIN{printf "%.1f", (n-m)/60}')
    else
        last_log_age_min="n/a"
    fi
    if [ -n "\${TRAIN_PID:-}" ] && kill -0 "\$TRAIN_PID" 2>/dev/null; then
        proc_alive="yes (pid \$TRAIN_PID)"
    else
        proc_alive="no"
    fi
    cat > "\$STATUS_FILE" <<STATUS
NavForge GRPO 训练守护进程 · 状态快照
更新时间: \$(ts)
阶段: \$phase

已运行: \${elapsed_h} 小时 / 上限 \${MAX_HOURS} 小时
重启次数: \${RESTART_COUNT} / \${MAX_RESTARTS}

checkpoint_tracker.json 里的确认进度（最权威，来自真实存盘）:
  last_global_step   = \${last_step}
  best_val_reward     = \${last_reward}

当前训练日志里的实时进度条（仅供参考，不是最终数字）:
  step ≈ \${live_step}

训练进程存活: \${proc_alive}
训练日志最后更新: \${last_log_age_min} 分钟前

日志: \$TRAIN_LOG
checkpoint 目录: \$CKPT_DIR
手动叫停: touch \$STOP_FILE
STATUS
}

launch_training() {
    report "启动/重启训练（第 \$RESTART_COUNT 次重启，若 >0 则从最新 checkpoint 续训）"
    source "\$(conda info --base)/etc/profile.d/conda.sh"
    conda activate szxnzero
    cd "\$WORK"
    setsid env CUDA_VISIBLE_DEVICES=$CUDA_DEVICES python3 -m verl.trainer.main \\
        config="\$SAGE_ROOT/Evolution/examples/config_low_mem.yaml" \\
        data.train_files="$TRAIN_DATA_DIR" \\
        data.val_files="$VAL_DATA_DIR" \\
        data.val_ratio=0.5 \\
        data.usage_ratio=1 \\
        worker.actor.model.model_path=$MODEL_PATH \\
        worker.rollout.n=$ROLLOUT_N \\
        worker.reward.reward_function="\$SAGE_ROOT/Evolution/examples/reward_function/nav_v1.py:compute_score" \\
        trainer.n_gpus_per_node=$N_GPUS \\
        trainer.experiment_name="\$EXPERIMENT_NAME" \\
        trainer.save_checkpoint_path="\$CKPT_DIR" \\
        trainer.logger='[console]' \\
        trainer.max_steps=100000 \\
        trainer.save_freq=$SAVE_FREQ \\
        trainer.val_freq=$VAL_FREQ \\
        >> "\$TRAIN_LOG" 2>&1 &
    TRAIN_PID=\$!
    TRAIN_PGID=\$TRAIN_PID
    report "训练进程已启动：pid=\$TRAIN_PID"
}

stop_training_gracefully() {
    local reason="\$1"
    report "触发停止：\$reason"
    if [ -n "\${TRAIN_PID:-}" ] && kill -0 "\$TRAIN_PID" 2>/dev/null; then
        report "向进程组 -\$TRAIN_PGID 发 SIGTERM，等最多 \${GRACE_PERIOD_SEC}s 优雅退出"
        kill -TERM "-\$TRAIN_PGID" 2>/dev/null
        local waited=0
        while kill -0 "\$TRAIN_PID" 2>/dev/null && [ "\$waited" -lt "\$GRACE_PERIOD_SEC" ]; do
            sleep 5; waited=\$((waited + 5))
        done
        if kill -0 "\$TRAIN_PID" 2>/dev/null; then
            report "优雅退出超时，SIGKILL 进程组 -\$TRAIN_PGID"
            kill -KILL "-\$TRAIN_PGID" 2>/dev/null
        fi
    fi
}

final_report() {
    local outcome="\$1" last_step last_reward elapsed_h
    last_step="unknown"; last_reward="unknown"
    if [ -f "\$CKPT_DIR/checkpoint_tracker.json" ]; then
        last_step=\$(python3 -c "import json;print(json.load(open('\$CKPT_DIR/checkpoint_tracker.json')).get('last_global_step','unknown'))" 2>/dev/null || echo unknown)
        last_reward=\$(python3 -c "import json;print(json.load(open('\$CKPT_DIR/checkpoint_tracker.json')).get('best_val_reward_score','unknown'))" 2>/dev/null || echo unknown)
    fi
    elapsed_h=\$(awk -v s="\$START_TS" -v n="\$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}')
    report "================ 最终报告 ================"
    report "结束原因: \$outcome"
    report "总运行时长: \${elapsed_h} 小时"
    report "重启次数: \$RESTART_COUNT / \$MAX_RESTARTS"
    report "steps_completed（来自 checkpoint_tracker.json，非手写）: \$last_step"
    report "best_val_reward_score: \$last_reward"
    report "checkpoint 目录: \$CKPT_DIR"
    report "============================================"
    write_status "已结束：\$outcome"
}

cleanup_and_exit() {
    stop_training_gracefully "watchdog 自身收到退出信号"
    final_report "watchdog 被信号终止"
    rm -f "\$PIDFILE"
    exit 0
}
trap cleanup_and_exit SIGTERM SIGINT

echo \$\$ > "\$PIDFILE"
START_TS=\$(date +%s)
RESTART_COUNT=0
report "================ 训练守护进程启动 ================"
report "上限: \${MAX_HOURS} 小时 ｜ 最多重启 \${MAX_RESTARTS} 次 ｜ 每 \${CHECK_INTERVAL_SEC}s 查一次"
report "实验名: \$EXPERIMENT_NAME ｜ checkpoint 目录: \$CKPT_DIR"
rm -f "\$STOP_FILE"

launch_training
write_status "运行中"

while true; do
    sleep "\$CHECK_INTERVAL_SEC"
    now_ts=\$(date +%s)
    elapsed_h=\$(awk -v s="\$START_TS" -v n="\$now_ts" 'BEGIN{printf "%.3f", (n-s)/3600}')

    if [ -f "\$STOP_FILE" ]; then
        stop_training_gracefully "检测到 \$STOP_FILE（人工叫停）"
        final_report "人工叫停（STOP_TRAINING 文件）"
        rm -f "\$STOP_FILE" "\$PIDFILE"
        exit 0
    fi

    if awk -v e="\$elapsed_h" -v m="\$MAX_HOURS" 'BEGIN{exit !(e>=m)}'; then
        stop_training_gracefully "达到 \${MAX_HOURS} 小时上限"
        final_report "达到时间上限"
        rm -f "\$PIDFILE"
        exit 0
    fi

    if [ -n "\${TRAIN_PID:-}" ] && kill -0 "\$TRAIN_PID" 2>/dev/null; then
        write_status "运行中"
        continue
    fi

    report "⚠ 训练进程 \$TRAIN_PID 已退出（非正常，max_steps 远未到）"
    if [ -f "\$CKPT_DIR/experiment_errors.jsonl" ]; then
        report "最近一次错误记录: \$(tail -1 "\$CKPT_DIR/experiment_errors.jsonl")"
    fi

    if [ "\$RESTART_COUNT" -ge "\$MAX_RESTARTS" ]; then
        report "★★ 重启次数已达上限 \${MAX_RESTARTS}，不再自动重启——需要人工介入排查 ★★"
        final_report "崩溃且超过重启上限，已停止（需要人工排查）"
        rm -f "\$PIDFILE"
        exit 1
    fi

    RESTART_COUNT=\$((RESTART_COUNT + 1))
    report "自动重启（\$RESTART_COUNT/\$MAX_RESTARTS），依赖 find_last_checkpoint 续训"
    launch_training
    write_status "崩溃后自动重启"
done
EOF
  chmod +x "$WORK/train_watchdog.sh"

  log "train_watchdog · 后台启动看门狗（脱离终端，跑到 ${TRAIN_WATCHDOG_MAX_HOURS}h 上限或人工叫停为止）"
  rm -f "$WORK/STOP_TRAINING"
  nohup setsid bash "$WORK/train_watchdog.sh" > "$WORK/watchdog_stdout.log" 2>&1 < /dev/null &
  disown 2>/dev/null || true
  sleep 2
  echo "watchdog 已在后台启动（pid 见 $WORK/train_watchdog.pid），本调用立即返回，不阻塞后续阶段。"
  echo "监控:  cat $WORK/watchdog_status.txt   /   tail -f $WORK/watchdog_report.log"
  echo "叫停:  touch $WORK/STOP_TRAINING"
}

# ---------------------------- merge：累计多轮场景到一个训练目录（符号链接，不重渲不复制） ----------------------------
# 用于"π_N = 裸模型在【累计到第N轮的全部场景】上训"这种设计：每轮只渲新增的场景，
# 用这个阶段把之前所有轮次 + 本轮的 CG-DATA 目录合并成一个目录，再指给 stage_train 的
# TRAIN_DATA_DIR/VAL_DATA_DIR。用符号链接，原始渲染产物不挪不copy，省磁盘。
# 用法：
#   MERGE_SRC="轮1的train目录:轮2的train目录" MERGE_OUT="$WORK/rounds/D/r2/CG-DATA-train" \
#     bash navforge_pipeline.sh merge
stage_merge() {
  : "${MERGE_SRC:?必须设置 MERGE_SRC（冒号分隔的源目录列表，按轮次顺序列出要累计的所有来源）}"
  : "${MERGE_OUT:?必须设置 MERGE_OUT（合并后的输出目录，目录名必须含 CG-DATA）}"
  case "$(basename "$MERGE_OUT")" in *CG-DATA*) ;; *)
    echo "!! MERGE_OUT 目录名不含 'CG-DATA'：$MERGE_OUT —— SAGE 读取器会静默走错分流" >&2
    exit 1 ;;
  esac
  log "merge · 把 MERGE_SRC 里的来源目录用符号链接合并进 $MERGE_OUT"
  mkdir -p "$MERGE_OUT"
  local idx=0 src tag eps name n=0
  local IFS=':'
  for src in $MERGE_SRC; do
    idx=$((idx + 1))
    [ -d "$src" ] || { echo "!! 源目录不存在: $src" >&2; exit 1; }
    tag="src$(printf '%02d' "$idx")_$(basename "$(dirname "$src")")_$(basename "$src")"
    for eps in "$src"/*/; do
      [ -d "$eps" ] || continue
      name="${tag}__$(basename "$eps")"
      ln -s "$(realpath "$eps")" "$MERGE_OUT/$name" 2>/dev/null && n=$((n + 1))
    done
  done
  echo "merged $n episode dirs -> $MERGE_OUT"
  echo "接下来对 $MERGE_OUT 跑一遍 postprocess 的『改名绕开 SAGE 自切分』那步（把 TRAIN_DATA_DIR/VAL_DATA_DIR 指到这里再跑 postprocess/gate），再进 train。"
}

# ---------------------------- 入口 ----------------------------
case "${1:-all}" in
  envs)         stage_envs ;;
  unpack)       stage_unpack ;;
  patch)        stage_patch ;;
  corpus)       stage_corpus ;;
  render)       stage_render ;;
  postprocess)  stage_postprocess ;;
  gate)         stage_gate ;;
  train)        stage_train ;;
  train_watchdog) stage_train_watchdog ;;
  merge)        stage_merge ;;
  all)
    stage_envs
    stage_unpack
    stage_patch
    stage_corpus
    stage_render
    stage_postprocess
    stage_gate
    stage_train
    ;;
  *)
    echo "用法: $0 {envs|unpack|patch|corpus|render|postprocess|gate|train|train_watchdog|merge|all}" >&2
    exit 1
    ;;
esac
