#!/bin/bash
# ─────────────────────────────────────────────────────────────
# train.sh — GRPO 训一个臂，或两臂同时训
#
#   bin/train.sh D            # 只训 D，用 GPU_TRAIN 的全部卡
#   bin/train.sh R
#   bin/train.sh both         # ★ D/R 同时训，GPU_TRAIN 的卡对半分
#
#   数据读  data/arm_<臂><ITER>/CG-DATA-HD-<臂>-{train,val}/
#   产出落  runs/<RUN>/ckpt/pi<臂>/
#
# 可用环境变量覆盖：
#   ITER=1            迭代号（决定读 arm_D1 还是 arm_D2）
#   MAX_STEPS=55      名义步数上限
#   TARGET_EFF=6.0    ★ 累计有效步数目标，两臂靠它停 ⇒ 梯度预算一致
#   CFG=<路径>        训练 yaml，默认 $SAGE_SRC/Evolution/examples/config_low_mem.yaml
#   SEED=47
#   SAVE_FREQ=0        每多少名义步存一次 checkpoint（0=只存最后）
#   SAVE_LIMIT=2       ★ 训练过程中盘上只留最新这么多份，其余自动删
#   MAX_TRY_MAKE_BATCH=60  ★ 覆盖 yaml 里写死的 20（config.py 改默认值不生效的教训）
#   EXTRA_ARGS="k=v k2=v2"    透传任意额外 verl 参数覆盖，空格分隔
#   ONLINE_FILTERING=false ★ 默认 false（对齐 SAGE 参照运行）。true 才有
#                             effective_group_rate，但会因丢弃零方差组而早停/崩溃
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

ARM="${1:?用法: bin/train.sh <D|R|both>}"
ITER="${ITER:-1}"
MAX_STEPS="${MAX_STEPS:-55}"
# TARGET_EFF：有效步数闸门。设 off / 0 / 空 = 关闭（训到 MAX_STEPS 或无梯度早停为止）。
# ⚠ 关闭后两臂不再等预算 —— 必须靠 SAVE_FREQ 存足够密的 checkpoint，
#   评测时按 cum_effective_steps 事后配对，才能还原等预算比较。
TARGET_EFF="${TARGET_EFF-6.0}"
# SAVE_FREQ：每多少名义步存一次 checkpoint。0 = 只存最后（verl 默认）。
# ★ 2026-08-24：改为默认 5，与 val 评估频率一致，确保能选到 best checkpoint。
#   SAGE 的 checkpoint_manager 会自动保留 val reward 最高的 best_global_step，
#   但前提是中间有 checkpoint 可选 —— SAVE_FREQ=0 只存最后一步，无法选中间的 best。
SAVE_FREQ="${SAVE_FREQ:-5}"
# ★ 2026-08-24（PI 严重 bug 报告，连报 3 次）：训练过程中盘上只许留最新的
#   SAVE_LIMIT 份 checkpoint，其余训练自己动手删，不等 prune_ckpt.sh 事后清。
#   起因：r2b 为了保住「能力何时退化」的完整轨迹，把 disable_save_limit 打开，
#   SAVE_FREQ=20 时 300 步 = 15 份权重+优化器状态，一份 checkpoint（权重+optim）
#   常在 10~15 GB，几步就能把盘撑爆——这是那次决定遗留的真代价，现在改。
# ★ 用 verl **原生**的 save_limit 机制（checkpoint_manager.py:remove_obsolete_ckpt），
#   不是自己写监控脚本去 rm -rf：那样得处理"正在写的 checkpoint 会不会被删掉"的
#   竞态，而原生机制是在 `_save_checkpoint()` 里**同步**执行——先删旧的、
#   再写新的，同一个进程里顺序发生，没有竞态。
#   ★ 2026-08-24：SAGE 的 checkpoint_manager 已实现自动保留 best checkpoint 的机制：
#     - ray_trainer.py:326-328：如果 val_reward_score > best_val_reward_score，更新 best_global_step
#     - checkpoint_manager.py:159：remove_obsolete_ckpt 会跳过 best_global_step，不删除它
#     - checkpoint_tracker.json：记录 best_global_step 和 best_val_reward_score
#   所以 save_limit=2 时，盘上恒为 2 份：当前这份 + best_global_step（如果不同）。
#   eval.sh 会优先读 checkpoint_tracker.json 中的 best_global_step，确保评测用的是 val reward 最高的模型。
SAVE_LIMIT="${SAVE_LIMIT:-2}"
# ★ 2026-08-24：MAX_TRY_MAKE_BATCH 覆盖 yaml 里写死的 max_try_make_batch。
#   起因：config.py 的 dataclass 默认值曾从 20 改到 60（未走补丁流程的改动），
#   但 examples/config_low_mem.yaml 里**显式写着 max_try_make_batch: 20**——
#   OmegaConf 合并时 yaml 显式值优先于 dataclass 默认值，那次改动**从没生效过**。
#   实测：撞 RuntimeError 时报的仍是 20，不是 60。
#   ⇒ 不再改 config.py 或 yaml 源码，直接从命令行传，覆盖优先级最高、最不会被
#   悄悄压回去，也不再需要把这条算进"SAGE 未走补丁流程的改动"清单里。
#   -1 = 不限（谨慎用：数据真的学完时会一直重试到 max_steps，不会提前退出）。
MAX_TRY_MAKE_BATCH="${MAX_TRY_MAKE_BATCH:-}"
# ★ EXTRA_ARGS：透传任意额外的 verl CLI 覆盖，空格分隔多个 key=value。
#   之前只在对话里口头提过这个名字，从没真正接进脚本——这次一起补上。
EXTRA_ARGS="${EXTRA_ARGS:-}"
# ★ 2026-08-24：ONLINE_FILTERING 默认改成 false，和 SAGE 参照运行对齐。
#   证据（784 步健康参照 vs 我们 7 步崩溃，两边 experiment_config.json 直接 diff）：
#       algorithm.online_filtering    参照: False        我们: True
#   开着它 ⇒ 组内奖励零方差的 group 会被**丢弃**；方差一塌陷就无组可用，
#   撞 max_try_make_batch 直接 RuntimeError 崩掉（实测 step 7）。
#   关掉它 ⇒ 零方差的组只是不贡献梯度，训练照常往下走 —— 参照运行就是这样
#   平稳跑完 784 步的（它的 effective_group_rate 784 步全是 None，压根不算这个数）。
#   ⚠ 代价：补丁 0008/0018 的 effective_group_rate / cum_effective_steps 不再有数，
#     TARGET_EFF 那道闸门随之失效（那是我们自己加的度量，不是训练必需）。
#     要恢复「按有效步数对齐两臂梯度预算」的能力时，再显式设 ONLINE_FILTERING=true。
ONLINE_FILTERING="${ONLINE_FILTERING:-false}"
SEED="${SEED:-47}"

# 训练 yaml。示例脚本用 examples/config_low_mem.yaml（相对 Evolution/），
# 这里一律用绝对路径，免得依赖 cwd。
CFG="${CFG:-$SAGE_SRC/Evolution/examples/config_low_mem.yaml}"
[ -f "$CFG" ] || die "缺训练配置: ${CFG}（用 CFG=<路径> 覆盖）"

# ---------------------------------------------------------------- 数据路径
# ⚠ 不用 $(...) 回传 —— 子 shell 里的 die 只退出子 shell，主流程会带着空路径继续跑。
#   这里改成写全局变量 TR / VA，die 才真的能拦住。
arm_dir() {   # $1=臂 → 设置全局 TR / VA
    local a="$1"
    local base="$ROOT/data/arm_${a}${ITER}"
    TR="$base/CG-DATA-HD-${a}-train"
    VA="$base/CG-DATA-HD-${a}-val"
    for d in "$TR" "$VA"; do
        # ⚠ 变量一律加花括号：紧跟全角标点时，bash 会把那个字节当成变量名的一部分
        [ -d "${d}" ] || die "缺训练数据: ${d}（ITER=${ITER}，目录名形如 data/arm_${a}<迭代号>/CG-DATA-HD-${a}-train）"
        # data_loader.py 靠路径里的 CG-DATA 分流到 NavDataset；
        # 不含它会走错读取器 —— 照样吐样本，但全是错的
        case "$d" in *CG-DATA*) ;; *) die "路径里没有 CG-DATA，读取器会分流错: $d" ;; esac
    done
}

# ---------------------------------------------------------------- 起一个臂
run_arm() {   # $1=臂  $2=CUDA_VISIBLE_DEVICES  $3=n_gpus  $4=前台/后台(fg|bg)
    local a="$1" gpus="$2" ngpu="$3" mode="$4"
    arm_dir "$a"          # 设置 TR / VA；缺数据会在这里 die
    local out="$RUN_DIR/ckpt/pi${a}"
    mkdir -p "$out" "$RUN_DIR/logs"

    log "arm=$a gpus=$gpus n_gpus=$ngpu seed=$SEED max_steps=$MAX_STEPS target_eff=${TARGET_EFF:-off} save_freq=$SAVE_FREQ online_filtering=$ONLINE_FILTERING"
    log "  train $TR"
    log "  val   $VA"

    # ★ 六个必须显式传的：
    #   online_filtering  —— 现在由 $ONLINE_FILTERING 控制，**默认 false**（对齐 SAGE）。
    #                        设 true 时 0008/0018 的计数才会有数（那些计数整个包在
    #                        `if online_filtering:` 里），但同时零方差 group 会被丢弃，
    #                        方差塌陷时会撞 max_try_make_batch 崩溃 —— 见变量处的说明。
    #   n_gpus_per_node   —— yaml 默认 8，本机没有 8 张卡。
    #   trainer.max_steps —— 注意是 trainer 下的，不是 worker.actor.optim 下的：
    #                        OptimConfig 只有 training_steps 且 init=False（自动算），
    #                        传 worker.actor.optim.max_steps 会 ConfigKeyError。
    #   logger            —— 默认 ("console","wandb")，**不含 file**。没有 file ⇒
    #                        不写 experiment_log.jsonl ⇒ 有效步数全程无从监控。
    #   target_effective_steps —— 两臂靠它停，这是 ③ 判据的前提。
    #   两个 seed         —— 两臂必须相同，唯一变量只能是数据。
    local cmd=(
        "$PY_TRAIN" -m verl.trainer.main
        config="$CFG"
        data.train_files="$TR"
        data.val_files="$VA"
        data.usage_ratio=1
        data.val_ratio=0.2
        data.seed="$SEED"
        worker.actor.model.model_path="$BASE_MODEL"
        worker.rollout.seed="$SEED"
        trainer.max_steps="$MAX_STEPS"
        algorithm.online_filtering="$ONLINE_FILTERING"
        trainer.n_gpus_per_node="$ngpu"
        trainer.logger='[console,file]'
        trainer.experiment_name="pi${a}"
        trainer.save_checkpoint_path="$out"
        trainer.total_epochs=5
    )
    case "$TARGET_EFF" in
        ""|0|off|OFF|none) log "  有效步数闸门：关闭（训到 max_steps 或无梯度早停）" ;;
        *) cmd+=( trainer.target_effective_steps="$TARGET_EFF" ) ;;
    esac
    [ "$SAVE_FREQ" -gt 0 ] 2>/dev/null && {
        cmd+=( trainer.save_freq="$SAVE_FREQ" trainer.save_limit="$SAVE_LIMIT" )
        log "  每 ${SAVE_FREQ} 步存一次 checkpoint（训练自动清理，盘上恒留 ${SAVE_LIMIT} 份）"
    }
    if [ -n "$MAX_TRY_MAKE_BATCH" ]; then
        cmd+=( trainer.max_try_make_batch="$MAX_TRY_MAKE_BATCH" )
        log "  max_try_make_batch=${MAX_TRY_MAKE_BATCH}（命令行覆盖，yaml 里写的 20 不生效）"
    fi
    if [ -n "$EXTRA_ARGS" ]; then
        # shellcheck disable=SC2206
        local extra=($EXTRA_ARGS)
        cmd+=( "${extra[@]}" )
        log "  EXTRA_ARGS: ${EXTRA_ARGS}"
    fi
    # ★ 必须在 $SAGE_SRC/Evolution 里跑：verl 是 vendored 在 Evolution/verl 下的，
    #   不 cd 过去，`python3 -m verl.trainer.main` 直接 ModuleNotFoundError。
    #   原示例脚本 qwen3_vl_2b_nav_v3_grpo.sh 也是在这个目录里跑的
    #   （它的 config=examples/... 就是相对这里的）。
    #   数据/产出路径全是绝对的，cd 不影响。
    local wd="$SAGE_SRC/Evolution"
    [ -d "$wd/verl" ] || die "找不到 ${wd}/verl —— SAGE_SRC 指对了吗？"

    if [ "$mode" = bg ]; then
        ( cd "$wd" && CUDA_VISIBLE_DEVICES="$gpus" WANDB_MODE=disabled PYTHONHASHSEED="$SEED" \
            exec "${cmd[@]}" ) > "$RUN_DIR/logs/train_${a}.log" 2>&1 &
        eval "PID_${a}=$!"
        log "  → 后台 PID $!　cwd ${wd}　日志 $RUN_DIR/logs/train_${a}.log"
    else
        ( cd "$wd" && CUDA_VISIBLE_DEVICES="$gpus" WANDB_MODE=disabled PYTHONHASHSEED="$SEED" \
            exec "${cmd[@]}" ) 2>&1 | tee "$RUN_DIR/logs/train_${a}.log"
    fi
}

# ---------------------------------------------------------------- 训后核对
check_arm() {   # $1=臂
    local a="$1"
    local el="$RUN_DIR/ckpt/pi${a}/experiment_log.jsonl"
    echo
    echo "=== pi${a} ==="
    if [ ! -f "$el" ]; then
        log "⚠ 没有 ${el} —— trainer.logger 必须含 \"file\"（默认是 console+wandb，不含 file）"
        return
    fi
    "$PY_TRAIN" - "$el" "${TARGET_EFF:-off}" "$ONLINE_FILTERING" <<'PYEOF' | tee "$RUN_DIR/logs/effective_${a}.txt"
import json, sys
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    try:
        rows.append(json.loads(line))
    except Exception:
        pass
# TARGET_EFF 可以是 off/0/空（闸门关闭）—— 那时只报数，不判达标与否
_t = sys.argv[2]
try:
    target = float(_t)
    if target <= 0: target = None
except ValueError:
    target = None
def pick(rows, suffix):
    """FileLogger 写的是 unflatten_dict(data)，所以 train/effective_group_rate
    在盘上是嵌套的 {"train": {"effective_group_rate": ...}} —— 必须递归取。"""
    out = []
    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + "/" + str(k))
        elif isinstance(o, (int, float)) and path.endswith(suffix):
            out.append(o)
    for r in rows:
        walk(r, "")
    return out
egr = pick(rows, "effective_group_rate")
cum = pick(rows, "cum_effective_steps")
# ★ online_filtering=false 时这两个指标**本来就不该有**（0008/0018 的计数整个
#   包在 `if online_filtering:` 分支里）。那是对齐 SAGE 的正常状态，不是故障，
#   不能报 ✗ —— 否则每次正常训练都会看到一个假警报。
_of = (sys.argv[3] if len(sys.argv) > 3 else "true").strip().lower()
if _of not in ("true", "1", "yes"):
    n_steps = len(pick(rows, "overall")) or len(rows)
    print(f"名义步 {n_steps}　（online_filtering=false，对齐 SAGE 参照运行）")
    print("  有效步数指标不适用：0008/0018 的计数只在 online_filtering=true 时赋值。")
    print("  ⇒ 零方差的组不会被丢弃，只是不贡献梯度，训练不会因此早停。")
    raise SystemExit
if not egr:
    print("✗ 没有 effective_group_rate —— ONLINE_FILTERING=true 但指标缺失，"
          "补丁 0008 可能没生效")
    raise SystemExit
print(f"名义步 {len(egr)}　egr 首={egr[0]:.4f} 末={egr[-1]:.4f} 均={sum(egr)/len(egr):.4f}")
if not cum:
    print("✗ 没有 cum_effective_steps —— 补丁 0018 没生效，两臂的梯度预算没有对齐")
    raise SystemExit
if target is None:
    print(f"累计有效步数 {cum[-1]:.2f}　（闸门关闭，未设目标）")
    print("★ 等预算比较请用 SAVE_FREQ 存下的中间 checkpoint 事后按 cum_effective_steps 配对")
else:
    print(f"累计有效步数 {cum[-1]:.2f}　目标 {target}")
    print("✅ 由有效步数闸门停止" if cum[-1] >= target
          else f"⚠ 没到目标就停了（撞 max_steps 或早停）—— 与另一臂不可比，差 {target-cum[-1]:.2f}")
PYEOF
    ls -d "$RUN_DIR/ckpt/pi${a}"/global_step_*/actor/huggingface 2>/dev/null | tail -3 \
        || log "⚠ 没看到 checkpoint"
}

# ---------------------------------------------------------------- 分发
case "$ARM" in
D|R)
    NGPU="${NGPU:-$(echo "$GPU_TRAIN" | tr ',' '\n' | grep -c .)}"
    run_arm "$ARM" "$GPU_TRAIN" "$NGPU" fg
    check_arm "$ARM"
    ;;
both)
    # ★ GPU_TRAIN 的卡**对半分**：前一半给 D，后一半给 R。
    #   GPU_TRAIN=0,1,2,3 ⇒ D 用 0,1　R 用 2,3　各 2 张（FSDP 分片保持，
    #   与 config_low_mem.yaml 的调参一致 —— 这是首选）。
    #   GPU_TRAIN=2,3     ⇒ D 用 2　R 用 3　各 1 张（不分片，显存吃紧）。
    # ★ 两臂除了臂名和卡号，其余参数逐字相同 —— 这是 ③ 判据成立的前提。
    IFS=',' read -r -a GARR <<<"$GPU_TRAIN"
    NG=${#GARR[@]}
    [ "$NG" -ge 2 ] || die "both 需要 GPU_TRAIN 至少两张卡，当前 GPU_TRAIN=${GPU_TRAIN}"
    [ $((NG % 2)) -eq 0 ] || die "both 需要偶数张卡才能对半分，当前 ${NG} 张（GPU_TRAIN=${GPU_TRAIN}）"
    HALF=$((NG / 2))
    GD=$(IFS=,; echo "${GARR[*]:0:$HALF}")
    GR=$(IFS=,; echo "${GARR[*]:$HALF:$HALF}")
    log "两臂同时训：D→GPU ${GD}　R→GPU ${GR}　各 ${HALF} 张"
    if [ "$HALF" -eq 1 ]; then
        log "⚠ 单卡不再 FSDP 分片，显存吃紧。OOM 就两臂**一起**加"
        log "  worker.rollout.gpu_memory_utilization=0.5；只调一边，对照当场作废。"
    fi
    run_arm D "$GD" "$HALF" bg
    run_arm R "$GR" "$HALF" bg

    # ★ 早夭检查：训练起不来时，原来会一路 wait 到底再报「没有 experiment_log.jsonl」——
    #   那是症状不是病因，真正的报错在训练日志里。这里等一会儿就先验一次死活。
    BOOT="${BOOT_WAIT:-30}"
    log "等 ${BOOT}s 看两臂是否真的起来了…"
    sleep "$BOOT"
    dead=0
    for a in D R; do
        eval "pid=\$PID_${a}"
        if kill -0 "$pid" 2>/dev/null; then
            log "  ✅ pi${a} 还活着（PID ${pid}）"
        else
            dead=1
            echo
            echo "════════ pi${a} 启动即退出（PID ${pid}）════════"
            tail -40 "$RUN_DIR/logs/train_${a}.log" 2>/dev/null || echo "（连日志都没有）"
            echo "════════ 完整日志: $RUN_DIR/logs/train_${a}.log ════════"
        fi
    done
    [ "$dead" -eq 0 ] || die "有臂启动即退出，见上面的日志尾巴。两臂都没真跑，别看 check_arm。"

    log "两臂都在跑。等结束…（监控另开终端： RUN=$RUN bin/watch_train.sh）"
    wait
    check_arm D
    check_arm R
    ;;
*)  die "臂只能是 D / R / both" ;;
esac

log "=== 训练结束 ==="
log "★ 把要评的 checkpoint 软链成 $RUN_DIR/ckpt/pi<臂>（eval.sh 按这个路径找权重）"
