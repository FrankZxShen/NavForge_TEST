#!/bin/bash
# ─────────────────────────────────────────────────────────────
# watch_train.sh — 盯两臂训练。 用法: bin/watch_train.sh [刷新秒数]
#
# 看三件事：
#   ① 两臂都有 cum_effective_steps  ⇒ 0018 + online_filtering 都生效
#   ② 没有 OOM / Traceback
#   ③ 两臂斜率  ⇒ 判断 TARGET_EFF 在 MAX_STEPS 内够不够得着
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup

SLEEP="${1:-120}"
TARGET_EFF="${TARGET_EFF-6.0}"
MAX_STEPS="${MAX_STEPS:-55}"

while true; do
    clear
    echo "$(date '+%F %T')　RUN=${RUN}　目标有效步数 ${TARGET_EFF}　名义步上限 $MAX_STEPS"
    for A in D R; do
        EL="$RUN_DIR/ckpt/pi${A}/experiment_log.jsonl"
        printf "\n=== pi%s ===\n" "$A"
        if [ ! -f "$EL" ]; then echo "  还没有日志（进程刚起？）"; continue; fi
        "$PY_TRAIN" - "$EL" "${TARGET_EFF:-off}" "$MAX_STEPS" <<'PYEOF'
import json, sys
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if line:
        try: rows.append(json.loads(line))
        except Exception: pass
_t = sys.argv[2]
try:
    target = float(_t)
    if target <= 0: target = None
except ValueError:
    target = None
max_steps = int(sys.argv[3])
def _flat(o, p=""):
    out = {}
    for k, v in (o or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, p + k + "/"))
        else:
            out[p + k] = v
    return out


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
if not egr:
    print("  ⚠ 无 effective_group_rate —— online_filtering=false 或 0008 没生效"); raise SystemExit
if not cum:
    print(f"  ⚠ 有 egr（{len(egr)} 步）但无 cum_effective_steps —— 补丁 0018 没生效！")
    print("     两臂梯度预算不会被对齐，现在停下来修，别白跑。"); raise SystemExit
n, c = len(cum), cum[-1]
print(f"  名义步 {n:3d}/{max_steps}　有效步 {c:6.2f}"
      + (f"/{target}" if target else "（闸门关闭）")
      + f"　本步 egr {egr[-1]:.3f}")

# ★ 收敛判断靠验证奖励，不靠有效步数 —— r1 的教训：
#   TARGET_EFF=6.0 把还在爬坡的 π_D 拦腰截断了。
tr = pick(rows, "reward/overall") or pick(rows, "/overall")
va = [(r.get("step"), v) for r in rows
      for k, v in _flat(r).items() if k.endswith("val/overall_reward")]
if tr:
    tail = tr[-6:]
    print("  训练奖励 " + " ".join(f"{x:+.3f}" for x in tail))
if va:
    print("  验证奖励 " + " ".join(f"{s}:{v:+.3f}" for s, v in va[-6:]))
    vals = [v for _, v in va]
    if len(vals) >= 4:
        best = max(vals)
        since = len(vals) - 1 - vals.index(best)
        if since >= 3:
            print(f"  ★ 验证奖励已连续 {since} 个点未创新高（峰值 {best:+.3f}）⇒ 可判平台期")
        else:
            print(f"  ↑ 验证奖励仍在爬（峰值 {best:+.3f}，距今 {since} 个点）⇒ 别停")
PYEOF
    done
    echo
    for f in "$RUN_DIR"/logs/train_D.log "$RUN_DIR"/logs/train_R.log; do
        [ -f "$f" ] || continue
        grep -qE "CUDA out of memory" "$f" && echo "  ⚠⚠ OOM: $f"
        grep -q  "Traceback"           "$f" && echo "  ⚠ Traceback: $f"
        grep -q  "停止训练"             "$f" && echo "  ✅ 已由有效步数闸门停止: $f"
    done
    pgrep -f "verl.trainer.main" >/dev/null || { echo; echo "  没有在跑的训练进程了 —— 跑 bin/train.sh 的收尾核对"; break; }
    sleep "$SLEEP"
done
