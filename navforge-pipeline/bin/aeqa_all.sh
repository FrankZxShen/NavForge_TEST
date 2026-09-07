#!/bin/bash
# ─────────────────────────────────────────────────────────────
# aeqa_all.sh — AEQA 零样本对比，一条命令跑完（导航 + 判分 + 对照表）
#
#   1) 把下面「要填的两行」填好
#   2) RUN=r2c nohup bin/aeqa_all.sh > runs/r2c/logs/aeqa_all.log 2>&1 &
#
# 它做的事：对每个策略依次跑 bin/eval_aeqa.sh（导航→判分），最后打一张对照表。
# 已经跑完的策略会自动跳过（判据：llm_match_results.json 在不在），
# 所以中途挂了直接重跑这一条即可，不会重跑已完成的部分、也不会重复烧 judge 额度。
#
# 环境变量：
#   RUN=r2c        （默认 r2c）
#   VARIANT=41     题目子集，41 或 184（默认 41）
#   POLICIES="pi0 piD"   要跑哪些（默认 pi0 piD；想加 R 臂写 "pi0 piD piR"）
#   FORCE_SCORE=1  已判过分的也重判
# ─────────────────────────────────────────────────────────────
set -uo pipefail

# ══════════ 要填的两行 ══════════
JUDGE_API_KEY="sk-ws-H.EEMYPPR.1Mcg.MEYCIQDK5LlE1fgmi_IW99J3ltOg85E4lOBHXie0rel8D2NJlQIhAJZ1uKUF0xdGdoeutYmXBP3qRYA68rwTgoiNR6XyyyFh"
JUDGE_MODEL="qwen3.7-flash"

# judge 端点：DashScope 兼容模式的默认值；用别家改这一行
JUDGE_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
# ═══════════════════════════════

# 也允许从环境变量覆盖（方便不把 key 写进文件）
JUDGE_API_KEY="${NAVFORGE_JUDGE_API_KEY:-$JUDGE_API_KEY}"
JUDGE_MODEL="${NAVFORGE_JUDGE_MODEL:-$JUDGE_MODEL}"
JUDGE_BASE="${NAVFORGE_JUDGE_BASE:-$JUDGE_BASE}"

export RUN="${RUN:-r2c}"
. "$(dirname "$0")/../lib/common.sh"
load_setup

VARIANT="${VARIANT:-41}"
read -r -a POLICY_LIST <<< "${POLICIES:-pi0 piD}"

case "$JUDGE_API_KEY" in *"在这里填"*) die "还没填 JUDGE_API_KEY（改 bin/aeqa_all.sh 顶部，或用环境变量 NAVFORGE_JUDGE_API_KEY）" ;; esac
case "$JUDGE_MODEL"   in *"在这里填"*) die "还没填 JUDGE_MODEL（改 bin/aeqa_all.sh 顶部，或用环境变量 NAVFORGE_JUDGE_MODEL）" ;; esac

export NAVFORGE_JUDGE_API_KEY="$JUDGE_API_KEY"
export NAVFORGE_JUDGE_MODEL="$JUDGE_MODEL"
export NAVFORGE_JUDGE_BASE="$JUDGE_BASE"

Q_JSON="$SAGE_SRC/data/aeqa_questions-${VARIANT}.json"
[ -f "$Q_JSON" ] || die "缺 $Q_JSON"

echo "════════════════════════════════════════════════════════"
echo " RUN=$RUN  题目=AEQA-$VARIANT  策略=${POLICY_LIST[*]}"
echo " judge=$JUDGE_MODEL @ $JUDGE_BASE"
echo "════════════════════════════════════════════════════════"

# ── 0 · 先验 judge 通不通：别跑完几小时导航才发现 key 是错的 ──
log "探测 judge 端点…"
"$PY_EVAL" - <<'PY' || die "judge 端点不通（key / 模型名 / base_url 有一个不对），什么都没启动"
import os, sys
from openai import OpenAI
c = OpenAI(api_key=os.environ["NAVFORGE_JUDGE_API_KEY"],
           base_url=os.environ["NAVFORGE_JUDGE_BASE"])
try:
    r = c.chat.completions.create(
        model=os.environ["NAVFORGE_JUDGE_MODEL"],
        messages=[{"role": "user", "content": "Reply with the single digit 5 and nothing else."}],
        temperature=0.0, max_tokens=8)
    print("  ✅ judge 可用，回包:", (r.choices[0].message.content or "").strip()[:20])
except Exception as e:
    print(f"  ❌ {type(e).__name__}: {e}", file=sys.stderr); sys.exit(1)
PY

# ── 1 · 逐个策略跑（bin/eval_aeqa.sh 内部已含判分）──
rc=0; DONE=(); FAILED=()
for p in "${POLICY_LIST[@]}"; do
    RES="$RUN_DIR/eval_aeqa/${p}_${VARIANT}/results/${p}_aeqa_${VARIANT}"
    if [ -s "$RES/llm_match_results.json" ] && [ "${FORCE_SCORE:-0}" != "1" ]; then
        log "⏭  $p 已有判分结果，跳过（要重判加 FORCE_SCORE=1）"
        DONE+=("$p"); continue
    fi
    echo
    echo "──────── $p ────────"
    if "$ROOT/bin/eval_aeqa.sh" "$p" "$VARIANT"; then
        DONE+=("$p")
    else
        log "❌ $p 失败，继续下一个"
        FAILED+=("$p"); rc=1
    fi
done

# ── 2 · 对照表 ──
echo
echo "════════════════════ AEQA-$VARIANT 对照 ════════════════════"
"$PY_EVAL" - "$RUN_DIR" "$VARIANT" "${POLICY_LIST[@]}" <<'PY'
import json, os, sys
run_dir, variant, policies = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for p in policies:
    base = os.path.join(run_dir, "eval_aeqa", f"{p}_{variant}")
    res = os.path.join(base, "results", f"{p}_aeqa_{variant}")
    s = json.load(open(os.path.join(base, "summary.json"))) if os.path.exists(os.path.join(base, "summary.json")) else {}
    lm_p = os.path.join(res, "llm_match_results.json")
    lm = json.load(open(lm_p))["overall"] if os.path.exists(lm_p) else {}
    rows.append((p, s, lm))

hdr = f"{'策略':<6}{'到达/总':>10}{'已答':>6}{'★加权LLM-match':>16}{'仅已答':>10}{'加权SPL':>10}{'删失':>6}"
print(hdr); print("-" * len(hdr))
for p, s, lm in rows:
    tot = s.get("n_questions_total", "?"); arr = s.get("n_arrived_at_target", "?")
    cen = (s.get("censoring") or {}).get("n_episodes_vlm_returned_none", "?")
    n = lm.get("num_samples", "?")
    w = lm.get("weighted_mean_llm_match"); m = lm.get("mean_llm_match"); sp = lm.get("weighted_mean_llm_match_spl")
    f = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "—"
    print(f"{p:<6}{f'{arr}/{tot}':>10}{str(n):>6}{f(w):>16}{f(m):>10}{f(sp):>10}{str(cen):>6}")

print()
print("★ 主数用「加权LLM-match」= weighted_mean_llm_match：分母是全部题目，")
print("  未作答的按 30 分补齐（SAGE 原口径）。「仅已答」只对走到目标的题平均，")
print("  会系统性高估，不要拿它下结论。")
print("「删失」= 因 VLM 返回 None 提前中止的 episode 数（含 64 图上限），")
print("  不为 0 时成绩与失败组成都被删失污染，报数必须写明口径。")
if len(rows) >= 2 and all(isinstance(r[2].get("weighted_mean_llm_match"), (int, float)) for r in rows[:2]):
    a, b = rows[0], rows[1]
    d = b[2]["weighted_mean_llm_match"] - a[2]["weighted_mean_llm_match"]
    print()
    print(f"Δ({b[0]} − {a[0]}) = {d:+.1f} pt")
    print(f"⚠ n={a[1].get('n_questions_total','?')} 太小，这个差值大概率读不出显著性 —— ")
    print("  想下结论要上 VARIANT=184，并按 EVAL_PROTOCOL.md 报噪声地板与 McNemar。")
PY

echo
[ "${#FAILED[@]}" -eq 0 ] && log "全部完成: ${DONE[*]}" || log "⚠ 失败: ${FAILED[*]}（成功: ${DONE[*]:-无}）"
exit "$rc"
