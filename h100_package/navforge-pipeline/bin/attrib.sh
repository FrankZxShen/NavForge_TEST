#!/bin/bash
# ─────────────────────────────────────────────────────────────
# attrib.sh — 导出归因包（mac 侧诊断的唯一输入）
#
#   bin/attrib.sh [policy] [group] [top] [cap]
#     policy : pi0（默认）| piD | piR
#     group  : discovery（默认）| heldout
#
#   FOCUS=recall bin/attrib.sh piD          # ★ R2 用这个
#
# ★ 2026-08-23 改：原来写死 `pi0_discovery`。
#   R1 的归因源确实是 π_0，但 C1 是个**环** —— R2 要诊断的是**上一轮训出来的 π_D**，
#   看它在 D1 课程之后**还剩什么失败**。写死就出不了第二圈。
#
# ★ FOCUS（透传给 sage_decisions export）：
#     all      原行为，所有失败按 regret 降序
#     recall   只取「该收口时没敢收口」—— §9.5 预注册的 ② 主判据
#     frontier 只取 frontier 选择类
#   实测（r1c 的 π_D）：失败机制组成 recall_miss 69.0% / frontier_bad 28.7% /
#   commit_wrong 2.3%。不 focus 的话配方不对准被预注册的那个机制。
#   ⚠ 无论选哪个，**过滤前的组成都会写进包的 meta**，丢掉了什么始终可见。
# ─────────────────────────────────────────────────────────────
. "$(dirname "$0")/../lib/common.sh"
load_setup
POLICY="${1:-pi0}"; GROUP="${2:-discovery}"; TOP="${3:-200}"; CAP="${4:-5}"
FOCUS="${FOCUS:-all}"
case "$POLICY" in pi0|piD|piR) ;; *) die "策略只能是 pi0 / piD / piR" ;; esac
case "$GROUP"  in discovery|heldout) ;; *) die "未知组: $GROUP" ;; esac
case "$FOCUS"  in all|recall|frontier) ;; *) die "FOCUS 只能是 all / recall / frontier" ;; esac
cd "$ROOT"

# ── 找 records：优先池化后的规范路径，其次单个 split ──
REC=""
for cand in "$RUN_DIR/eval/${POLICY}_${GROUP}" "$RUN_DIR/eval/${POLICY}_${GROUP}_s"*; do
    [ -s "$cand/records/decisions.jsonl" ] || continue
    REC="$cand/records"
    break
done
[ -n "$REC" ] || die "找不到 ${POLICY}/${GROUP} 的 decisions.jsonl。
     先跑 bin/eval.sh ${POLICY} ${GROUP} <split>；多 split 记得 bin/pool_splits.sh ${GROUP}"
log "记录源: ${REC#$ROOT/}　（$(wc -l < "$REC/decisions.jsonl") 条决策）"
case "$REC" in
    *_s*) log "  ⚠ 用的是**单个 split**，不是池化后的全量。多 split 请先 bin/pool_splits.sh" ;;
esac

NFRAMES=$( { find "$REC/frames" -name '*.png' 2>/dev/null || true; } | wc -l | tr -d ' ')
log "决策帧: ${NFRAMES} 张"
[ "$NFRAMES" -gt 0 ] || log "⚠ 一张帧都没有 —— 归因包会没有图，mac 侧做不了视觉归因"

OUT="$RUN_DIR/attrib/attrib_pack_${POLICY}_${GROUP}_${FOCUS}.json"
mkdir -p "$RUN_DIR/attrib"
# ⚠ --records 要的是**目录**（sage_decisions.load 里 glob `<dir>/decisions*.jsonl`）。
#   原版传的是 `$REC/decisions.jsonl`，glob 成 `.../decisions.jsonl/decisions*.jsonl`
#   ⇒ 永远匹配不到 ⇒ **每次都出空包**，还被下面那句「空包不是工具坏了」掩盖过去。
#   2026-08-23 修。
"$PY_EVAL" -m tools.stage_a.sage_decisions export \
    --records "$REC" \
    --frames-root "$REC/frames" \
    --top "$TOP" --per-subtask-cap "$CAP" --focus "$FOCUS" \
    --out "$OUT"

N=$("$PY_EVAL" -c "
import json;d=json.load(open('$OUT'))
print(len(d.get('items', d.get('records', []))))")
log "归因包: ${N} 条　→ ${OUT#$ROOT/}"
[ "$N" -gt 0 ] || log "⚠ 空包 —— 那不是工具坏了，是该策略没产出可归因的失败。如实报，不许降 regret_m 阈值往里塞。"

# 兼容：mac 侧脚本默认读 attrib_pack.json
ln -sf "$(basename "$OUT")" "$RUN_DIR/attrib/attrib_pack.json"
log "  （已把 attrib_pack.json 指向本次产物）"

# ── 打包：**只装 mac 侧真正要的东西** ────────────────────────────
# ⚠ 2026-08-23 修：原来是 `tar czf ... eval attrib logs`，把整个 eval/ 打进去，
#   其中 eval/*/results/ 是 SAGE 的可视化产物（每步每个 frontier 一张图、
#   每个观测一张标注图）——**实测超过 10 GB，而 mac 侧一张都用不上**。
#   mac 做归因只需要：归因包 + 包里**引用到的**那些帧 + 两个 jsonl + 日志。
STAGE="$RUN_DIR/attrib/_deliver_${POLICY}_${GROUP}"
rm -rf "$STAGE"; mkdir -p "$STAGE/attrib" "$STAGE/records" "$STAGE/logs"
cp "$OUT" "$STAGE/attrib/"
ln -sf "$(basename "$OUT")" "$STAGE/attrib/attrib_pack.json"
for f in decisions.jsonl episodes.jsonl; do
    [ -f "$REC/$f" ] && cp "$REC/$f" "$STAGE/records/"
done
[ -f "$RUN_DIR/eval/${POLICY}_${GROUP}.jsonl" ] && cp "$RUN_DIR/eval/${POLICY}_${GROUP}.jsonl" "$STAGE/"
cp "$RUN_DIR"/logs/*.log "$STAGE/logs/" 2>/dev/null || true

# 只拷包里引用到的帧，并把包里的 path **重写成包内相对路径**。
# ⚠ 记录器与 build_attrib_pack 对帧目录的命名曾经对不上（卡 47 修过一次，
#   记录器后来被重写又错回去了）：
#     记录器  <frames_root>/<subtask_id>/<frontier|snapshot>/<name>
#     包里    <frames_root>/<scene>_ep_<episode>/frontier/<name>
#   ⇒ 这里**两种布局都试**，命中哪种如实报；并把 path 统一改写成
#     `records/frames/<subtask_id>/<kind>/<name>`，让 mac 侧与 A100 的布局解耦。
"$PY_EVAL" - "$OUT" "$REC/frames" "$STAGE" <<'PYEOF'
import json, os, shutil, sys, collections
pack_p, frames_root, stage = sys.argv[1], sys.argv[2], sys.argv[3]
pack = json.load(open(pack_p, encoding="utf-8"))
dst_root = os.path.join(stage, "records", "frames")
hit = collections.Counter(); miss = []

def candidates(sid, kind, name):
    """给出候选源路径。

    实测（r1c 的 π_D，28954 条）`image` 字段**本身就是相对路径**：
        "00803-k1cupFYWXJ6_0_0/frontier/000_0.png"
    与 sage_recorder.py:332 一致。⇒ 首选直接拼 frames_root。
    其余两条是旧数据（image 为裸文件名）的兜底。
    """
    k = "snapshot" if "snap" in str(kind).lower() else "frontier"
    parts = str(sid).rsplit("_", 2)
    epdir = "%s_ep_%s" % (parts[0], parts[1]) if len(parts) == 3 else ""
    out = [("image 即相对路径", os.path.join(frames_root, name))]
    base = os.path.basename(name)
    out.append(("subtask_id 布局", os.path.join(frames_root, sid, k, base)))
    if epdir:
        out.append(("scene_ep 旧布局", os.path.join(frames_root, epdir, k, base)))
    return out

for it in pack.get("items", []):
    sid = it.get("subtask_id", "")
    for c in it.get("candidate_images", []):
        name = c.get("image")
        if not name:
            continue
        src = None
        for label, cand in candidates(sid, c.get("kind"), name):
            if os.path.isfile(cand):
                src, lab = cand, label
                break
        rel = name if "/" in str(name) else os.path.join(
            sid, "snapshot" if "snap" in str(c.get("kind", "")).lower() else "frontier",
            os.path.basename(name))
        if src is None:
            miss.append(candidates(sid, c.get("kind"), name)[0][1])
            c["path"] = None
            c["frame_missing"] = True
            continue
        hit[lab] += 1
        out = os.path.join(dst_root, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if not os.path.exists(out):
            shutil.copy2(src, out)
        c["path"] = os.path.join("records", "frames", rel)   # 包内相对路径

pack["frames_relocated"] = True
pack["frames_hit"] = dict(hit)
pack["frames_missing"] = len(miss)
json.dump(pack, open(os.path.join(stage, "attrib", os.path.basename(pack_p)),
                     "w", encoding="utf-8"), ensure_ascii=False, indent=2)
tot = sum(hit.values()) + len(miss)
print("  帧: 引用 %d ｜ 命中 %d ｜ **缺 %d**" % (tot, sum(hit.values()), len(miss)))
for k, v in hit.items():
    print("       命中来自 %s: %d" % (k, v))
if miss:
    print("  ⚠ 有缺帧 —— mac 侧这些条目做不了视觉归因（已在包里标 frame_missing=true）")
    print("     示例应存在而不存在的路径：")
    for m in miss[:2]:
        print("       " + m)
    print("     核对实际布局： ls %s | head -3" % frames_root)
PYEOF

tar czf "$ROOT/runs/${RUN}_${POLICY}_deliver.tar.gz" -C "$STAGE" .
cd "$ROOT/runs" && sha256sum "${RUN}_${POLICY}_deliver.tar.gz" | tee "${RUN}_${POLICY}_deliver.sha256"
log "=== 回传包: runs/${RUN}_${POLICY}_deliver.tar.gz　$(du -sh "$ROOT/runs/${RUN}_${POLICY}_deliver.tar.gz" | cut -f1) ==="
log "    （不含 eval/*/results/ —— 那是可再生的可视化产物，回收用 bin/prune_results.sh）"
