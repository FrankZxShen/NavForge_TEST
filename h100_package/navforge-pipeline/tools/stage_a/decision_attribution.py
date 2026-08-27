#!/usr/bin/env python3
"""卡 48 · 决策级归因（吃 A100 的失败包）+ ★ D/R 双臂 recipe。

# 和卡 44 的归因有什么不同

卡 44 吃的是 mac 自造 THOR 场景里冻结执行体的失败，**证据只有"整条失败轨迹的帧"**。
这一版吃 A100 从 **GOAT-Bench 真实 benchmark** 采到的决策级失败包，每条带：

    这一步有哪些候选（每张图 + 各自到目标的测地距离）
    ★ 它选了哪张          ★ oracle 最优是哪张          ★ 差多少米（regret_m）

⇒ 归因的问法从「这条轨迹为什么失败」变成
  **「它选了 A，其实该选 B，看这两张图，为什么会选错」** —— 有对照才出机制。

`regret_m` 由 A100 侧用模拟器 pathfinder 算出（红线 2），本模块**不产生任何新标签**，
只是把证据摆给 VLM 看，让它提出**假设**（failure_reason + scene_recipe）。

# ★ 为什么要 R 臂

D 臂 recipe 来自对真实失败的归因；R 臂 recipe **与失败无关**，其余全同
（栋数、渲染、训练预算、评测集）。没有 R，三轮后 SR 涨了也说不清是
「诊断有用」还是「合成数据本身有用 / 数据变多 / 多训了几步」——
`GOALS` 的 ③「诊断驱动 > 随机」拿不到，而那是论文的立论。

R 臂由**同一个模型、同样的提示格式**生成，只是**不给它看任何失败**。
这样变量收敛到唯一一个：recipe 是否由观测到的失败驱动。

⚠ R 的 recipe 词数必须和 D 对齐 —— 卡 44 实测 recipe 长度会影响 Holodeck
生成成功率（短 14/15 vs 长 7/15），词数不齐会让两臂的场景数不等，又是一个混杂。

# 用法

    python -m tools.stage_a.decision_attribution --selftest
    python -m tools.stage_a.decision_attribution attribute --pack c47_attrib_pack_v2.json \\
        --frames-dir $WORK/c47_frames --out $WORK/c48_decisions.jsonl
    python -m tools.stage_a.decision_attribution cluster   --decisions $WORK/c48_decisions.jsonl \\
        --out $WORK/c48_clusters_D.json
    python -m tools.stage_a.decision_attribution random-arm --like $WORK/c48_clusters_D.json \\
        --out $WORK/c48_clusters_R.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

SCHEMA = "navforge.c48.v1"
MAX_RECIPE_WORDS = 20          # 和卡 44 一致：短 recipe 生成成功率高一倍
TARGET_RECIPE_WORDS = 15       # 2026-08-21 r1c：D 臂目标词数。
                               # 顶到 20 词的 recipe 会把预算烧在材质/颜色细节上，
                               # 挤掉整屋布局 —— round2 的 45% 单间房就是这么来的。
SCALE_COHEN_D_MAX = 0.8        # 双臂尺度闸门。取 Cohen 惯例的“大效应”界。
                               # 实测：round1（两臂对齐）n_rooms d=0.47 / n_objects d=0.18；
                               #       round2（D 塌成单间房）d=2.93 / 1.84。


# --------------------------------------------------------------------------- 客户端

class Client:
    """DashScope OpenAI 兼容端点。**key 绝不进任何产物。**"""

    def __init__(self, cfg, timeout=180, retries=3):
        self.key, self.model = cfg["api_key"], cfg["model"]
        self.base_url, self.timeout, self.retries = cfg["base_url"], timeout, retries
        self.calls, self.lock = [], threading.Lock()

    def chat(self, content, system="", thinking=False):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": content}]
        # ★ enable_thinking=False：卡 44 实测 token 5846→800、耗时 36s→8s，
        #   开/关各抽检 3 条，归因质量无可见损失。
        payload = json.dumps({"model": self.model, "messages": msgs,
                              "enable_thinking": bool(thinking)}).encode("utf-8")
        err = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.base_url.rstrip("/") + "/chat/completions", data=payload, method="POST",
                headers={"Authorization": "Bearer " + self.key,
                         "Content-Type": "application/json"})
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                usage = obj.get("usage") or {}
                with self.lock:
                    self.calls.append({"latency_s": round(time.monotonic() - t0, 2),
                                       "total_tokens": int(usage.get("total_tokens") or 0),
                                       "attempt": attempt + 1})
                return str(obj["choices"][0]["message"].get("content") or "")
            except Exception as exc:                       # noqa: BLE001
                err = str(exc)[:200]
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("chat failed after %d tries: %s" % (self.retries, err))


# ★ 图必须先缩到 512 再转 JPEG，不能直接发原图。
#   A100 的帧是 1280×1280 PNG，单张 1.2–1.7 MB，base64 后 4 张就是 **8.1 MB/请求**，
#   169 个决策 ≈ 1.3 GB 上行 —— 实测直接把连接写超时（urlopen "write operation timed out"），
#   而且 3 次重试各等 180 s，一个决策能卡 9 分钟。
#   512 是卡 44 标定过的尺寸（512px×3 = 774 image token），JPEG q85 后单张 ~60 KB。
IMG_MAX_PX = 512
IMG_QUALITY = 85
_IMG_CACHE = {}          # 263 个帧被引用 969 次，编码一次就够


def _img(path):
    key = str(path)
    hit = _IMG_CACHE.get(key)
    if hit is None:
        try:
            from PIL import Image
            import io

            im = Image.open(path).convert("RGB")
            if max(im.size) > IMG_MAX_PX:
                scale = IMG_MAX_PX / max(im.size)
                im = im.resize((max(1, int(im.width * scale)),
                                max(1, int(im.height * scale))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=IMG_QUALITY)
            hit = ("jpeg", base64.b64encode(buf.getvalue()).decode("ascii"))
        except Exception:      # PIL 缺失等极端情况：退回原图，但会很慢
            hit = ("png", base64.b64encode(Path(path).read_bytes()).decode("ascii"))
        _IMG_CACHE[key] = hit
    fmt, data = hit
    return {"type": "image_url",
            "image_url": {"url": f"data:image/{fmt};base64,{data}"}}


def _extract_json(text):
    raw = str(text).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\s*|\s*```$", "", raw, flags=re.I | re.S).strip()
    try:
        return json.loads(raw)
    except ValueError:
        pass
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except ValueError:
            return None
    return None


def _words(text):
    return len(str(text).split())


def _clip_recipe(text, limit=None):
    """截到词数上限，但**不要切在半句上**。

    模型常给 25–30 词。直接 split()[:20] 会留下
    "…coffee table centered on a" 这种断尾，喂给 Holodeck 只会添乱。
    先按上限截，再退到最后一个逗号；仍带悬空介词/连词就把它去掉。
    """
    limit = limit or MAX_RECIPE_WORDS
    w = str(text).split()
    if len(w) <= limit:
        return " ".join(w).rstrip(" ,;")
    cut = " ".join(w[:limit])
    if "," in cut:                        # 退到最后一个完整从句
        head = cut.rsplit(",", 1)[0]
        if len(head.split()) >= limit // 2:
            cut = head
    DANGLING = {"a", "an", "the", "and", "or", "with", "on", "in", "of", "to",
                "for", "at", "by", "from", "centered", "featuring", "including"}
    parts = cut.split()
    while parts and parts[-1].lower().strip(",") in DANGLING:
        parts.pop()
    return " ".join(parts).rstrip(" ,;")


def _rows(path):
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _append(path, row):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- 决策级归因

DECISION_SYSTEM = (
    "You analyse navigation failures of an embodied agent in real scanned homes. "
    "You are given the candidate frontier views the agent could choose at one decision "
    "step, which one it chose, and which one was actually optimal (shortest geodesic "
    "distance to the goal, computed by the simulator). "
    "Explain the SEMANTIC reason the agent preferred the wrong view. "
    "Focus on what is visible in the images: room type, doorways, windows, furniture, "
    "layout cues. Do not restate the distances."
)


def _decision_prompt(item, frames_dir):
    """把一个决策点摆成"对照"：选中的 vs oracle 最优的，其余作背景。"""
    content = [{"type": "text", "text":
                "Task: %s\nThe agent chose the WRONG direction here.\n"
                % (item.get("question") or "navigate to the goal")}]
    chosen = oracle = None
    for im in item.get("candidate_images", []):
        if im.get("is_chosen"):
            chosen = im
        if im.get("is_oracle_best"):
            oracle = im

    def add(tag, im):
        if not im:
            return
        p = os.path.join(frames_dir, os.path.basename(os.path.dirname(
            os.path.dirname(im["path"]))), "frontier", os.path.basename(im["path"]))
        if not os.path.isfile(p):
            p = im["path"]
        if os.path.isfile(p):
            content.append({"type": "text", "text": "\n[%s]\n" % tag})
            content.append(_img(p))

    add("CHOSEN by the agent (wrong)", chosen)
    add("OPTIMAL choice (simulator ground truth)", oracle)
    others = [im for im in item.get("candidate_images", [])
              if not im.get("is_chosen") and not im.get("is_oracle_best")][:2]
    for k, im in enumerate(others):
        add("other candidate %d" % k, im)

    content.append({"type": "text", "text":
        "\nThe agent's own stated reason was: %s\n\n"
        "Return exactly JSON with two keys:\n"
        '  "failure_reason": one sentence, the semantic mechanism behind the wrong choice\n'
        '  "scene_recipe": a house-level natural-language description, AT MOST %d words, '
        "describing a room layout that would exercise this exact mechanism. "
        "Describe only layout and room types, no task wording.\n"
        % (str(item.get("reason") or "(none)")[:300], MAX_RECIPE_WORDS)})
    return content


def cmd_attribute(args):
    from tools.stage_a.credentials import load_credentials

    pack = json.load(open(args.pack, encoding="utf-8"))
    items = pack.get("items", [])
    done = {(r.get("subtask_id"), r.get("step")) for r in _rows(args.out)}
    todo = [i for i in items if (i.get("subtask_id"), i.get("step")) not in done]
    print("决策 %d ｜ 已完成 %d ｜ 本次 %d" % (len(items), len(done), len(todo)))
    if not todo:
        return 0

    client = Client(load_credentials())
    n_ok = n_bad = 0
    for k, it in enumerate(todo, 1):
        try:
            raw = client.chat(_decision_prompt(it, args.frames_dir),
                              system=DECISION_SYSTEM, thinking=False)
            parsed = _extract_json(raw)
            ok = bool(parsed and parsed.get("failure_reason") and parsed.get("scene_recipe"))
            if ok:
                parsed["scene_recipe"] = _clip_recipe(parsed["scene_recipe"])
            _append(args.out, {
                "schema": SCHEMA, "kind": "decision_attribution",
                "subtask_id": it.get("subtask_id"), "scene_id": it.get("scene_id"),
                "step": it.get("step"), "goal_type": it.get("goal_type"),
                "regret_m": it.get("regret_m"),
                "failure_reason": (parsed or {}).get("failure_reason"),
                "scene_recipe": (parsed or {}).get("scene_recipe"),
                "valid_json": ok, "raw_response": None if ok else raw[:500],
                "key_serialized": False})
            n_ok += ok
            n_bad += (not ok)
        except Exception as exc:                            # noqa: BLE001
            n_bad += 1
            print("  [%d/%d] ★ 失败: %s" % (k, len(todo), str(exc)[:120]))
            _append(args.out, {"schema": SCHEMA, "kind": "decision_attribution",
                               "subtask_id": it.get("subtask_id"), "step": it.get("step"),
                               "valid_json": False, "error": str(exc)[:200],
                               "key_serialized": False})
        if k % 5 == 0 or k == len(todo):
            lat = [c["latency_s"] for c in client.calls] or [0]
            print("  %d/%d  ok=%d bad=%d  平均 %.1fs" %
                  (k, len(todo), n_ok, n_bad, statistics.mean(lat)))
    print("完成：valid %d / 失败 %d → %s" % (n_ok, n_bad, args.out))
    return 0 if n_ok else 2


# --------------------------------------------------------------------------- 聚类（D 臂）

CLUSTER_SYSTEM = (
    "You group navigation failure explanations into a small set of distinct mechanisms."
)


def cmd_cluster(args):
    from tools.stage_a.credentials import load_credentials

    rows = [r for r in _rows(args.decisions) if r.get("valid_json")]
    if not rows:
        print("!! 没有 valid 的归因记录")
        return 2
    material = [{"id": "%s@%s" % (r.get("subtask_id"), r.get("step")),
                 "failure_reason": r.get("failure_reason"),
                 "scene_recipe": r.get("scene_recipe")} for r in rows]
    prompt = (
        "Group these %d navigation failure explanations into %d distinct mechanisms.\n"
        "For each mechanism return: failure_reason (one sentence), scene_recipe, "
        "and member_ids.\n"
        "\n"
        "The scene_recipe is fed straight to a 3D HOUSE generator, so it MUST describe "
        "a COMPLETE RESIDENCE: name AT LEAST THREE different room types and say how "
        "they connect.\n"
        "Do NOT describe a single room -- \"a small bathroom with a vanity\" makes the "
        "generator build a one-room house, which is useless for navigation.\n"
        "Spend the words on ROOMS AND CONNECTIONS. You may name AT MOST ONE salient "
        "object, and only when that object is what the agent fixated on; drop every "
        "other piece of furniture, material, colour and finish.\n"
        "HARD LIMIT %d words and aim for %d -- a recipe that runs over is truncated "
        "mid-sentence and becomes unusable, so finish the sentence early.\n"
        "Layout and room types only, no task wording.\n"
        'Return exactly JSON: {"clusters":[{"failure_reason":"...","scene_recipe":"...",'
        '"member_ids":["..."]}]}\n\n%s'
        % (len(material), args.k, MAX_RECIPE_WORDS, TARGET_RECIPE_WORDS,
           json.dumps(material, ensure_ascii=False)))

    client = Client(load_credentials())
    raw = client.chat([{"type": "text", "text": prompt}],
                      system=CLUSTER_SYSTEM, thinking=False)
    parsed = _extract_json(raw) or {}
    clusters = parsed.get("clusters") if isinstance(parsed.get("clusters"), list) else []
    for c in clusters:
        if isinstance(c, dict) and c.get("scene_recipe"):
            c["scene_recipe"] = _clip_recipe(c["scene_recipe"])
            c["scene_recipe_word_count"] = _words(c["scene_recipe"])

    # ★ 2026-08-23：把**溯源**算出来并写进产物。
    #   预注册闸门 B2（PREREGISTRATION_r1c §2）要求「机制引用 ≥2 个场景」，
    #   而旧产物只有 `member_ids`，没有 `cited_scenes` —— 判 B2 得事后 join，
    #   于是这个闸门从来没进过自动管线，每轮都可能被漏掉（红线 4：闸门数一律实算）。
    #   id 形如 "<scene>_<ep>_<idx>@<step>" ⇒ 场景 = id 去掉 @step 后 rsplit("_",2)[0]。
    valid_ids = {"%s@%s" % (r.get("subtask_id"), r.get("step")) for r in rows}

    def _scene_of(mid):
        return str(mid).split("@")[0].rsplit("_", 2)[0]

    for c in clusters:
        mids = [m for m in (c.get("member_ids") or [])]
        real = [m for m in mids if m in valid_ids]
        c["n_members"] = len(mids)
        c["n_members_matched"] = len(real)          # 模型偶尔会编 id
        c["cited_scenes"] = sorted({_scene_of(m) for m in real})

    kept = [c for c in clusters if len(c.get("cited_scenes") or []) >= args.min_scenes]
    dropped = [c for c in clusters if c not in kept]
    if dropped:
        print("  ★ 闸门 B2（机制须引用 >=%d 个场景）剔除 %d 条："
              % (args.min_scenes, len(dropped)))
        for c in dropped:
            print("      [%d 场景 / %d 成员] %s"
                  % (len(c.get("cited_scenes") or []), c.get("n_members_matched", 0),
                     str(c.get("failure_reason"))[:90]))

    all_m = {m for c in clusters for m in (c.get("member_ids") or [])}
    out = {"schema": SCHEMA, "kind": "clusters", "arm": "D",
           "n_input_decisions": len(rows), "n_clusters": len(kept),
           "clusters": kept, "valid_json": bool(kept),
           "gate_b2": {"rule": "机制须引用 >=%d 个场景" % args.min_scenes,
                       "min_scenes": args.min_scenes,
                       "n_before": len(clusters), "n_pass": len(kept),
                       "dropped": [{"failure_reason": c.get("failure_reason"),
                                    "cited_scenes": c.get("cited_scenes"),
                                    "n_members_matched": c.get("n_members_matched")}
                                   for c in dropped]},
           "coverage": {"n_decisions": len(rows),
                        "n_assigned": len(all_m & valid_ids),
                        "n_unassigned": len(valid_ids - all_m)},
           "raw_response": None if kept else raw[:800], "key_serialized": False}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("D 臂：%d 条归因 → %d 类（过 B2 后 %d）→ %s"
          % (len(rows), len(clusters), len(kept), args.out))
    print("  覆盖 %d/%d 条归因被归入某机制"
          % (out["coverage"]["n_assigned"], len(rows)))
    for c in kept:
            print("  - [%2d 词 / %d 场景 / %d 成员] %s"
              % (_words(c.get("scene_recipe", "")), len(c.get("cited_scenes") or []),
                 c.get("n_members_matched", 0), c.get("scene_recipe")))
    return 0 if kept else 2


# --------------------------------------------------------------------------- R 臂

RANDOM_SYSTEM = (
    "You write short, diverse descriptions of indoor residential scenes for a 3D "
    "house generator. Each description specifies only room types and layout."
)


def cmd_random_arm(args):
    """★ 对照臂：同一模型、同样格式，**不给它看任何失败**。

    唯一与 D 不同的变量 = recipe 是否由观测到的失败驱动。
    数量与词数都对齐 D，避免混入"场景数不等 / recipe 长度不同"这两个额外变量。
    """
    from tools.stage_a.credentials import load_credentials

    d = json.load(open(args.like, encoding="utf-8"))
    d_clusters = d.get("clusters", [])
    k = args.k or len(d_clusters)
    if not k:
        print("!! D 臂没有 cluster，无法对齐")
        return 2
    d_words = [_words(c.get("scene_recipe", "")) for c in d_clusters] or [MAX_RECIPE_WORDS]
    target = int(round(statistics.mean(d_words)))

    # ★ 2026-08-23：整栋住宅的约束必须与 D 臂**逐字相同**。
    #   r1c 修 round2 塌方时只给 D 臂加了「至少三种房型 / 不许写单个房间」，
    #   R 臂仍是一句「varied in size」—— 而「多样」恰恰允许小房子。
    #   本轮实测因此翻车：D 4.21 房 vs R 2.72 房，Cohen d=1.94，R 臂 21% 单间房，
    #   尺度闸门 FAIL（r2 那次是反过来，D 1.66 vs R 3.79，d=2.93）。
    #   ⇒ 修单边只会让偏斜从另一边冒出来。两臂共用同一套**几何**要求，
    #     唯一变量才真的只剩「配方是否由失败驱动」。
    #   ⚠ 只共享几何约束，绝不把任何失败信息给 R —— `check-arms` 的
    #     「R 不含失败信息」那条必须继续过。
    prompt = (
        "Write %d diverse descriptions of indoor residential scenes for a 3D house "
        "generator.\n"
        "\n"
        "Each description is fed straight to a 3D HOUSE generator, so it MUST describe "
        "a COMPLETE RESIDENCE: name AT LEAST THREE different room types and say how "
        "they connect.\n"
        "Do NOT describe a single room -- \"a small bathroom with a vanity\" makes the "
        "generator build a one-room house, which is useless for navigation.\n"
        "Spend the words on ROOMS AND CONNECTIONS: say which room opens into which, "
        "and through what (archway, hallway, doorway). You may name AT MOST ONE "
        "salient object per description.\n"
        "LENGTH: between %d and %d words, aim for %d. Descriptions shorter than %d "
        "words are rejected -- a bare list like \"Hallway connects living room, kitchen, "
        "and bedroom\" is too thin; describe the connections.\n"
        "Layout and room types only, no task wording, no objects to find.\n"
        "Make them varied in room mix and connectivity.\n"
        'Return exactly JSON: {"clusters":[{"scene_recipe":"..."}]}'
        % (k, max(target - 3, 8), MAX_RECIPE_WORDS, target, max(target - 3, 8)))

    # ★ 2026-08-23：不合格就重抽（最多 4 次）。
    #   判据不是新加的 —— 「两臂平均词数差 ≤5」本来就是 check-arms 的可比性判据，
    #   这里只是让生成器**满足已有规格**再交货，而不是抽一次就把不合格的往下传，
    #   等到三小时生成之后才被闸门拦下（本轮就是这么烧掉一次的）。
    #   ⚠ 重抽的是 R 臂的**措辞**，不改任何阈值，也不给 R 看任何失败信息。
    client = Client(load_credentials())
    best, best_gap, raw = None, None, ""
    for attempt in range(1, 5):
        raw = client.chat([{"type": "text", "text": prompt}],
                          system=RANDOM_SYSTEM, thinking=False)
        _p = _extract_json(raw) or {}
        _cs = _p.get("clusters") if isinstance(_p.get("clusters"), list) else []
        _w = [_words(_clip_recipe(c.get("scene_recipe", ""))) for c in _cs
              if isinstance(c, dict) and c.get("scene_recipe")]
        if not _w:
            print("  第 %d 次：没解析出 recipe，重抽" % attempt)
            continue
        gap = abs(statistics.mean(_w) - statistics.mean(d_words))
        print("  第 %d 次：%d 条 ｜ 平均 %.1f 词（D %.1f，差 %.1f）%s"
              % (attempt, len(_cs), statistics.mean(_w), statistics.mean(d_words),
                 gap, "" if gap <= 5 and len(_cs) == k else "  ⇒ 不合格，重抽"))
        if best_gap is None or gap < best_gap:
            best, best_gap = raw, gap
        if gap <= 5 and len(_cs) == k:
            break
    else:
        raw = best or raw
        print("  ⚠ 4 次都没抽到合格的，取最接近的一次（差 %.1f 词）——"
              " check-arms 仍会独立判，过不了就别往下生成" % (best_gap or -1))
    if best is not None and raw is not best and (best_gap or 99) < 99:
        pass
    parsed = _extract_json(raw) or {}
    clusters = parsed.get("clusters") if isinstance(parsed.get("clusters"), list) else []
    clean = []
    for c in clusters:
        if not isinstance(c, dict) or not c.get("scene_recipe"):
            continue
        rec = _clip_recipe(c["scene_recipe"])
        clean.append({"failure_reason": "",       # ★ R 臂没有失败原因，留空是刻意的
                      "scene_recipe": rec,
                      "scene_recipe_word_count": _words(rec)})

    r_words = [c["scene_recipe_word_count"] for c in clean] or [0]
    out = {"schema": SCHEMA, "kind": "clusters", "arm": "R",
           "matched_to": os.path.basename(args.like),
           "n_clusters": len(clean), "target_k": k,
           "d_mean_words": round(statistics.mean(d_words), 1),
           "r_mean_words": round(statistics.mean(r_words), 1),
           "clusters": clean, "valid_json": bool(clean),
           "raw_response": None if clean else raw[:800], "key_serialized": False}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("R 臂：%d 条 recipe（D 有 %d 条）｜ 词数 D %.1f vs R %.1f → %s"
          % (len(clean), len(d_clusters), out["d_mean_words"], out["r_mean_words"], args.out))
    if len(clean) != k:
        print("  ⚠ 数量没对齐 D（%d vs %d），重跑或手工补齐后再生成" % (len(clean), k))
    if abs(out["r_mean_words"] - out["d_mean_words"]) > 5:
        print("  ⚠ 词数偏离 D 超过 5 —— 会影响生成成功率，重跑")
    return 0 if clean else 2


# --------------------------------------------------------------------------- 双臂核对

def cmd_check_arms(args):
    """开跑生成前核对两臂是否可比。**不过不许放量。**"""
    d = json.load(open(args.d, encoding="utf-8"))
    r = json.load(open(args.r, encoding="utf-8"))
    dc, rc = d.get("clusters", []), r.get("clusters", [])
    dw = [_words(c.get("scene_recipe", "")) for c in dc] or [0]
    rw = [_words(c.get("scene_recipe", "")) for c in rc] or [0]
    checks = [
        ("D 有 recipe", len(dc) > 0, len(dc)),
        ("R 有 recipe", len(rc) > 0, len(rc)),
        ("★ 两臂 recipe 条数相同", len(dc) == len(rc), "%d vs %d" % (len(dc), len(rc))),
        ("★ 平均词数差 ≤ 5", abs(statistics.mean(dw) - statistics.mean(rw)) <= 5,
         "%.1f vs %.1f" % (statistics.mean(dw), statistics.mean(rw))),
        ("D 的 recipe 都 ≤ %d 词" % MAX_RECIPE_WORDS, max(dw) <= MAX_RECIPE_WORDS, max(dw)),
        ("R 的 recipe 都 ≤ %d 词" % MAX_RECIPE_WORDS, max(rw) <= MAX_RECIPE_WORDS, max(rw)),
        ("R 不含失败信息", all(not c.get("failure_reason") for c in rc), "ok"),
        ("两臂 recipe 无重复", not (set(c.get("scene_recipe") for c in dc)
                                    & set(c.get("scene_recipe") for c in rc)), "ok"),
    ]
    bad = 0
    print("=" * 60)
    for name, ok, val in checks:
        print("  [%s] %-28s %s" % ("OK  " if ok else "FAIL", name, val))
        bad += (not ok)
    print("=" * 60)
    res = {"schema": SCHEMA, "kind": "arm_check", "derived": True,
           "n_d": len(dc), "n_r": len(rc),
           "d_mean_words": round(statistics.mean(dw), 1),
           "r_mean_words": round(statistics.mean(rw), 1),
           "checks": [{"name": n, "ok": bool(o), "value": str(v)} for n, o, v in checks],
           "pass": bad == 0}
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("★ 双臂可比性：%s" % ("PASS" if bad == 0 else "FAIL（不许放量）"))
    return 0 if bad == 0 else 2


# --------------------------------------------------------------------------- 生成后尺度闸门

def _ledger_scale(path):
    """ledger_*.jsonl → 成功生成那些房子的 n_rooms / n_objects。"""
    rooms, objs = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") != "generation" or r.get("status") != "generated":
                continue
            if r.get("n_rooms") is not None:
                rooms.append(r["n_rooms"])
            if r.get("n_objects") is not None:
                objs.append(r["n_objects"])
    return rooms, objs


def _cohen_d(a, b):
    """合并标准差版 Cohen's d。任一臂 <2 栋或方差为 0 时返回 None（判不了）。"""
    if len(a) < 2 or len(b) < 2:
        return None
    sa, sb = statistics.pstdev(a), statistics.pstdev(b)
    pooled = (((len(a) - 1) * sa ** 2 + (len(b) - 1) * sb ** 2)
              / (len(a) + len(b) - 2)) ** 0.5
    if pooled == 0:
        return None
    return abs(statistics.mean(a) - statistics.mean(b)) / pooled


def cmd_check_scale(args):
    """★ **生成之后**核对两臂房子尺度是否可比。不过不许进 package。

    为什么必须放在生成后：r1c 试过用「recipe 点名几种房间类型」当生成前的代理，
    **实测不成立** —— round1 D 和 round2 D 都是均值 2.20 种，却分别造出
    4.31 房 和 1.66 房。真正的差别是单数特指 vs 复数泛指的措辞，正则抓不住。
    所以唯一可靠的判据是产物上的 n_rooms / n_objects。
    """
    dr, do = _ledger_scale(args.d_ledger)
    rr, ro = _ledger_scale(args.r_ledger)
    checks = []

    def add(name, ok, val):
        checks.append((name, bool(ok), val))

    add("D 有成功场景", len(dr) > 0, len(dr))
    add("R 有成功场景", len(rr) > 0, len(rr))
    for key, a, b in (("n_rooms", dr, rr), ("n_objects", do, ro)):
        d = _cohen_d(a, b)
        if d is None:
            add("★ %s Cohen d ≤ %.1f" % (key, SCALE_COHEN_D_MAX), False, "样本不足，判不了")
            continue
        add("★ %s Cohen d ≤ %.1f" % (key, SCALE_COHEN_D_MAX), d <= SCALE_COHEN_D_MAX,
            "d=%.2f  (D %.2f vs R %.2f)" % (d, statistics.mean(a), statistics.mean(b)))
    for arm, rooms in (("D", dr), ("R", rr)):
        frac = (sum(1 for x in rooms if x <= 1) / len(rooms)) if rooms else 1.0
        add("%s 臂单间房占比 ≤ 15%%" % arm, frac <= 0.15, "%.0f%%" % (frac * 100))

    bad = 0
    print("=" * 60)
    for name, ok, val in checks:
        print("  [%s] %-30s %s" % ("OK  " if ok else "FAIL", name, val))
        bad += (not ok)
    print("=" * 60)
    res = {"schema": SCHEMA, "kind": "scale_check", "derived": True,
           "n_d": len(dr), "n_r": len(rr),
           "d_mean_rooms": round(statistics.mean(dr), 2) if dr else None,
           "r_mean_rooms": round(statistics.mean(rr), 2) if rr else None,
           "d_mean_objects": round(statistics.mean(do), 1) if do else None,
           "r_mean_objects": round(statistics.mean(ro), 1) if ro else None,
           "cohen_d_max": SCALE_COHEN_D_MAX,
           "checks": [{"name": n, "ok": bool(o), "value": str(v)} for n, o, v in checks],
           "pass": bad == 0}
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print("★ 双臂尺度：%s" % ("PASS" if bad == 0 else "FAIL（不许进 package）"))
    return 0 if bad == 0 else 2


# --------------------------------------------------------------------------- 自测

def _selftest():
    import tempfile

    ok = fail = 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s" % name)

    check("提取纯 JSON", _extract_json('{"a":1}') == {"a": 1})
    check("提取带围栏的 JSON", _extract_json('```json\n{"a":2}\n```') == {"a": 2})
    check("提取夹在文字里的 JSON", _extract_json('sure: {"a":3} done') == {"a": 3})
    check("提取失败返回 None", _extract_json("no json here") is None)
    check("词数", _words("a b c") == 3)

    with tempfile.TemporaryDirectory() as td:
        # prompt 拼装：选中的与 oracle 都要进内容
        f1, f2 = os.path.join(td, "a.png"), os.path.join(td, "b.png")
        for p in (f1, f2):
            Path(p).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        item = {"question": "Can you find the picture?", "reason": "big window outside",
                "candidate_images": [
                    {"path": f1, "is_chosen": True, "is_oracle_best": False},
                    {"path": f2, "is_chosen": False, "is_oracle_best": True}]}
        content = _decision_prompt(item, td)
        texts = " ".join(c.get("text", "") for c in content if c["type"] == "text")
        check("prompt 标出 CHOSEN", "CHOSEN" in texts)
        check("prompt 标出 OPTIMAL", "OPTIMAL" in texts)
        check("prompt 带上 agent 自述理由", "big window outside" in texts)
        check("两张图都进 prompt",
              sum(1 for c in content if c["type"] == "image_url") == 2)
        check("prompt 限定 recipe 词数", str(MAX_RECIPE_WORDS) in texts)

        # 双臂核对
        d = {"clusters": [{"failure_reason": "x", "scene_recipe": " ".join(["w"] * 12)},
                          {"failure_reason": "y", "scene_recipe": " ".join(["v"] * 14)}]}
        r_good = {"clusters": [{"failure_reason": "", "scene_recipe": " ".join(["p"] * 12)},
                               {"failure_reason": "", "scene_recipe": " ".join(["q"] * 13)}]}
        dp, rp = os.path.join(td, "d.json"), os.path.join(td, "r.json")
        json.dump(d, open(dp, "w")); json.dump(r_good, open(rp, "w"))
        a = argparse.Namespace(d=dp, r=rp, out=os.path.join(td, "chk.json"))
        check("两臂匹配时 PASS", cmd_check_arms(a) == 0)

        # 条数不等 → FAIL
        json.dump({"clusters": r_good["clusters"][:1]}, open(rp, "w"))
        check("条数不等 → FAIL", cmd_check_arms(a) == 2)

        # 词数悬殊 → FAIL
        json.dump({"clusters": [{"failure_reason": "", "scene_recipe": "one"},
                                {"failure_reason": "", "scene_recipe": "two"}]},
                  open(rp, "w"))
        check("词数悬殊 → FAIL", cmd_check_arms(a) == 2)

        # R 混入失败信息 → FAIL
        json.dump({"clusters": [{"failure_reason": "leaked!",
                                 "scene_recipe": " ".join(["p"] * 12)},
                                {"failure_reason": "",
                                 "scene_recipe": " ".join(["q"] * 13)}]}, open(rp, "w"))
        check("R 混入失败信息 → FAIL", cmd_check_arms(a) == 2)

        # 两臂 recipe 撞车 → FAIL
        json.dump({"clusters": [{"failure_reason": "", "scene_recipe": " ".join(["w"] * 12)},
                                {"failure_reason": "", "scene_recipe": " ".join(["q"] * 13)}]},
                  open(rp, "w"))
        check("两臂 recipe 重复 → FAIL", cmd_check_arms(a) == 2)

        # 断点续跑
        jl = os.path.join(td, "dec.jsonl")
        _append(jl, {"subtask_id": "s1", "step": 3, "valid_json": True})
        check("读回 JSONL", len(_rows(jl)) == 1)
        check("坏行不炸", (open(jl, "a").write("{bad\n"), len(_rows(jl)) == 1)[1])

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    a = sub.add_parser("attribute", help="决策级归因（吃 A100 失败包）")
    a.add_argument("--pack", required=True)
    a.add_argument("--frames-dir", required=True)
    a.add_argument("--out", required=True)

    c = sub.add_parser("cluster", help="聚类出 D 臂 recipe")
    c.add_argument("--decisions", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--min-scenes", type=int, default=2,
                   help="★ 预注册闸门 B2：机制须引用 >= 这么多个场景（默认 2，不许调低）")

    r = sub.add_parser("random-arm", help="★ 生成 R 臂 recipe（不看失败）")
    r.add_argument("--like", required=True, help="D 臂 clusters JSON，用于对齐条数与词数")
    r.add_argument("--out", required=True)
    r.add_argument("--k", type=int, default=0, help="0 = 与 D 相同")

    k = sub.add_parser("check-arms", help="核对两臂可比性（不过不许放量）")
    k.add_argument("--d", required=True)
    k.add_argument("--r", required=True)
    k.add_argument("--out", default="")

    sc = sub.add_parser("check-scale", help="★ 生成后核对两臂房子尺度（不过不许 package）")
    sc.add_argument("--d-ledger", required=True)
    sc.add_argument("--r-ledger", required=True)
    sc.add_argument("--out", default="")

    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.cmd:
        ap.print_help()
        return 1
    return {"attribute": cmd_attribute, "cluster": cmd_cluster,
            "random-arm": cmd_random_arm, "check-arms": cmd_check_arms,
            "check-scale": cmd_check_scale}[args.cmd](args)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    raise SystemExit(main())
