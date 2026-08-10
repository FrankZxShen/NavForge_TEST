#!/usr/bin/env python3
# stage_a/agent_propose.py — 远程 LLM Agent 接线：证据包 → 候选判据代码
#
# ⚠ 这个脚本在**设计期**运行，不是运行期的一部分。
#   idea.md v6 §2·C1 的不变式:「Agent 只在设计期出现(诊断+提议判据);判据一旦冻结即
#   不可变确定性代码,运行时零 agent 参与」。agent_criteria.py 的硬约束也写死了
#   「判据必须是确定性纯函数:不得随机、不得联网、不得调用 LLM」。
#   所以本脚本的产物是**源码文本**,写进 agent_criteria.py 后由 run_stage_a.py --stage a3
#   走 A+B 反标定;LLM 永远不进入测量回路,也永远不充当失败标签。
#
# 认证(二选一,都不要把 key 写进代码):
#   1) export ANTHROPIC_API_KEY=sk-ant-...
#   2) ant auth login          # 存 profile 到 ~/.config/anthropic/,SDK 自动读取
#      注:已 export 的 ANTHROPIC_API_KEY 会**盖过** profile。`ant auth status` 看谁生效。
#
# 依赖:pip install anthropic
#
# 用法:
#   python -m stage_a.agent_propose \
#       --evidence $NAVFORGE_OUT/stage_a/a3_failure_evidence.json \
#       --out stage_a/agent_criteria_draft.py

from __future__ import print_function

import argparse
import json
import os
import sys

MODEL = os.environ.get("NAVFORGE_AGENT_MODEL", "claude-opus-5")

SYSTEM = """\
你是 NavForge 项目 Stage A 的判据设计者。任务:从 grounded 失败证据里归纳出一个**新的几何判据**。

硬约束(违反则结论作废,这些不是建议):
1. 判据是**确定性纯函数**:不得随机、不得联网、不得调用 LLM、不得读全局状态。
2. 判据**只能读几何特征**。禁止读 stalled / progress_ratio / n_steps / reached / path_len
   等任何 rollout 结果字段——那是用被解释项解释自己(项目 EXP-013 的同义反复教训)。
3. 判据**不得直接或间接使用 region_id**(那是分割顺序的产物,不是几何)。
4. 判据必须在阈值鲁棒带内稳定;只在单一阈值上成立的判据不予冻结。
5. 判据不能恒为真或恒为假。首版 Stage A 就是栽在一个恒 True 的 is_trap 上——
   写完请自检:在特征的合理取值范围内,fires 必须既能为 True 也能为 False。

可用特征(仅此十项):
  degree              邻接图上的度(出口数)
  area_m2             区域面积
  area_frac_of_scene  区域面积占全场景比
  gate_width_min_m    最窄的相邻门洞净宽
  gate_width_max_m    最宽的相邻门洞净宽
  deep_to_gate_m      区域最深点到最近门洞的距离(房间有多"深")
  deep_clearance_m    最深点的净空半径(房间有多"敞")
  elongation          区域包围盒长宽比(走廊 vs 方厅)
  n_regions           全场景区域数
  scene_area_m2       全场景可导航面积

输出格式:只输出一个 Python 代码块,不要解释性前言。形如

@register("<mechanism_name>", origin="agent", version=1,
          doc="一句话:什么几何结构 → 导致什么失败机制。并写明从哪些证据条目归纳而来。")
def <mechanism_name>(f):
    \"\"\"<机制描述 + 为什么这些特征能刻画它>\"\"\"
    fires = ...
    score = ...      # 连续分数,越大越"像"该机制;AUC 用它,不要用二值
    return {"fires": bool(fires), "score": float(score)}
"""

PROMPT = """\
下面是参考执行体(冻结的、观测受限的 BlindGreedyBody)在真实 HM3D 场景上跑出的 grounded 失败证据。
失败标签全部来自模拟器执行,不是任何模型的判断。

已有判据 deadend_topo(度=1 的叶区域)能解释一部分卡停;`already_explained_by_deadend_topo`
字段标出了这些。**你的任务是找 deadend_topo 解释不了的那些卡停的共同几何结构。**

证据统计:
  rollouts = {n_rollouts}
  stalled  = {n_stalled}
  其中 deadend_topo 未解释 = {n_unexplained}

证据样本(已按是否被解释分组,各取若干条):
{sample}

请:
1. 先用两三句话说清你从未解释的卡停里看到的**机制**(什么几何 → 什么失败)。
2. 再给出判据代码块。
3. 最后一行写:SELF_CHECK: 在什么特征取值下 fires=False(证明它不恒真)。
"""


def build_sample(ev, k=25):
    unexpl = [e for e in ev if e["grounded"]["stalled"]
              and not e["already_explained_by_deadend_topo"]]
    expl = [e for e in ev if e["grounded"]["stalled"]
            and e["already_explained_by_deadend_topo"]]
    ok = [e for e in ev if not e["grounded"]["stalled"]]

    def trim(rows, n):
        out = []
        for e in rows[:n]:
            out.append({"geometry": e["geometry"],
                        "stalled": e["grounded"]["stalled"],
                        "progress_ratio": round(e["grounded"]["progress_ratio"], 3),
                        "geodesic_d0": round(e["grounded"].get("geodesic_d0", float("nan")), 2)})
        return out

    return json.dumps({
        "A_卡停_且_deadend_topo未解释": trim(unexpl, k),
        "B_卡停_且_已被deadend_topo解释": trim(expl, k // 2),
        "C_未卡停(阴性样本,判据不该在这里大量触发)": trim(ok, k),
    }, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser(description="LLM Agent 提议候选判据(设计期)")
    ap.add_argument("--evidence", required=True, help="a3_failure_evidence.json")
    ap.add_argument("--out", default=None, help="草稿落盘路径(默认只打印)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    try:
        import anthropic
    except ImportError:
        sys.exit("需要 anthropic SDK:pip install anthropic")

    with open(args.evidence) as fh:
        pack = json.load(fh)

    prompt = PROMPT.format(
        n_rollouts=pack["n_rollouts"],
        n_stalled=pack["n_stalled"],
        n_unexplained=pack["n_stalled_unexplained_by_deadend_topo"],
        sample=build_sample(pack["evidence"]),
    )

    # 零参构造:按 ANTHROPIC_API_KEY → ant auth profile 的顺序解析凭据
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=args.model,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": args.effort},
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = stream.get_final_message()

    if msg.stop_reason == "refusal":
        sys.exit("模型拒答:%s" % (msg.stop_details,))

    text = "".join(b.text for b in msg.content if b.type == "text")
    print(text)
    print("\n[usage] in=%d out=%d" % (msg.usage.input_tokens, msg.usage.output_tokens),
          file=sys.stderr)

    if args.out:
        with open(args.out, "w") as fh:
            fh.write("# 由 agent_propose.py 生成的**草稿**(model=%s)。\n" % args.model)
            fh.write("# 人工过一遍硬约束后,粘进 stage_a/agent_criteria.py,再跑:\n")
            fh.write("#   python -m stage_a.run_stage_a --stage a3 --criterion <名字>\n\n")
            fh.write(text)
        print("saved: %s" % args.out, file=sys.stderr)


if __name__ == "__main__":
    main()
