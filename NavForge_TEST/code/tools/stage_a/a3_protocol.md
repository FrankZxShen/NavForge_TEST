# Stage A · a3 规程：诊断 → 编译 → 检验 → 冻结

> 2026-07-29 · 取代 `agent_protocol.md`（那份是 v6 时代的，靶子还是 deadend）
> 锚点：`idea.md` §2·C1（诊断-编译-自扩展）、§2·C3（A+B 反标定）、§7 D6

这是 C1 闭环**设计期**那一半的操作规程。运行期一律确定性代码，零 agent 参与。

---

## 0. 一页纸

```
证据包(只含标定建筑)          evidence_pack.build()
   │  每条 regret 都是模拟器实跑 + 全图 oracle 事后计算的**既成事实**
   ▼
Agent 诊断(某一个目标类别)     agent_diagnose.run()
   │  输出结构化 JSON：机制 + 生成规格 + **可证伪的预测**
   ▼
机器可读闸门                   agent_diagnose.validate_response()
   │  引用是否真实存在 / 字段是否齐 / 是否臆造了包外的量 / 预测是否可证伪
   ▼
在**留出建筑**上检验那条预测   ← Agent 从未见过这些建筑
   │
   ▼
通过 → 编译成生成器旋钮，冻结（源码 + SHA256 + 标定报告）
```

---

## 1. 三条治理红线（违反任一条，a3 结论作废）

| # | 红线 | 实现处 |
|---|---|---|
| **G1** | Agent 只在设计期出现；判据冻结后运行期零 agent | `criteria.freeze()` 落源码+SHA256 |
| **G2** | **Agent 的判断绝不充当失败真值**。`found`/`regret_m` 是既成事实，它只能解释 | 写进 system prompt + 证据包 `hard_rules_for_the_reader` |
| **G3** | **held-out 建筑绝不进包** | `evidence_pack.build(calib_buildings=...)` 按建筑分组过滤 |

G2 是 EXP-013 那类套套逻辑的防线：当年"用 M 的置信度解释 M 的失败"，AUC 逼近 1 完全是构造决定的。**让被解释项和解释项来自同一个模型，就是自欺。**

---

## 2. 证据包里有什么

每个目标类别一节，含：

- **类别级事实**：episode 数、找到率、总 regret 中位（找到的 / 没找到的分开给）
- **高 regret 决策样本**（按亏损排序）：每条给出
  - 完整候选集，每个候选四个量：
    | 字段 | 决策时**可观测**？ | 含义 |
    |---|---|---|
    | `distance_on_known_map_m` | ✅ 是 | 在机器人**已知的那张部分图**上到该候选的距离 |
    | `frontier_size_cells` | ✅ 是 | 该 frontier 多大（其后未探索区域的代理） |
    | `true_cost_to_goal_m` | ❌ 否 | 事后 oracle 真实代价——**机器人当时不知道** |
    | `was_chosen` / `was_best` | — | 选了哪个 / 最优是哪个 |
  - **`categories_seen_before_this_decision`** —— 此刻已看见的物体类别。
    **诊断语义机制只能靠这一项**：它是决策时刻唯一可得的语义上下文。

> ⚠ 该字段是**近似**：用历次决策点位置做代理（没有逐步轨迹落盘），且未查视线遮挡，
> 属**乐观**近似——真实 agent 知道得只会更少。

---

## 3. Agent 侧的输出契约

只输出一个 JSON，含 `mechanisms[]` 与 `generation_specs[]`。硬性要求：

1. 每条机制必须 `evidence_decisions` 引用具体决策编号（可回查）；
2. 每条机制必须写 `competing_explanation`（还有什么解释也说得通）——**逼它自己找反例**；
3. 每条规格必须有 `falsifiable_prediction` + `prediction_metric` + `expected_direction` + `control_condition`。**没有对照条件的规格不予采纳**；
4. `spec_type` 必须如实二选一：
   - `structural` —— 改变**世界结构**（这是 NavForge 的主张）
   - `semantic_prior` —— 只是"多给几个这类物体让策略学先验"（合法，但那是在教策略知识，不是造结构）

   **两者分开统计，绝不混报。** 这条守的是与 SemExp/PONI/SAGE 的分工边界：
   我们回答"该造什么世界"，不做更好的 frontier 打分器。

---

## 4. 调用方式（供应商无关）

```bash
export DEEPSEEK_API_KEY=...      # 或 ANTHROPIC_API_KEY / OPENAI_API_KEY
cd code/tools
python - <<'PY'
import json, os
from stage_a import evidence_pack as EP, agent_diagnose as AD
pack = json.load(open(os.environ["NAVFORGE_OUT"]+"/stage_a/a3_evidence_pack.json"))
rec = AD.run(pack, "bed", provider="deepseek",
             out_dir=os.environ["NAVFORGE_OUT"]+"/stage_a")
print("过闸门:", rec["passed_gate"], rec["problems"])
PY
```

`PROVIDERS` 里已配好 deepseek / claude / openai 三个端点，换 `provider=` 即可。
**没过闸门就不要往下走**——`problems` 会列出具体哪条不合格。

---

## 5. 检验（这一步不能省）

Agent 给的每条 `falsifiable_prediction` 都要在**留出建筑**上跑一遍：

- 按 `world_description` 找出留出建筑里符合该结构的决策点（或按 `controllable_parameters` 生成场景，Stage B 才做）；
- 按 `control_condition` 取对照；
- 用 `prediction_metric` 比较，方向须与 `expected_direction` 一致；
- 沿用 `calibrate.py` 的统计骨架：held-out AUC / Mann-Whitney / **阴性对照** / 按测地距离分层的混杂控制。

**只有预测在留出建筑上被证实，机制才算成立，规格才允许进旋钮词汇表。**

---

## 6. 已知的坑（别重犯）

- **条件化假象**：不要从"选错时最优候选长什么样"直接推出"偏好那种特征就更好"。
  2026-07-28 我们栽过：统计显示最优 frontier 更远更大，但反事实一跑，
  所有"偏好更远更大"的规则都比最近规则更差。**条件在失败上算的统计，近乎同义反复。**
- **几何已到顶**：`cost(f)=geo(agent→f)+geo(f→goal)`，最近规则把第一项压到最优。
  剩余 regret 整个是第二项"目标在哪个方向"。**别再提纯几何的选择规则。**
- **样本不独立**：相邻决策每 12 步一次、高度相关；同一栋楼的不同层也不独立。
  统计一律**按建筑分组**。

---
*关联：`evidence_pack.py`、`agent_diagnose.py`、`logs/research_log_2026-W31.md` §10–13、`logs/idea.md` §7 D6。*
