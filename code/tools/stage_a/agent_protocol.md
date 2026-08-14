# Stage A · 诊断 → 编译 → 反标定 → 冻结 协议（Agent 必读）

> # 🛑 2026-07-28 · 本协议部分失效，执行前必读
>
> PI 拍板 **D5（v7 转向）**：被诊断的失败 = **frontier 选择失败**（效率退化），**不是**低层避障失败。
> - **失效**：一切以 `BlindGreedyBody` / `stalled` 为基础的 B 段行为接地；**deadend 判据靶子（旋钮已舍弃）**。
> - **仍然有效**：本协议的**科学约束本身**——判据是纯函数(几何特征)、不吃 rollout 结果、A+B 两段皆过才冻结、留出场景验证、阴性对照、源码+SHA256 冻结、运行期零 agent 参与。
> - **执行体契约已升级为三条（`idea.md` v7 §1.5）**：**E1 会规划**（A*/FMM 在其所知地图上最优）、**E2 只看已观测部分**（禁止对全图 `find_path`、禁止 `pf.is_navigable` 逐格刷全图）、**E3 决策显式在 frontier 上**。旧版"参考体不许规划"的读法是**错的**——受限的是观测，不是能力。
>
> 先重写 `reference_body.py` → `FrontierBody`，再按 v7 §9.2 执行 a1'/a2'/a3'。

> 对象：在 Ubuntu 上执行 Stage A 的 Claude Code。
> 锚点：~~`logs/idea.md` v6~~ → **`logs/idea.md` v7** §1.5(执行体契约)、§2·C1(自扩展判据)、§2·C3(A+B 反标定)、§9.2(Stage A 重写版)。
> 本协议把 idea.md 的科学约束翻译成**可执行的操作规程**。违反其中任何一条，
> Stage A 的结论不成立——哪怕数字很好看。

---

## 0. 你在验证什么

Stage A 只验一件事，但它是 v6 最 risky 的一条：

> **LLM Agent 能不能从「策略在真实场景里的 grounded 失败」中诊断出失败机制，
> 并把该机制编译成一段可验证、可冻结的判据代码？**

不是"调出一个好阈值"。阈值是副产物。要的是**机制 → 代码**这条路走得通。

---

## 1. 三条不可越的红线

| # | 红线 | 为什么 | 机器检查 |
|---|---|---|---|
| R1 | **失败标签只能来自模拟器执行** | Agent 的判断当标签 = 用被解释项解释自己。EXP-013 就是这么塌的 | 标签只由 `BlindGreedyBody.rollout()` 产生；证据包里 `grounded.*` 是唯一标签源 |
| R2 | **判据只能吃几何特征** | 判据若读到 `stalled`，AUC 恒为 1，毫无信息 | `criteria.FEATURE_KEYS` 是白名单；`region_id` 也不许用（是分割顺序产物） |
| R3 | **held-out 场景不许看** | 看过就不是外部效度 | `--stage a3-evidence` 只导出 calib 场景；held-out 名单在证据包里只给名字不给数据 |

另有两条来自 idea.md §7 的治理红线，Stage A 同样适用：
- **不自主放量生成**（Stage A 不碰 Infinigen/UE，只在 HM3D 里跑）
- **不自主启动 π 训练**（Stage A 没有 π，也不许引入）

---

## 2. 执行顺序（不许跳步）

```bash
source $REPO/env.sh
conda activate sagenav
cd $REPO/code/tools

# 0) 先自测——不需要 habitat，30 秒，验证代码逻辑没坏
python -m stage_a.run_stage_a --selftest

# 1) 前置检查：HM3D 能不能加载、建图退不退化
python -m stage_a.run_stage_a --stage a1 --n-scenes 12

# 2) 复现既有 deadend 判据，走通 A+B（这一步是「方法可行性」的验证）
python -m stage_a.run_stage_a --stage a2 --n-scenes 12

# 3a) 产出 grounded 失败证据包
python -m stage_a.run_stage_a --stage a3-evidence --n-scenes 12

# 3b) 你（Agent）读证据 → 写 stage_a/agent_criteria.py → 校验
python -m stage_a.run_stage_a --stage a3 --criterion <你的判据名> --n-scenes 12
```

**a1 不过不许进 a2；a2 不过不许进 a3。** a2 若 FAIL，说明 A+B 方法本身在 HM3D 上还没走通，
这时该做的是诊断（调 `--cell` / `--r-core` / 换场景 / 检查 navmesh 质量），而不是直接冲 a3。

---

## 3. 第 ③ 步怎么做（诊断 → 编译）

### 3.1 读证据

`$NAVFORGE_OUT/stage_a/a3_failure_evidence.json` 每条 = 一次 grounded rollout：

- `grounded`：模拟器执行真值（`stalled` / `progress_ratio` / `detour_ratio` / 轨迹端点）
- `geometry`：该 DP 所在区域的几何特征（判据的**唯一**合法输入）
- `already_explained_by_deadend_topo`：deadend_topo 是否已命中

**重点看 `stalled=true` 且 `already_explained_by_deadend_topo=false` 的那批**——
它们是既有判据的盲区，也是新判据的原料。

### 3.2 诊断（这是"机制"，不是"阈值"）

问自己：这批失败在**几何上**共享什么？写下一句机制陈述，形如

> "当 `<几何结构>` 时，观测受限的执行体会 `<具体失败方式>`，因为 `<物理原因>`。"

反例（不合格）：「`gate_width_min_m < 0.62` 时更容易 stall」——这是阈值，不是机制。
正例（合格）：「当区域是长条形（elongation 高）且唯一出口在长边中部时，直线趋向域外目标
会把执行体压到长边墙上贴墙滑行，滑行方向与出口方向相反则卡死在端角」——这是机制，
它同时预言了 `elongation`、`degree`、`deep_to_gate_m` 三者的联合形态。

### 3.3 编译成代码

在 `stage_a/agent_criteria.py` 里按模板写。要求：

1. **名字说清机制**（`elongated_leaf_trap` ✅ / `criterion_2` ❌）
2. **docstring 写明机制陈述 + 归纳自哪些证据条目**
3. **`score` 是连续量**（AUC 用它；只给 0/1 会让 AUC 退化）
4. **阈值要留裕度**：判据会在 `calibrate.ROBUST_BAND` 的 20 组分割参数下重扫，
   只在单一参数下成立的判据拿不到 `A_STABILITY_MIN`
5. **不许用 `region_id`**

### 3.4 校验与冻结

`--stage a3` 会自动跑完整 A+B：

| 关卡 | 门限 | 含义 |
|---|---|---|
| A · 漏斗独立确认 | ≥ 0.80 | 判据命中的区域，其测地路径确实全部穿过它那一个门洞（用 Recast 的路径，与我们自己的分割**独立**） |
| A · 阈值鲁棒带 | ≥ 0.60 | 命中在 20 组 (r_core × min_region) 参数下稳定存在 |
| B · held-out AUC | ≥ 0.65 | 在**没见过的真实场景**上，判据分数能区分 grounded 卡停 |
| B · 显著性 | p ≤ 0.05 | Mann-Whitney 单侧 |
| 阴性对照 | AUC ∈ [0.35, 0.65] | 伪判据必须**测不出东西**；否则是管线有偏，所有结论作废 |

四关全过 → 自动冻结到 `$NAVFORGE_OUT/stage_a/frozen/<name>.frozen.{py,json}`（源码 + SHA256 + 标定报告）。
冻结后该判据即为**不可变确定性代码**，运行期零 agent 参与。要改？换个新名字重新标定。

---

## 4. 没过怎么办

**负结果是结论，不是失败。** 项目里 EXP-019（口袋 dead_end=0）、EXP-013/014（H1' 强形式被证伪）
都是负结果，而且都写进了正式记录。照做：

1. 在 `logs/` 里如实记：判据定义、四关各自的数字、你的机制假设错在哪
2. **不要**为了过关去调门限、去掉阴性对照、或把 held-out 拿来调参——那是自欺
3. 可以做的：换一个机制假设重来（新名字、新判据），或指出「当前特征集表达不了这个机制，
   需要新增哪个几何特征」——后者本身就是有价值的产出，写进 logs 请示是否扩展 `FEATURE_KEYS`

---

## 5. 完成 Stage A 后

- 回写 `logs/`（新建 `stage_a_log_2026-Wxx.md`），记录 a1/a2/a3 三步的实际数字
- 回写 `logs/idea.md` §8 追踪专区一条
- **停在这里请示 PI**。Stage B（跨栈部署到 UE/Infinigen）涉及生成，Stage C 涉及训 π，
  两者都要 PI 明确点头。**不得自主推进。**
