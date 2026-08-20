# 排除规则 · 冻结清单

> **这份文档存在的唯一理由**：防止"看到结果之后再改排除规则"。
>
> 每一条都记了**阈值、代码位置、生效日期、以及它是在看到什么之前/之后定的**。
> 论文里凡是报"排除了 N 个 X"，都必须能指到本文的一条。
>
> **冻结时间：2026-08-15 12:30。** 此后改动必须走 §5 的流程。

---

## 0 · 为什么现在写

PI 的方法问题报告（`NAVFORGE_METHOD_ISSUES_4_8.md`）§8 指出：

> 对无效 episode、解析失败、不可达目标和退化场景的排除规则**如果在看到结果后变化**，
> 会影响最终估计。

**这个警告当天就应验了**：我在看到第 1 轮生成结果之后才加了健康筛（§2.2），
在看到重渲失败之后才加了 W26-005d 判据（§2.3）。两条都有既有文档依据、
且两臂对称执行，但**添加的时机确实在看到数据之后** —— 如实记在下面，不掩饰。

**从本文冻结之时起，规则先于数据。**

---

## 1 · 规则来源的三种可信度

| 记号 | 含义 |
|---|---|
| **【前】** | 在产生任何本轮数据**之前**就已写死在代码/文档里 |
| **【后·有据】** | 在看到数据之后添加，但**依据是更早的既有文档或既有实测**，且两臂对称 |
| **【后·无据】** | 看到数据之后凭结果添加 —— **本项目当前没有这一类，若出现必须显式标注** |

---

## 2 · 场景级排除

### 2.1 生成失败（不算排除，算产能）【前】

Holodeck 生成过程抛错的 job。**不是排除规则** —— 这些场景从未存在过。

```
判据    holodeck_generation_pipeline 抛异常
记录    ledger_<臂>.jsonl 的 status="failed" + failed_stage + raw_error
第1轮   D 5/50 失败（全为 floor_plan ValueError「房间重叠」）
        R 1/50 失败（同上）
```

⚠ **两臂生成成功率不同本身是一个需要报告的不对称**（D 90% vs R 98%，
D 的 recipe 更长：均 11.4 词 vs 10.2 词）。见 `PI 报告 §5`。

### 2.2 退化场景 · 可达点过少【后·有据】

```
判据    GetReachablePositions 数量 ≥ 60  且  主连通块占比 ≥ 0.80
代码    thor_render_poses.py  --min-reachable 60 / --min-main-frac 0.80（默认值，【前】）
        arm_filter.py:MIN_REACHABLE = 60
生效    2026-08-15（arm_filter 落地日）
依据    阈值本身是【前】就有的默认值；本次只是把它提前到打包前执行
第1轮   D 2/45（可达点 3、44）｜ R 2/49（可达点 26、1）      ← arm_filter 实测
        （首次手工体检报的是 D 3 / R 5，那是在 §2.3 判据存在之前；
          加入 §2.3 后，其余几栋改由「navmesh 离地」这条更准确的原因剔除）
```

**添加时机**：看到第 1 轮生成结果之后。**阈值未改**，只是把既有闸门前移。

### 2.3 ★ 退化场景 · navmesh 建在家具上（W26-005d）【后·有据】

```
判据    |可行走面 y − 主地板 y| ≤ 0.05 m
        可行走面 = 可达点 y − 0.901（THOR 智能体原点恒在所站表面上方 0.901）
        主地板   = rooms[].floorPolygon 的最小 y（Holodeck 一律 0）
代码    arm_filter.py:MAX_FLOOR_OFFSET = 0.05
        thor_render_poses.py --health-only 输出「可行走面 y=」
生效    2026-08-15
依据    ★ WORKFLOW_UBUNTU.md §B5.2 早有明文警告（2026-08-10 写入）：
        「可导航点落在 z=0.67–3.07 m 的家具台面上、不是 z≈0 主地板 ——
          那种场景什么都不报错、图也渲得出来，只是机器人在台面上走路」
第1轮   D 6/45 ｜ R 7/49      ← arm_filter 实测
```

**阈值稳健性（实测，非事后调参）**：94 栋的 offset 分布是干净的双峰 ——

```
offset ≤ 0.05 m : 82 栋      offset ≥ 0.15 m : 11 栋      中间：0 栋
```

边缘 6 栋（offset 0.049–0.051）里，4 栋可达点 338–843（正常房子，保留），
2 栋可达点仅 1（由 §2.2 独立挡掉）。**阈值取 0.05 或 0.10 结果完全相同。**

**实证**：房子 `568fc23b8c7c` 单层、`floorPolygon y=0`、`wall_height 2.4`，
却有 739 个可达点全在 `y=1.532` ⇒ 可行走面在地板上方 **0.631 m**，
正是 `armchair 0.527 / bed 0.535 / refrigerator 0.503 / floor_lamp 0.687` 的高度带。

**为什么既有闸门挡不住**：`--health-only` 只看可达点数（739）与连通块（1.00），
这两项都"健康"。

**添加时机**：看到重渲失败之后。**依据早于数据 5 天**，且两臂对称。

### 2.4 两臂裁齐【前】

```
顺序    ★ 先健康筛，再裁齐（顺序写死在 arm_filter，不可调换）
判据    裁到两臂**精确相等**（不是闸门的 ≤20%）
随机    seed = 47，固定
产物    多的一臂移入 trimmed_<臂>/，**不删**
```

**为什么精确相等**：论文要能直说 *exactly matched scene budget*。

> ⚠ 曾犯：第 1 轮先裁后筛，随机裁掉 4 栋健康的 R，却把 5 栋退化的留在包里
> （名义 45 vs 45，实际有效 45 vs 40）。已纠正并把顺序固化进代码。

---

## 3 · 渲染级排除

### 3.1 轨迹太短【前】

```
判据    最短路抽稀后 < 4 个点
代码    thor_render_poses.py:504  min_points=4
第1轮   D 1 次
```

### 3.2 目标不可见【前】

```
判据    扫描后没有任何候选目标可见 → RuntimeError
        或所有可见候选"正对着都拍不到" → RuntimeError
代码    choose_goal_and_view()
理由    卡 24–26 那批数据就是静默退回看不见的目标产生的
```

### 3.3 ★ description 目标的唯一性【后·有据】（r1b 起）

```
判据    描述取自 objathor annotations.json.gz[assetId]["description"]，且三条同时成立：
          1. 该 assetId 在这栋房子里只出现一次
          2. 没有别的 assetId 带着同一条描述
          3. 同 base_name 的实例只有一个
代码    goal_specs.py:describe_by_asset
        thor_render_poses.py 把合格名字作为 allowed_names 交给 choose_goal_and_view
生效    2026-08-16
依据    描述不唯一 ⇒ 题面病态（"找那个黄铜烛台"而房里有三个），
        评测按单一目标判成功，训练却在教一个指不清的东西
实测    第 1 轮 147 个「确实可见」的目标里 74 个（50%）有唯一描述；
        每栋中位 17 个可用目标，74 栋无一落空
```

> ★ **换过一次源，记下来免得再走弯路。** 先用的是 Holodeck 自己的
> `object_selection_plan[room][obj]["description"]`，行不通：那份规格只覆盖
> floor / wall 物体，而 THOR 的 `instance_detections2D` 在 Holodeck 房子上
> **只报小物件**（kinematic 家具一个都不报）。第 1 轮实际选中的 147 个目标
> 100% 是小物件，与规格表交集为 **0**。
>
> 这条同时解释了 README 的已知缺陷「`scene_graph_text` 覆盖率 ~45%」——
> 整条 episode 的标签词表常常只有 4–5 个名字。**这是数据的既有性质，
> 第 1 轮同样如此**，不是 r1b 新引入的。

⚠ **描述与物体名可能不一致，以描述为准。** 实测有一条 Holodeck 命名
`55 inch flat screen tv`、而资产标注是 `Black computer monitor with a cartoon…`。
描述说的是**这块 mesh 长什么样**，物体名只是 Holodeck 摆放时贴的标签 ——
题面问的是"长成这样的那个东西"，所以描述才是对的那个。
但由此可知：**description 题和 object 题在同一个物体上可能指向不同的语义**，
论文里不能把两类的分数直接相加当"同一种能力"。

### 3.4 ★ image goal 必须与终点异视角【后·有据】（r1b 起）

```
判据    目标图视角与终点位姿的「相对目标方位角」之差 ≥ 60°
代码    thor_render_poses.py:render_goal_image(min_bearing_sep_deg=60)
        落盘 image_goal_info.distinct_from_terminal，退化情况可统计不静默
生效    2026-08-16
依据    评测的目标图来自 GOAT 自带 view_points，与智能体接近路线无关
        （logger_goatbench.py:526-533）。若拿终点正前那张当目标图，
        题目退化成「找一张和给定图一模一样的图」，不理解物体也能做对。
```

### 3.5 相机高度不变量【后·有据】

```
判据    camera.y − 原始可达点.y == 0.599 ± 0.01
        （0.599 = THOR 默认 0.675 − SAGE 修正 0.076）
代码    thor_render_poses.py render 循环，ix==0 时核一次
生效    2026-08-15
依据    SAGE sensor_height = 1.5（process_HM3D_data.py:1105）
```

⚠ **该断言首版按绝对 `camera.y ≈ 1.5` 判，是错的** —— 不少房子的可行走面不在 y=0。
误报 27 次，已改为相对不变量。**误报挡掉的房子恰好就是 §2.3 那批**，属巧合，
现由 §2.3 正式判据接管。

---

## 4 · 失败包与归因级排除

### 4.1 进归因池的条件【前】

```
episode 层   outcome ∈ {fail_wrong_place, fail_timeout}
             ★ 排除 abort_parse / abort_setpoint（没有轨迹）
             ★ 排除 success
决策层       regret_m > 0        且      候选数 ≥ 2
每 subtask   最多 5 条（per_subtask_cap，按 regret 降序取）
总量         top 200
代码         sage_decisions.py:build_attrib_pack
```

> `per_subtask_cap` 【后·有据】：第 1 轮实测不限额时 Top5 subtask 占 49%、
> 92/200 来自仅 5 个 timeout episode、goal_type 从 99/91/88 歪成 141/36/23。
> 依据是"聚出的必须是普遍机制而非少数 episode 的特异性"，两臂不适用（只 D 侧有归因）。

### 4.2 abort 的处置【前】

```
abort_parse / abort_setpoint 的 subtask **不进归因池**，但**必须计入 abort_rate**
第1轮  55/278 = 19.8%（闸门 ≤0.30 通过）
```

**不许**把 abort 从分母里去掉来美化成功率。

### 4.3 ★ 开训前难度筛（r1b 起）【后·有据】

```
判据    用 π_0 以「与 GRPO rollout 完全相同的采样参数」跑每个候选训练样本 n 次，
        ★ 留 = 组内奖励**极差 > 0**（advantage ≠ 0）**且非全对**
            span = 0                     无梯度          → 丢
            全对（pass_rate = 1）        已经会了        → 丢
            其余（含四条全错但错得有轻重）可学            → 留
        再按房子限额防集中（top_house_share ≤ 0.35），最后两臂裁到精确相等
代码    prefilter_difficulty.py:{MIN_KEEP_PER_ARM=300, MAX_TOP_HOUSE_SHARE=0.35,
                                 TRIM_SEED=47}
        裁齐的臂内 seed 由 SHA-256("47:<arm>") 稳定派生，禁用 Python hash()
        （否则会受 PYTHONHASHSEED 影响，Mac/A100 的 keep-list 不同）
生效    2026-08-16（判据于 2026-08-16 晚更正，见下）
依据    ★ 第 1 轮 probe 实测：effective_group_rate D 0.1434 / R 0.0868
        ⇒ 名义 20 步的**有效步数只有 2.9 / 1.7**，86–91% 算力在恒零梯度上空转。
        判据本身是 GRPO advantage 的定义（组内奖励全同 ⇒ advantage ≡ 0），
        不是看结果挑的；等价于 DAPO 的 dynamic sampling。
```

**添加时机**：看到第 1 轮训练结果之后。**两臂对称执行，用同一个 π_0、同一把尺。**

⚠ 两个必须分开报、不许合成一个数：

```
keep_rate 的两臂差   = 机制层结果（配方是否产出更多可学决策点）
裁齐后的 SR 对照     = 任务层结果（预算相等下配方是否更有用）
```

⚠ **若筛完每臂不足 300**，那是"配方造不出难点"，须回生成端放量或改配方；
**不许降 `pass_threshold` 或放宽 `MIN_KEEP_PER_ARM` 把简单样本塞回去。**

---

#### ★ 判据更正（2026-08-16 晚）—— **发生在看到闸门失败之后，完整披露**

**首版判据（doc 与 code 一致）**：按 `pass_rate` 分三类，`pass_rate == 0`
（四条全错）一律丢。**这是错的。**

`nav_v1` 的奖励**不是二值的**：

```
+1.0 ~ +1.9   选对（Memory 还叠答案文本相似度）
−0.35         类别对，图索引或 Object 索引错
−0.8          类别就选错了
−9.0          格式坏
```

GRPO 的 advantage 是组内均值/标准差归一化，**当且仅当组内奖励全同才恒 0**。
一组 `{−0.8, −0.35}` 四条全错、但错得有轻重 ⇒ 组内有方差 ⇒ **advantage ≠ 0
⇒ 真有梯度**，它教的是"至少先把类别选对"（即何时该停止探索）。
首版把这些全丢了 —— 那是把 DAPO 的 dynamic sampling（**二值**奖励下
`accuracy ∈ {0,1}` 恰等价于零方差）错译到了 shaped reward 上。

**披露三点，一点不藏**：

1. **时机**：更正是在 r1b 闸门判 FAIL、我复核原始产物时发现的，
   **在看到结果之后**。按 §1 的记号，这条属于【后】。
2. **方向对自己有利**：更正后闸门从"不过"变成"过"（每臂 253 → 373）。
   这正是本文档要防的模式，所以必须由 PI 批准，且论文必须显式报告。
3. **但它不制造正面结果**：本轮的主结果是两臂 `keep_rate` 之差，
   更正后**更趋近于零**（+0.0061 → **+0.0000**）。更正只解除阻塞，
   不改变结论方向。

**辩护（也一并记下，供审稿人自行判断）**：本条 §4.3 的「依据」一栏从写下之日起
就写着"判据本身是 GRPO advantage 的定义（组内奖励全同 ⇒ advantage ≡ 0）"
—— 即**文档自述的原理一直是 span，落到判据栏和代码里却写成了 pass_rate**。
同一仓库里 `probe_nav_reward`（卡 24 起，【前】）用的一直是 span。
所以这是"实现与自述原理不符"的 bug，不是新造的规则。
但**发现它的时机确实在看到失败之后**，故仍按【后】计。

**r1b 两种判据的数并列如下，论文两个都报**：

```
                        D 臂                R 臂          Δ        闸门(≥300)
pass_rate 口径（首版）   256 (0.2457)        253 (0.2396)  +0.0061   ✘ 不过
span 口径（更正后）      373 (0.3580)        378 (0.3580)  +0.0000   ✔ 过（裁齐 373）
```

⚠ **首版还有一处口径错**：`effective_group_rate_before` 本应与
`probe_nav_reward` 同口径（span），却填成了 mixed 占比。
因此 A100 回执里「r1b 0.2457 vs r1 0.143」是**拿两种口径在比**。
同口径（span）的正确对照是：

```
r1  object          D 0.143  R 0.087   Δ=+0.056  z=1.99  p≈0.046
r1b description+image D 0.420  R 0.397   Δ=+0.024  z=1.10  p=0.272
```

★ 换题面把有梯度的组从 ~12% 抬到 ~41%（这是 r1b 要解决的问题，**解决了**）；
但**两臂的机制层差异同时消失**。两件事都要报。

### 4.4 ★ 训练 / 评测 prompt 必须逐字一致【后·有据】

```
判据    tools.stage_a.prompt_parity check --sage-root <SAGE>  退出码 0
        两侧构造器喂同一组合成候选，图片载荷换占位符后逐行 diff
        训练侧 verl.utils.nav_dataset.build_nav_prompt          （补丁 0004 抽成模块级）
        评测侧 src.eval_utils_gpt_goatbench.format_explore_prompt_evolver
生效    2026-08-16
依据    ★ 第 1 轮实测：probe 全绿（索引熵 1.968/2.0、lift +0.6）而评测 SR 不动。
        逐行比对查出六处错配（索引口径 / Memory 答案字段 / 子图 / 目标图位置 /
        frontier 标签 / system 角色）。补丁 0001 修塌缩时把索引改成全局，
        本身就是其中一处。
```

**允许的差异只有一类**：图片内容（训练给路径、评测给 base64）。
措辞、空白、标点、索引写法一律必须相同 —— "看起来差不多"正是第 1 轮翻车的地方。

⚠ **补丁 0004 取代 0001。** 已打 0001 的 checkout 必须先 `git apply -R` 撤销。

---

## 5 · 闸门（判据写死在代码，跑完不许改）

| 闸门 | 阈值 | 代码 | 状态 |
|---|---|---|---|
| `parse_ok_rate` | ≥ 0.50 | `sage_decisions.py:GATES` | 【前】 |
| `abort_rate` | ≤ 0.30 | 同上 | 【前】 |
| `multi_cand_rate` | ≥ 0.30 | 同上 | 【前】 |
| `n_regret_pos` | ≥ 100 | 同上 | 【前】 |
| `top_goal_share` | ≤ 0.35 | `derive_facts` / 卡 46 | 【前】 |
| `disjoint` | = 1 | 同上 | 【前】 |
| `n_val_houses` | > 0 | 同上 | 【前】 |
| `contradictions` | = `[]` | 同上 | 【前】 |
| recipe 词数 | ≤ 20 | `decision_attribution.py:MAX_RECIPE_WORDS` | 【前】 |
| D 臂类数 k | 3 ≤ k ≤ 6 | 卡 48 | 【前】 |
| 双臂可比性 | 8 条全过 | `decision_attribution check-arms` | 【前】 |
| 每臂成功栋数 | ≥ 20 | `run_round.sh` | 【前】 |
| **难度筛后每臂样本数** | ≥ 300 | `prefilter_difficulty.py:MIN_KEEP_PER_ARM` | 【后·有据】§4.3 |
| **难度筛后 top_house_share** | ≤ 0.35 | `prefilter_difficulty.py:MAX_TOP_HOUSE_SHARE` | 【后·有据】§4.3 |
| **两臂训练样本数** | 精确相等 | `prefilter_difficulty match` | 【后·有据】§4.3 |
| **训练有效步数** | ≥ 100 | `train_log` 逐步 `effective_group_rate` 累加 | 【后·有据】§4.3 |
| **评测确定性** | π_0 两跑逐题相同 | `eval_compare noise` → `deterministic` | 【后·有据】`EVAL_PROTOCOL.md` |
| **ΔSR 可报性** | \|Δ\| > 噪声地板 且 McNemar p<0.05 | `eval_compare compare` → `verdict` | 【后·有据】同上 |
| **★ 训练/评测 prompt 对拍** | 逐字一致 | `prompt_parity check` → 退出码 0 | 【后·有据】§4.4 |
| **description 目标唯一** | 三条判据全过 | `goal_specs.describe_by_asset` | 【后·有据】§3.3 |
| **image goal 异视角** | 方位角差 ≥ 60° | `render_goal_image` | 【后·有据】§3.4 |
| **两臂题面类型分布** | 逐类相同 | seed 0=description / seed 1=imagegoal（写死） | 【前】 |

> 后四条为第 1 轮结果暴露的缺口，2026-08-16 加入。**第 1 轮的数不追溯适用** ——
> 第 1 轮 SR 主表按新闸门判为 `INCONCLUSIVE`，见 `paper/rounds/r1/R1_ANALYSIS.md`。

---

## 6 · 改动流程（冻结后）

任何排除规则的新增或修改，必须：

1. 在本文加一条，写明**阈值 / 代码位置 / 生效日期 / 依据 / 添加时机**
2. 标注【前】【后·有据】【后·无据】
3. **两臂对称执行**，并对**已产出的数据重跑**，不许只对新数据生效
4. 若属【后·无据】，**必须在论文里显式报告**该规则及其对结果的影响
5. 经 PI 批准

---

## 7 · 第 1 轮的排除记账（供论文表格直接引用）

**以下为 `arm_filter` 实测（`paper/rounds/r1/arm_filter.json`），非推算。**

```
                              D 臂            R 臂
生成任务                       50              50
  生成失败（§2.1）             −5              −1
生成成功                       45              49
  可达点过少（§2.2）           −2              −2
  navmesh 在家具上（§2.3）     −6              −7
健康                           37              40
  裁齐（§2.4，seed 47）        −0              −3
────────────────────────────────────────────
最终每臂                       37              37      exactly matched
```

> **两个已作废的版本，一并记录以免混淆：**
> - 2026-08-14 首次打包 **42/42** —— §2.3 判据尚不存在，包里含 13 栋
>   navmesh 在家具上的房子。**已作废。**
> - 2026-08-15 的重渲（D-train 34 栋 2238 帧等）—— 在写错的**绝对**相机高度
>   断言下渲的，误挡 14 栋（恰好多数是病灶，属巧合）。**已作废。**

渲染级排除（§3）与归因级排除（§4）的逐条计数，见各轮
`paper/rounds/rN/exclusions.json`。

---

## 8 · r1b 的排除记账

**房子沿用第 1 轮筛后裁齐的同一批 37+37 栋** —— 只换题面类型，
生成端与健康筛不重跑，`§2.1–2.4` 的账原样继承。本轮新增的只有渲染级。

```
                                        D 臂            R 臂
每臂房子 × 2 seed（目标 episode）         74              74
  渲不出 image goal（§3.4）              −4              −8
  轨迹太短（§3.1，【前】）                 −3              −0
  无唯一描述（§3.3）                      −1              −0
  正对着都拍不到（§3.2，【前】）            −1              −0
渲染成功                                 69              66
  逐题面裁齐（balance_arms，seed 47）     −6              −3
──────────────────────────────────────────────────────
最终每臂                                 63              63    逐题面精确相等
  train  description 27 ｜ imagegoal 22
  val    description  7 ｜ imagegoal  7
视角帧                            train 1857 / val 483   train 1878 / val 444
Object 0 裁图                     train 1379 / val 355   train 1344 / val 299
image_goal 图                     train   22 / val   7   train   22 / val   7
房子数                            train 30 / val 7       train 29 / val 7
```

**必须在论文里报的不对称**（与 `§2.1` 的生成成功率不对称同源）：

```
渲染失败    D 5 ｜ R 8          —— 但成因完全不同
  D：4 image goal + 3 轨迹太短 + 1 无唯一描述 + 1 正对拍不到
  R：8 image goal，其余全 0
```

D 的失败散布在四种成因上，R 全部集中在 image goal。
`balance_arms` 只抹平了它对训练预算的影响，**成因差异本身是关于配方的事实**。

**其他要报的数**：

```
image goal 异视角率（§3.4）   D 25/29 = 0.86 ⚠ ｜ R 27/29 = 0.93
  D 略低于 0.90 —— 4 栋房子在目标附近找不到方位角差 ≥60° 的可达点。
  已逐条落盘 image_goal_info.distinct_from_terminal，可统计、不静默。
  ★ 下一轮把 render_goal_image 的搜索半径从 4.0 m 放宽到 8.0 m
    （与 find_view_pose 一致，终点位姿按构造必在 8 m 内可见 ⇒ 不会再渲不出），
    但**r1b 不改** —— 改了指纹就变，已渲的 126 个 episode 全部作废。

★ 终点正前（Memory 答案图）的 Object 0 = 目标物体   126/126
  这条是硬要求：补丁 0005 下选错 Object 记 −0.5，答案图的裁图必须就是导航目标。
```
