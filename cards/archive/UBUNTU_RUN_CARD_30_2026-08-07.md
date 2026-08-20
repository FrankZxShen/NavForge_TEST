# Ubuntu 执行卡 · 第三十张 · 2026-08-07

> **PI 拍板（2026-08-07）：路线从"造世界结构"改为"造与失败原因相关的环境"。**
>
> > "我们不是造什么世界结构，而是构建**与失败原因（高层策略，并非简单碰撞或撞墙）
> >  相关的环境**，让策略在其中训练。比如：失败原因 = 策略选择卧室寻找马桶；
> >  生成 = 多个卧室和厕所，但需要训练策略选择靠近厕所的 frontier 进行探索。"
>
> 🚩 **PI 同时批准（条件式）**：**本卡 1–3 通过之后，开始安排放量与训练。**
> 本卡仍然不放量、不训练 —— 但这是最后一张这样的卡。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export HOLODECK_ROOT=<Holodeck 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 这次转向是在替 D6 讨回公道，不是新方向

`idea.md` **自己内部就矛盾**：

| 位置 | 写的什么 |
|---|---|
| **§7 D6**（2026-07-28b，**已采纳**） | 旋钮词表由 Agent 从含**房间类型 / 物品类型**的失败诊断中生长；**decoy 从「首个旋钮」降级为一条待验证假设** |
| **§9.3 表** | **decoy 🆕 = 首个旋钮，主力** |

**一个说降级，一个说主力。** 后来全按 §9.3 走了——因为 decoy 好造、好量、好出 CI。
**这是一次"往容易的地方漂"，PI 现在把它拽回来。**

三条支撑证据（都是我们自己的数据）：

1. **几何旋钮惩罚的是规划器不是策略**：decoy（欧氏近/测地远）惩罚任何按距离贪心的东西，
   与语义推理无关；冻结的 `FrontierBody` 用"选欧氏最近 frontier"，它在 decoy 上失败
   **是构造出来的**，不是学出来的。
2. **可训头部空间只在语义上**：D6 的依据原文 —— PointNav 下贪心 frontier 的
   `path_ratio` 中位数只有 **1.05–1.17**，**没有可训空间**。
3. **它和训练单位同构**：`NavDataset` 每条样本就是一次 frontier 决策，
   问的正是 "Where can I find X?" —— **"找马桶进了卧室"就是这条样本答错的样子，零转换。**

**⭐ 顺带消掉一个大风险**：我原本准备写"测 Holodeck 控不控得住拓扑"——那**从没验过**，
而且很可能不行（LLM→求解器，连通性未必听指挥；Infinigen 已证实求解器会"解不出来也照样返回场景"）。
**而语义旋钮要的东西卡 20 已经验过了**：5/5 场景房间数恒为 6，153 类物体。
**房间组成和物体类型正是 Holodeck 最擅长的。** 路线风险实质下降。

---

# PART 1 · 随附两个模块

## `knob_dsl_semantic.py`（新增，20/20）—— 语义旋钮的闭合词表

**架构不是新发明的**：`world_dsl.py`（649 行，v8 §2 已建）里那三条纪律照搬——

```
① 词表闭合：spec 里出现词表外的键/值一律 raise，绝不"尽力理解"
② 配对对照：treatment 与 placebo 只差一处，其余逐字相同
③ 生成即拒绝：几何类不做预测式约束满足，造一批挑符合的
```

⚠ 而 `world_dsl.py` 的 docstring 第 4 行写着 **"手写 spec（不经 Agent）"** ——
**机器早就造好了，方向盘一直空着。** 本模块是装方向盘的第一步。

**原语分两类，落地方式不同：**

| 类型 | 怎么落地 | 依据 |
|---|---|---|
| **语义**（房间类型/数量、目标归属） | **编译**进 Holodeck query | 卡 20 实测可控 |
| **几何**（测地排名、decoy） | **拒绝采样**——造一批留符合的 | 求解器未必听指挥 |

编译出来长这样（**确定性模板，Agent 只填槽不写自由文本**）：

```
treatment : An apartment with 1 bathroom, 3 bedrooms, 1 kitchen, 1 hallway.
            Place exactly one toilet in the bathroom.
            Do not place any toilet in the bedrooms.
placebo   : ……只把 toilet 换成 chair，其余一字不差
```

关键自测：

```
[PASS] ★ 词表外字段一律 raise（Agent 发明 trap_frequency 那类）
[PASS] ★ 干扰房间只有 1 间 ⇒ raise（排除法就能过，构不成语义混淆）
[PASS] ★ 先验不支持这个混淆 ⇒ raise（不许凭空断言语义关系）
[PASS] ★ 安慰剂只差 target_object，房间组成逐字相同
[PASS] ★ 安慰剂物体必须先验中性，不中性就 raise
[PASS] ★ 几何臂不进 query（Holodeck 未必听得懂 ⇒ 靠拒绝采样）
[PASS] ★ 分叉处 frontier 全通向同类房间 ⇒ 判出来（这条 episode 白造）
[PASS] ★ 同一栋房子换 near 臂 ⇒ 不过（几何臂真的在筛）
```

**倒数第二条最容易漏也最致命**：若所有 frontier 都通向同类房间，
"选靠近厕所的那个"根本无从谈起——与卡 24 的"起点就看得见目标 ⇒ 任务退化"同类。

**先验查表是硬要求**：`lift(toilet|bathroom)` 必须 >1、`lift(toilet|bedroom)` 必须 <1，
查的是**冻结表 `48cd8df1…`**。**不许 Agent（也不许我们）凭空断言语义关系。**

## `agent_gate_cite.py`（新增，10/10）—— 第四层闸门，欠了十张卡

卡 19 的 Agent 8/8 全过闸，但引用摊开一看：

```
· 5 条机制引用同 3 条决策（复用）
· 7 条引用全部来自 A 臂（没插墙），而 M7 讲的恰恰是插墙之后
· M4 / M6 的 observable_signature 与自己引用的决策相互矛盾
```

当时的闸门只查 `evidence_decisions` **非空** —— 非空它当然满足，**形同虚设**。

本模块查**引用支不支持这条主张**，四项，全部只用模拟器产出的既成事实
（`regret_m` / `arm` / `was_best`），**从不问 Agent"你是不是对的"**（C1 不变式）：

```
[PASS] ★ 复刻卡 19：讲插墙却只引 A 臂 ⇒ 判出来
[PASS] ★ 签名与被引用决策矛盾 ⇒ 判出来（说 regret=0，引的是 regret=5）
[PASS] ★ 签名写成空话（不可判定）⇒ 判出来
[PASS] ★ 复刻卡 19：5 条机制共用同 3 条决策 ⇒ 判出来
[PASS] ★ 整批 6 条里只有自洽的那条过
```

⚠ **写这个闸门时我自己踩了两个 bug，是自测抓出来的**（都已修，值得你们知道）：
① 正则 `chosen...optimal` 会被 `sub-optimal` 误命中，两个谓词互斥 ⇒ 任何决策都判不成立；
② 只有 1 条机制时"复用率" = 1/1 = 100%，把自洽的机制误杀。
**闸门本身也需要被测——这是第三次了。**

---

# PART 2 · 任务

## 1 · 自测 + 手写第一个语义旋钮

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.knob_dsl_semantic --selftest    # 20/20
python -m tools.stage_a.agent_gate_cite   --selftest    # 10/10
```

**第一件正事：先查先验表**——`room_type_confusion` 成不成立，要冻结表说了算：

```bash
python - <<'EOF'
from tools.stage_a.semantic_prior import group_of
for obj in ("toilet", "chair", "bed", "sofa", "microwave"):
    print("%-12s group=%s" % (obj, group_of(obj)))
EOF
```

**回执写**：`toilet` 落在哪个 group、`lift(toilet | bathroom)` 与 `lift(toilet | bedroom)` 各是多少。
**若冻结表里查不到 `toilet`，停下回传** —— 换一个表里有的物体做首个旋钮，
**不许绕过先验硬写 spec**（DSL 会 raise，这是设计意图）。

然后写出 spec 并产出四条 query（2 语义臂 × 2 几何臂）：

```bash
python -m tools.stage_a.knob_dsl_semantic --spec c30_spec.json \
  --placebo-object <先验中性的物体> --emit-query
```

## 2 · 造 2×2 各 3 栋，验收，跑冻结执行体

**24 栋（含安慰剂），8 min/栋，16 路并发 ≈ 半天，DeepSeek 约 $0.4。**

| | 语义混淆（treatment） | 安慰剂（中性目标） |
|---|---|---|
| **几何 near** | 3 栋 | 3 栋 |
| **几何 far** | 3 栋 | 3 栋 |

⚠ **几何臂靠拒绝采样**：query 里不含几何约束，所以要**多造一些再筛**。
先造 6 栋看 near/far 的自然分布，**回执报拒绝率**——它决定这条路值不值得走。

每栋都过验收（**没过就丢弃，别进语料**）：

```bash
python -m tools.stage_a.knob_dsl_semantic --spec c30_spec.json \
  --verify-house <house.json> --geo <geo.json> --out <verify.json>
```

`geo.json` 需要两个量，由栅格侧算：
- `geodesic_by_room`：每个房间中心的测地距离（`pathfinder_api` 现成）
- `branch_room_types`：分叉处各 frontier 通向的房间类型（`reference_body` 里有 frontier 提取）

**这一小段接线是本卡唯一要新写的代码**，回执附上来我审。

然后用**冻结的语义 π**（`_d13_v2safe`，E1/E2/E3 断言过）在这 24 栋上跑：

**判据（预注册，只跑一次，改动要披露时间——照卡 5 那套）**：

```
主指标 SPL，以建筑为单位 cluster bootstrap
① B−C（语义混淆 − 安慰剂）的 95% CI **不跨 0 且方向为负**   ← 语义效应成立
② far 臂的 |B−C| **大于** near 臂                        ← 语义与几何冲突时更难
③ 安慰剂臂 A−C 的 CI **跨 0**                            ← 阴性对照，不跨说明管线有偏
```

**②不成立不算失败**——那说明几何臂这个设计维度可以砍掉，是有用的负结果。
**①不成立才是坏消息**：语义混淆造不出可测的失败 ⇒ 这条路线要重想。

## 3 · 把引用闸门接进 a3'' 协议

`a3_protocol.md` 现在有 G1–G4 四条红线，**加第五条**：

> **G5 · 机制必须过引用自洽闸门**（`agent_gate_cite`）。
> 前三层查格式/字段/机制-规格对应，这一层查**引用支不支持主张**。
> 没过的机制**作废，不进旋钮词表**。

并把**分半纪律**写进去（这条是新的，防多重比较）：

> **在一半建筑上提出旋钮，在另一半上确证。** Agent 一口气提 20 个旋钮全测，
> 总有几个碰巧过。这是 C3 的 held-out 纪律延伸到旋钮层。

**本卡不跑 Agent** —— 只把闸门和协议就位。

---

# PART 3 · 做完 1–3 就停，然后等 PI 安排放量

```
❌ 本卡仍不放量（24 栋是验证旋钮，不是语料）
❌ 本卡不训练
❌ 不跑 Agent（先手写 spec 跑通全链路，确认编译器和验收都对）
❌ 不绕过先验表硬写 spec
```

**1–3 全过之后，PI 已批准开始安排放量与训练。** 下一张卡就是放量方案。

---

# PART 4 · 回执模板

```markdown
## 执行卡 30 · 回执

### 1 · 自测 + 先验查表
- knob_dsl_semantic __/20 ｜ agent_gate_cite __/10
- **冻结表里 toilet 的 group = ____**
- lift(toilet|bathroom) = __ ｜ lift(toilet|bedroom) = __
- 选定的安慰剂中性物体 = ____（两边 lift 差 ≤1.25 倍）
- 四条 query 原文：

### 2 · 2×2 造 + 验收 + 冻结执行体
- 造了 __ 栋，验收通过 __ 栋，**拒绝率 __%**
- 几何臂自然分布：near __ / far __ / 其它 __
- 各项验收的失败原因分布：
- **SPL：B−C = __ ｜ 95%CI [__, __]**
- far 臂 |B−C| = __ ｜ near 臂 |B−C| = __
- 阴性对照 A−C 的 CI = [__, __]（**必须跨 0**）
- **三条判据 ①②③ 各自过没过** = ____
- 新写的 geo.json 接线代码（附上）

### 3 · 协议
- a3_protocol.md G5 已加 ✅ ｜ 分半纪律已写 ✅

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；发日志前 `grep -R 'sk-'`。
2. **本卡不放量、不训练**（放量在下一张卡，PI 已条件批准）。
3. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…` 必须不变）——本卡只**读**它。
4. **不改 SAGE / Holodeck 源码**。
5. **任何进入模型上下文的文本一律英文**（G4）。
6. **只在 `szxnzero` 里装包，不动 base。**
7. **判据预注册、只跑一次**；修改判据要写明修改发生在看数据之前还是之后。
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
生成器 / 渲染器 / 数据闸门        ✅  卡 20–29 全部通过
"模型在不在看图"                  ✅  null 臂坐实（48.8% vs 7.1%，p<0.001）
真正的短板                        ✅  explore-vs-answer，有方差、可训
────────────────────────────────────────────────
语义旋钮 DSL                      ⬅  本卡 1–2（第一次按 D6 的原意做）
引用自洽闸门 + 分半纪律           ⬅  本卡 3（欠了十张卡）
放量 + 训 π                       🟢 **PI 已条件批准，等 1–3 通过**
Agent 自主组合旋钮（C1）          ⏸  等训后有值得诊断的失败
```
