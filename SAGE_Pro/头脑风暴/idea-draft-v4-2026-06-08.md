# IPV-Nav v4：世界模型驱动的导航世界生成（Topology-first World Generation for Navigation）

> 草稿版本：v4 ｜ 日期：2026-06-08 ｜ 状态：方向已收敛，待 Phase 0 闸门验证
> 前身：IPV-Nav v3（idea-draft-IPV-Nav-2026-05-25.md，保留 H\*/predict-verify 内核）
> 配套：discussion-note-WM-Nav-Gen-2026-06-05.md、experiment-plan-Phase0-2026-06-05.md
> 关联前作：SAGE（本组）｜ 主要对照：IMAC、SimWorld Studio、TongSIM、UED（PAIRED/ACCEL）、Dreamer

***

## 1. 一句话总结（必填）

> 一句话：**把整套方法做成一个"世界模型"——它先生成带语义的导航拓扑图、确定性编译成可交互的 UE5 场景，agent 在其中从局部观测预测候选分支的后果（predict-verify），用 UE5 的 grounded 真值训练导航策略 π；并用"预测器 M 的认知盲区"驱动下一轮世界生成，从而练出更泛化的 π。**

***

## 2. 一段话总结（必填）

- 一段话总结：

  现有具身导航要么靠专家轨迹离线模仿（分布漂移、误差累积），要么靠人工 RL 奖励（设计难、样本低效）；而最新的自动环境生成（IMAC、SimWorld、TongSIM）要么在**想象的潜空间**里训练（无 grounding、继承世界模型偏差），要么用**策略成功率/随机多样性**驱动生成。本 idea 面向具身导航/EQA 研究者，提出一个**自洽的闭环世界模型**：以 **topology-first** 方式生成带语义的导航拓扑图，**确定性编译**成 UE5 可交互场景（grounded 真值 + 免费导航 GT），预测器 **M**（冻结 V-JEPA 2 + 动作条件头）从局部观测预测分支后果、由 UE5 校验（H\* / predict-verify），策略 **π** 用 grounded 效用做偏好学习（无专家轨迹、无人工奖励）。关键差异化在外环：**用 M 的认知缺口（而非策略成功率）驱动生成**，专造让 M 困惑的世界。现在值得做：UE5↔Python（SPEAR）、拓扑生成、V-JEPA 2 已成熟，可低成本搭出 grounded、非循环、可画饼且有游戏潜力的闭环。

***

## 3. 一页纸总结（必填）

### 3.1 背景 & 问题

- 当前现状 / 痛点：
  - 离线模仿 → 分布漂移、误差累积；人工 RL 奖励 → 难设计、低效。
  - 自动环境生成新浪潮但有缺口：IMAC 在**潜空间想象世界**里训（无 grounding）；SimWorld 用**策略成功率**驱动课程；TongSIM 用**随机多样性+人工过滤**。三者生成几乎都被**外观/语义合理性**驱动，**不为导航结构而设计**。
- 为什么现有做法不够好：没有人用 **agent 自主构建的世界模型本身**去驱动场景生成，也少有"grounded 真值 + 免费导航 GT + 非循环"的自监督导航闭环。

### 3.2 目标 & 成功标准

- 对谁有改变：给具身导航/EQA 研究者一个**不需专家轨迹、不需人工奖励、OOD 更鲁棒**的训练范式 + 一个 grounded 可生成的世界模型闭环。
- 成功指标：
  - π 在 held-out / OOD（UE5）+ **HM3D 真实扫描迁移**上 SR/SPL 不低于（最好高于）基线。
  - **核心主结果**：朝"M 盲区"生成 比 朝"策略 regret"生成（IMAC/UED 路线）更能提升 π（E4 bake-off）。
  - predict-verify 信号有效性（E1 偏相关）+ 导航瓶颈确在 M 预测（E2）。

### 3.3 核心方案（High-level）

**顶层框架**：整套方法 = 一个世界模型（POMDP 闭环 `agent→action→state→observation→back`；renderer/simulator/planner 三投影 + 一个超出经典 loop 的"世界生成"外环）。

**内外双环**：

- 外环（世界生成）：**G** 生成带语义拓扑图 → **Graph-to-UE 编译器（Editor Python）** 确定性实例化 UE5 场景。生成方向由 **M 的认知缺口**条件化（novelty 之根）。
- 内环（感知–预测–行动，全在 UE5/SPEAR）：UE5=simulator+renderer 出 grounded 真值与局部观测；**M** 从一瞥预测候选分支后果；**π** 据预测选 waypoint 并执行；UE5 校验 M（predict-verify）。

**语义 GT schema（甜区）**：branch/region 级、方向索引的导航 latent，三头——①grounded 标量（目标进展/死胡同/reach horizon，引擎真值，管决策、喂 π）；②region-latent（冻结 **V-JEPA 2** 编码"沿分支 k 步短 clip"，管"那边是什么"）；③图结构（度数/betweenness/hub·走廊·死胡同，导航原生）。M 蓝图 = **V-JEPA 2-AC**（冻结编码器 + θ\_b 条件预测头）。

**关键设计决策**：

- 语义 GT = 构造时注入（(i)）；几何 GT = 构造/引擎免费（无需 A\*）。
- 必配**部分可观测**（observation≠state），否则 (i) 注入消掉 novelty。
- **闭环不变量**：verify 永远来自 UE5 grounded state，M 不给自己打分（编码器冻结 + GT clip 由 UE5 揭示）→ 非循环。
- 平台：**UE5+SPEAR 主域**；**HM3D 导航泛化验证**。M 离线训练绕吞吐；greybox 带基础材质。
- **核心赌注（可证伪）**：导航瓶颈在 M 预测质量，故"M 猜错的场景 ≈ 导航最该练的场景"。
- 交付物 = 导航策略 π。

### 3.4 风险 & 开放问题

- 最大不确定性：
  - **核心赌注**是否成立（瓶颈是否在 M 预测）——不成立则退回 regret 驱动，撞 IMAC/UED。
  - **差异化**：UED 正往"不确定性补 regret"漂（2502.05726）；护城河须是 `grounded UE5 + 导航拓扑免费 GT + 盲区信号` 的组合，非单一信号。
  - greybox×V-JEPA 域差；navmesh 运行时重建；UE5 吞吐；编译器拓扑-几何一致性。
- 需先验证的关键假设（Phase 0 闸门）：
  - H\*：partial-obs→unseen-region-latent 的 predict-verify ⟂ 视觉变化 且 与效用相关（E1）。
  - 导航瓶颈在 M 预测（mini-E2 / E2）。
  - grounded 偏好学习超 zero-shot（E3）。
  - 盲区信号 ≥ regret（E4）。

***

## 4. 相关工作 & 参考文献

- [IMAC / Imagined Autocurricula](https://arxiv.org/abs/2509.13341) — **最近邻**：世界模型潜空间想象环境 + UED 自动课程。差异：我们 UE5 grounded 非循环；盲区信号而非 regret。
- [SimWorld Studio](https://arxiv.org/abs/2605.09423) — UE5 + 编码 agent 自动生成 + 协同进化（策略成功率驱动，+18 SR）。我们用 M 盲区驱动；用作 policy-success baseline。
- [TongSIM](https://arxiv.org/abs/2512.20206) — UE5 通用平台 + 随机多样性程序化生成 + 人工过滤。我们目标函数相反（主动求困惑场景）。
- [Improving Environment Novelty Quantification for UED](https://arxiv.org/abs/2502.05726) — 指 regret 忽略 novelty（差异化警示来源）。
- UED：PAIRED（Dennis 2020）/ PLR・Robust PLR（Jiang 2021）/ ACCEL（Parker-Holder 2022）— 外环近邻，查重高危。
- 盲区度量支点：ICM（Pathak 2017）/ RND（Burda 2018）/ Disagreement（Pathak 2019）/ Plan2Explore（Sekar 2020）/ VIME・BALD / ALP-GMM（Portelas 2020）/ Kendall\&Gal 2017。
- [V-JEPA 2 / V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) — ②头冻结编码器 + M 蓝图（冻结编码器 + 动作条件预测头）。
- JEPA（LeCun）；Navigation World Models（Bar 2025）；Dreamer（想象训策略思路来源，区别：偏好学习非 RL）。
- [SPEAR](https://github.com/spear-sim/spear) — UE5↔Python 内环/渲染/Gym（Intel Labs，14K+ UE 函数、1080p\@56fps→NumPy、MIT）。
- 前作 SAGE（本组）；World Labs《A Functional Taxonomy of World Models》（顶层框架来源）。

> 差异化定位：**首个用"grounded UE5 拓扑生成 + 免费导航 GT + M 认知缺口驱动生成"的自监督导航世界模型闭环**（前提：核心赌注成立）。

***

## 5. TODO & 下一步

- 接下来 1–3 个小步骤（Phase 0，详见 experiment-plan）：
  1. **Stage A**：手搓 2 个带材质家庭室内 greybox 场景 + 打通 SPEAR/navmesh；做 **E0**（V-JEPA 2 可分性：灰盒 vs 带材质）。
  2. **mini-E2**：oracle / no-M / M-guided 三组 π，验"导航瓶颈是否在 M 预测"（Stage A 闸门）。
  3. 过闸 → Stage B：Editor Python 编译器 + 离线数据采集 + M/π 训练代码 → Stage C：E1（predict-verify 偏相关）、E2-full、E3、E4（盲区 vs regret bake-off）。
- 需要先回答的问题：
  - 核心赌注（瓶颈在 M 预测）是否成立？→ 决定整条"盲区驱动生成"逻辑。
  - latent 轴在 UE5 greybox 上是否活？→ E0 裁决。
  - 与 IMAC/PAIRED 的差异化段落（审稿人第一刀）需尽早成文。

