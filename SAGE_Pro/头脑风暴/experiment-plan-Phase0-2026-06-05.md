# Phase 0 初步实验方案（UE5-from-start 版）— 世界模型驱动的导航世界生成

> 日期：2026-06-05（v2）｜ 设计于 Mac，执行于 Ubuntu 高性能机（NVIDIA）
> 关联：discussion-note-WM-Nav-Gen-2026-06-05.md ｜ idea-draft-IPV-Nav-2026-05-25.md
> 变更（v1→v2）：UE5 进入主线（不再 Habitat-only）；编译器走 Editor Python；**手搓场景先行**去风险；明确平台分工。

---

## 0. 原则 & 平台分工

- **UE5（+SPEAR）= 主域**：生成、region-latent、内环行动、grounded verify 都在此。HM3D 替代不了（真正的域差是 UE5-render × V-JEPA 2）。
- **HM3D = 导航泛化验证**：π 在真实扫描场景上的迁移测试（"UE5 训练 → HM3D 真实场景"卖点）。
- **去风险第一**：在写全套编译器前，**先手搓 1–2 个 greybox 场景**验掉两个最致命假设；过了再投工程。
- **不变量**：verify 永远来自 UE5 grounded state；M 不给自己打分（编码器冻结 + GT clip 由 UE5 揭示）。
- **吞吐对策**：M 训练**离线化**——一次性采 `(决策点一瞥, 分支 clip, GT)` 元组，离线训 M，每步梯度不付渲染代价；只有数据采集 + π 在线 rollout 付 UE5 吞吐。

---

## 1. 系统组件

- **G 世界生成器**：NetworkX 生成 branch/region 级语义拓扑图（节点、边、目标、遮挡、难度、语义、图结构 GT）。
- **Graph-to-UE Compiler（Editor Python）**：按图确定性 spawn 模块化 actor（房间/走廊/分叉/死胡同/门/遮挡/目标）到算好的 transform；**门框当对齐锚点**；网格吸附；**运行时重建 navmesh（RecastNavMesh runtime generation）**；语义 GT 写成 **actor tag + Custom Depth Stencil**（渲染语义分割自动带回 ID，零额外标注）。PCG 仅留后期装饰。
- **UE5 + SPEAR**：grounded simulator/renderer——真实状态、物理碰撞、navmesh、RGB-D/semantic/depth 渲染、状态读取、rollout、Gym 接口、NumPy。
- **M 预测器**：冻结 **V-JEPA 2** + θ_b-conditioned 预测头（V-JEPA 2-AC 蓝图）；ensemble（≥3）；三头（①grounded 标量／②region-latent／③图结构）；**离线训练**。
- **π 导航策略**：据观测 + M 预测选 waypoint；KTO 偏好优化（grounded branch utility）。**最终交付物。**

工具：Python+NetworkX；UE5 Editor Python（编译器核心）；SPEAR（内环/渲染/Gym）；V-JEPA 2（②头冻结编码器）；SimWorld Studio（**仅** demo/装饰/policy-success baseline）；Gymnasium（环境封装）。

---

## 2. 设置（已定）

- 任务：**ObjectNav 起步**，后续增加 **GOAT + EQA**（GT/评测随之扩）。
- V-JEPA 2：先 ViT-L。短视界 k=2~3。分支 K=3~5。
- greybox：**带最低限度 PBR 材质**（非美术，仅给墙/地/物体不同基础材质色）。
- Stage A：**手搓 2 个家庭室内场景** 起步。

---

## 3. 分阶段执行

### Stage A — 手搓场景去风险（先于全套编译器；最关键）
> 用手搓 1–2 个 greybox 场景，廉价验掉两个致命假设。**No-Go 时不浪费编译器工程。**

- **E0 · V-JEPA 2 可分性（在 UE5 greybox 上，1–2 天）**
  - 目的：UE5 渲染帧在冻结 V-JEPA 2 latent 里能否线性区分导航类别（厨房/走廊/死胡同/hub）。
  - 关键对比：**纯灰盒 vs 带基础材质**（决定 latent 轴在 UE5 上活不活）。
  - 度量：linear-probe / kNN / t-SNE。
  - 判据：带材质 4-way probe 显著 >chance（目标 >70%）→ latent 轴成立；否则上 adapter/LN-tune 或加纹理。

- **mini-E2 · 导航瓶颈是否在 M 预测（核心赌注，手搓单场景）**
  - 设计：oracle 预测（引擎真 latent）／no-M／真实-M-guided 三组 π，比 SR/SPL。
  - 判据：oracle ≫ no-M 且 M-guided 居中并随 M 质量提升 → 瓶颈在预测，赌注成立 → 投编译器；否则"对准盲区生成"逻辑需重审。

- **顺带验**：navmesh 运行时重建能否在 spawn 后生成连通网格（决定内环跑不跑得起来）；SPEAR 的 semantic/depth pass 能否导出 + tag/stencil 能否回读。

> **Stage A 闸门**：E0✅ + mini-E2✅ + navmesh/SPEAR 通 → 进 Stage B。

### Stage B — 基础设施（过闸后投）
- Editor Python 编译器（模块 kit + 锚点 + 一致性校验 + navmesh + 语义 GT 管线）。
- 离线数据采集 harness：批量跑场景，导出 `(一瞥, 分支 clip, 三头 GT)` 元组。
- M（V-JEPA 2-AC 蓝图 + ensemble）、π（KTO）训练代码。

### Stage C — Phase-0 科研裁决
- **E1 · predict-verify 正交性（原 Exp-A 升级，3–5 天）**：held-out 决策点每分支算 PE（②残差）/ VC（视觉变化代理）/ U（引擎效用）；偏相关 `partial_corr(PE,U|VC)` + 混淆占比 + ensemble-disagreement 对照。判据：偏相关显著且混淆占比低 → latent 可靠性轴可用；否则退纯 ①标量。
- **E2-full · 核心赌注（~1 周）**：SR/SPL vs 预测质量（oracle→M→退化）曲线斜率 + gap。判据同 mini-E2，规模化确认。
- **E3 · grounded 偏好基础（~1 周，可并行）**：①效用偏好 KTO 训 π，held-out SR 超 zero-shot？判据：明显超 → 基础成立；否则重想。
- **E3.5 · 训练/部署差距（2–3 天）**：probe-all 上界 vs 1-step-commit+重规划。判据：差距可控 → 部署可行。
- **E4 · 盲区 vs regret bake-off（差异化命门，1–2 周）**：编译器生成场景上，对比生成信号家族 A 残差／B 分歧／C 残差化／D regret／E 学习进度，金标准 = held-out π 增益。判据：B/C ≥ D（regret）→ 核心 novelty 站得住（对 IMAC/UED）。

### 验证（贯穿）
- π 泛化：UE5 held-out / OOD + **HM3D 真实扫描迁移**（导航卖点）。

---

## 4. Go / No-Go 决策树

- Stage A（E0 + mini-E2 + navmesh/SPEAR）❌ → **不投编译器**；E0❌ 修域差，mini-E2❌ 重审盲区逻辑。
- Stage C：E1✅+E2✅+E3✅ + E4(B/C≥D) → 推进 Phase 1 完整飞轮。
- E1❌ 但 E3✅ → 退纯 ①grounded 标量（去 latent 轴），仍可成文。
- E2❌ → 赌注危险，可能退 regret 驱动（撞 IMAC/UED）。
- E3❌ → 暂停重审基础。

---

## 5. 时间线（粗）

```
周 1   ：手搓 greybox 场景 + SPEAR/navmesh 打通；E0
周 2   ：mini-E2（Stage A 闸门）
周 3-4 ：Stage B 编译器 + 离线采集 + M/π 代码
周 5   ：E1 ∥ E3
周 6   ：E2-full ∥ E3.5
周 7-8 ：E4 bake-off + HM3D 迁移验证
```
关键路径：手搓场景 → E0 → mini-E2 →（闸门）→ 编译器 → E1/E2 → E4。

---

## 6. 风险 & 回退

| 风险 | 等级 | 对策 |
|---|---|---|
| greybox 无纹理压垮 V-JEPA latent | 🟡 | E0 带材质对比；不行加纹理/adapter |
| navmesh 运行时重建失败 | 🟡 | Stage A 顺带验，先于编译器 |
| SPEAR UE5.x 兼容/维护 | 🟡 | 尽早确认版本 + semantic/depth pass |
| UE5 吞吐低 | 🟡 | M 离线训练 + 低分辨率 + 多实例 + replay |
| 编译器拓扑-几何不一致 | 🟡 | 一致性校验 + repair/reject 循环 |
| 赌注不成立（E2❌） | 🔴 | 保留 Layer-0 grounded 偏好作论文下限 |
| 撞车 IMAC/UED | 🔴 | E4 正面比 regret，数据说话 |

---

## 7. 产出
E0 可分性报告 → latent 轴裁决；mini-E2/E2 SR-vs-预测质量曲线 → 赌注裁决；E1 偏相关 → H\* 裁决；E3 → 基础裁决；E4 增益曲线 → 差异化裁决；HM3D 迁移 → 泛化卖点。汇总 → Go/No-Go + Phase 1 是否启动。

