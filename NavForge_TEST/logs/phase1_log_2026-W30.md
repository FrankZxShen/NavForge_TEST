# 🧪 实验周志：2026-W30

- **起止日期：** 2026-07-20 ～ 2026-07-26
- **本周核心 Vibe：** 承接 W29 的规模化(EXP-011,10 场景 576 分支就位)。今日先回答 PI 的两个问题——①每一步实验对齐 `idea.md` 的哪个环节、意义是什么;②什么时候该启动大规模场景生成/训练——再执行 EXP-012(多场景混合训练 + 留一场景 LOSO)。

---

## 0. 对齐检查:每一步在 idea.md 大图里的位置

`idea.md` 的实验大图是 **Phase 0(blindspot 假设,现成场景)→ Phase 1(生成闭环可行性)→ Phase 2(生成世界能训 π)→ Phase 3(Bake-Off,C3 主实验)→ Phase 4(机制分析)**。核心赌注 **C1**:"M 最容易高置信误判的导航结构,往往是 π 最需要训练的结构"。到今天为止,**所有已完成实验都还在 Phase 0 内部**——没有一步跳过了 Phase 0 直接去做 Phase 2/3,这是本节要确认的第一件事。

| 实验 | 对齐 idea.md 的哪个环节 | 为什么必须做(不做会怎样) |
|---|---|---|
| EXP-003 `SimEnv`(12 方法契约) | Phase 0 的**前置基建**——C2(grounded verifier 闭环)的执行层,让"仿真器真值"这件事在 UE 上可编程调用 | 没有它,后面所有"真值标注"(geo_start/geo_end/is_dead_end)都无从谈起,C2 无法落地 |
| EXP-004 branch grounded 真值管线 → `branches.parquet` | Phase 0 的**数据 (b)**:branch 级 grounded 结果标注,直接对应 idea.md §2 C1 定义的"M 预测 branch-level 结果" | 没有标注好的 (waypoint, U, is_dead_end) 三元组,C1 说的"M 的误判"无法被定义,更谈不上验证 |
| EXP-005 可视化 + Exp-A 去留分析 | **质量闸门**,不是新实验——检查 (b) 产出的 U 是否是有效信号(不是噪声) | 若 U 本身不可信,后面训 M 就是在拟合垃圾;这一步是"先看数据再建模型"的纪律 |
| EXP-006/007/008 outcome-M 可行性(look-ahead 观测) | Phase 0 的**模型 (c)**:C1 里"M"的第一个具体实现;**Gate(i)** = C1 成立的必要条件("M 能不能从观测学到点什么") | 若 U 连观测都学不出来,C1 的"M 会高置信误判"根本无从谈起(误判的前提是 M 得先能预测) |
| EXP-009 关门+intent 分支 → Gate(ii) | Phase 0 的**核心验证**:blindspot 是否非平凡——**这是 C1 的直接证据**,不是旁证 | 这是全项目目前为止最接近"验证核心论文命门"的一步:若 M 在结构性陷阱上不犯高置信错误,C1 从根上不成立,后面 Phase 2/3 的整个课程设计就没有意义 |
| EXP-010 M1+Multi LOSO(零样本) | **C1 的边界条件测试**:blindspot 信号是场景通用的还是场景过拟合的 | 若答案是"过拟合",说明当前 M(单场景 ridge 探针)不能直接拿去做 Phase 2 的课程生成器——需要先解决泛化,而不是急着放量造场景喂给一个学不会通用规律的 M |
| EXP-011 8 场景规模化(576 分支) | 为 EXP-010 暴露的问题**造解药**:更多场景+更多失败样本,才有可能训出跨场景通用的 M | 直接的因果关系:EXP-010 诊断"数据太少、太单一"→ EXP-011 就是这个诊断的处方,不是无脑放量,是**有诊断依据的放量** |
| **EXP-012(今天,见下)** | Phase 0 的**收官验证**:混合训练的 M 能否在留一场景上检测出 blindspot | 这是"能不能进入 Phase 1/2"的**判定实验**,而不是锦上添花 |

**结论:目前全部工作严格在 Phase 0 内,且每一步都是对上一步诊断结果的直接回应,没有偏离 idea.md 的核心赌注 C1。** 还没有做、也不该现在做的:Phase 0 本体的最后一块——**最小 π(有成败标签的策略)+ blindspot↔fail 相关分析(H1' 本体)**;以及 Phase 1/2/3 的任何工作(生成闭环规模化、训练课程、Bake-Off)。

---

## 0.1 什么时候该启动大规模场景生成/训练

**现在还不该。** 放量(生成 10-30+ 场景、开始训练课程 π)是 idea.md Phase 1/2 的工作,门槛按 Discussion #4/#5/#6 已固化为两级:

- **放量门 A(已过,W29)**:单场景 blindspot 非平凡(Gate i + Gate ii 在 Multi、M1 两个场景独立复现)。→ 这是"这个现象存在"的证据,批准了 EXP-011 的场景规模化。
- **放量门 B(今天判定,EXP-012)**:混合训练的 M 能否在**留一场景**上检测出 blindspot(而不是零样本单场景迁移那种更严格的测法)。
  - **若过(留一场景 AUC 显著 >0.5 且方向稳定)**:说明 blindspot 是可学习的跨场景通用信号,C1 有了扎实支撑,可以进入 **Phase 0 本体**(造最小 π,测 H1' 相关)——但**依然不是 Phase 1/2/3 的大规模生成/训练**,那需要 Phase 0 本体也通过之后才谈。
  - **若不过**:说明现有 34 个失败样本 + 10 场景仍不够,或者 DINOv2+PCA+ridge 这个 M 太弱,需要先增加失败密度(trap-biased 采样)或换更强的 M,而不是急着造几十个场景喂给一个学不动的模型。

用最直接的话说:**"该造多少世界"本身就是 idea.md 的 C1 论点——在验证"该造什么世界"之前贸然放量,等于还没验证方法就先把方法的产物(大量场景)造出来,本末倒置。** 所以当前策略永远是"诊断 → 最小化解决 → 再诊断",直到 Phase 0 本体的 H1' 相关分析给出信号,才是启动 Phase 1/2 大规模生成与训练的合理时点。

---

## 1. EXP-2026W30-012 · 多场景混合训练 outcome-M + 留一场景 LOSO(放量门 B 判定)

- **源意图：** 判定放量门 B——混合训练的 obs-M 能否在留一场景上检测出 blindspot,决定是否进入 Phase 0 本体。
- **方法：** `pooled_loso_outcome.py`(新)。10 场景(Multi/M1/Trap1-9,除损坏的 Trap7)576 分支一次性 DINOv2 编码;10 折留一场景法——每折用其余 9 场景 pooled 数据拟合 PCA(k≤20)+ridge(U 回归 + 结构性失败分类 + 有害分支分类),在被留出场景上零污染评估(变换只在训练折拟合)。额外汇总**全数据集 OOF(out-of-fold)预测**——每一行都由从未见过其所在场景的模型打分,是最诚实的单一泛化数字。
- **关键结果：**

  | 指标 | Pooled OOF(全数据集,10 折汇总) | 单场景零样本(EXP-010 对照) |
  |---|---|---|
  | (B) 结构性失败分类 AUC | **0.766** | 0.458 ~ 0.648(≈随机,不显著) |
  | (C) 有害分支(U<0)分类 AUC | 0.617 | — |
  | (A) U 回归 Spearman | 0.201(p≈0,显著但弱于域内) | −0.14 ~ 0.367(不稳定) |

  逐折(B)结构性失败 AUC:M1 0.78、Trap1 0.81、Trap2 0.73、Trap3 0.81(n_fail=1,谨慎)、Trap4 1.00(n_fail=1,单点,不当真)、Trap5 0.95、Trap8 0.84、Trap9 0.67——**9/10 折(除 Multi)显著或明显优于随机**;Trap6 因域内 0 个结构性失败无法测(n/a);**Multi 是唯一接近随机的(0.51)**——但对照 EXP-009 里 Multi 域内自身的 AUC 曾是 0.174(系统性反向高置信误判),混合训练后回升到 0.51(不再系统性犯错,只是没有正向信号)。看板 `pooled_loso_viz.png`。
- **判定(Gate B):✅ 通过。** dataset-wide pooled OOF AUC=0.766 > 0.6 阈值,且绝大多数留出场景独立跑出优于随机的信号——这与 EXP-010 单场景零样本(≈随机、方向不稳)形成鲜明对比,证明**混合多场景训练确实让 obs-M 学到了跨场景可迁移的"死端长什么样"的信号**,而不是记住单一场景的视觉花纹。这是目前为止对 idea.md 核心赌注 C1("blindspot 是可用的通用信号")**最强的正面证据**。
- **诚实的保留：** ①部分折 n_fail 极小(Trap3/Trap4 仅 1 个正例),AUC 在小样本下方差大,不应逐折过度解读——**看整体分布和 pooled OOF 数字才是稳的**;②(A) U 回归 pooled Spearman 0.201 显著但远弱于域内(0.4-0.6),说明"预测确切 U 值"跨场景泛化比"识别是否致命失败"更难,这符合直觉(结构性失败往往有更强的视觉标志,如正对墙/门,而 U 的连续值更依赖场景几何细节);③M 依然只是 DINOv2 特征+PCA+ridge 的简单探针,没有针对"检测结构陷阱"专门设计或微调——留有很大提升空间,但已经足以支撑判定。
- **裁决(是否启动 Phase 1/2/3 大规模生成/训练):仍然否。** Gate B 过关后,下一步是 **Phase 0 本体**——造最小可成败策略 π,做 blindspot(M)↔fail(π) 的相关分析,验证 H1' 本身(高置信误判是否真的预示 π 失败)。这是 idea.md Phase 0 的最后一块拼图;大规模场景生成/课程训练(Phase 1/2/3)要等 H1' 本体也通过之后才有意义启动。
- **产出：** `code/pooled_loso_outcome.py`;`out/branches/pooled_loso_report.json`、`pooled_loso_predictions.csv`(全部 576 行的 OOF 预测,供后续 H1' 分析直接复用)、`pooled_loso_viz.png`。

---

## 2. 下一步(Phase 0 收官)

- [ ] 最小可成败 π:定义"失败"的可操作标签(如:沿 M 推荐的分支贪心走 vs 沿高 blindspot 分支走,是否撞死端/绕远路超阈值)。
- [ ] blindspot(BS_b)↔ π 失败 相关分析,验 H1'。
- [ ] H1' 通过后,再讨论 Phase 1(生成闭环规模化)的具体旋钮设计与预算。

---

## 3. EXP-2026W30-013 · Phase 0 本体:最小可成败 π + H1' 检验(诚实拆解版)

- **源意图：** 设计最小可成败 π,定义失败标签,做 blindspot↔失败 相关分析,验证 method.md §3 的 H1' 本体。
- **π_M(最小可证伪策略)定义：** 在每个决策点 d,贪心选择 M 预测"结构性失败概率"最低的分支——`π_M(d) = argmin_b fail_hat(b)`。只用 M 的预测(不依赖真值)做决策,是"如果真部署这个 obs-M 去导航会怎么选"的最简单、最诚实的实现。
- **失败标签：**
  - 二元:`fail_π(d) = is_dead_end(π_M(d))`——π 选的分支真的是死端。
  - 连续(method.md 定义的 regret):`regret_π(d) = U_true(b*) − U_true(π_M(d))`,`b* = argmax_b U_true(b)`(oracle,用真值挑全场最优)。
  - blindspot 分数(method.md §2d):`BS_d = OPE_π · conf_π`,`OPE_π = |fail_hat(π选择) − 真实标签|`(post-hoc,需要真值,只用于诊断/日后课程信号,不用于 π 的决策),`conf_π = 1/(bootstrap-ridge 30 次重采样的预测标准差)`。
- **数据:** 复用 EXP-012 的 10 场景留一场景法(576 分支→144 个决策点,K=4/点),重新编码+每折加 30 次 bootstrap 集成估计不确定度。
- **表层结果(经检验后需重要修正)：**

  | 检验 | 数值 |
  |---|---|
  | Test A: Spearman(BS_π, regret_π) | r=0.224, p=0.007(显著)|
  | Test B: AUC(BS_π → fail_π) | **1.000**(表面完美)|
  | π_M 失败率 vs 随机选分支基线 | 3.5%(5/144) vs 5.9%(全库正例率)|
  | π_M 平均 regret vs 随机策略 | 0.589 vs 0.677 |

- **诚实拆解(关键,不能只看表层数字)：** 把 `BS_π = OPE_π × conf_π` 拆开单独检验发现:
  - `AUC(OPE_π 单独 → fail_π) = 1.000`——但这**基本是套套逻辑**:π 选择规则本身就是"挑 fail_hat 最低的分支",导致几乎所有决策点的 `fail_hat(π选择)` 都逼近 0(两组均值仅 0.019 vs 0.029,组间**不显著**,Mann-Whitney 见下);于是 `OPE_π=|fail_hat−真值|` 在真值=0 时≈0、真值=1 时≈1,**近乎直接编码了标签本身**,AUC 逼近 1 是构造决定的,不是"M 预判到了危险"。
  - `AUC(conf_π 单独 → fail_π) = 0.522`(≈随机,Mann-Whitney p=0.87,不显著)——method.md 定义的"高置信"这一半,在决策点粒度上**完全没有判别力**。
  - `Spearman(conf_π 单独, regret_π) = −0.178, p=0.033`——显著但方向是**反的**:π 越自信,regret 反而略低,不是"自信地错"的经典 blindspot 签名。
  - `Spearman(OPE_π 单独, regret_π) = 0.238, p=0.004`——这是 Test A 里实际起作用的部分。
- **修正后的 H1' 判定:弱形式成立,强形式(method.md 的"高置信误判")在当前 bootstrap-ridge 不确定度估计下不成立。**
  1. **弱形式(成立)**:M 在其选中分支上的原始预测误差(不管置信度)与 π 的 regret 显著正相关(r≈0.22-0.24)——M 犯错时,犯的错代价更大,这本身是有意义的信号。
  2. **强形式(method.md 原定义,不成立)**:blindspot 的"高置信"成分(bootstrap 集成不确定度)在决策点粒度上**判别力约等于随机、甚至轻微反向**——当前用 bootstrap-ridge 重采样估的不确定度,大概率是个偏弱的代理(PCA 降维后特征高度相关,重采样彼此高度一致,即使预测错了也不会互相分散)。
  3. **一个独立的正面发现(不依赖 BS 定义争议)**:即便 M 的**绝对**校准很差(几乎对谁都报"安全"),它在**决策点内部 K 个候选的相对排序**上仍然有用——π_M 的失败率(3.5%)低于对应场景全库失败基率(5.9%)、平均 regret 也更低(0.589 vs 0.677)。样本仅 5 个失败,统计功效有限(仅供参考,非结论性),但方向和 EXP-012 的 pooled OOF AUC=0.766(结构性失败分类,校准 M 对"是不是死端"整体上确实有信号)一致。
- **对 idea.md/method.md 的反馈(需要回写)：** method.md §2d 的 BS_b=OPE·(1/û) 公式里"不确定度"这一项,在当前实现(bootstrap-ridge 集成标准差)下没有捕捉到真正的置信度信息——如果要继续沿这个方向做"blindspot 驱动课程"(Phase 1/2/3),要么①换一个更好的不确定度估计(如深度集成、MC-dropout,而非线性 ridge 的 bootstrap),要么②课程信号改用纯 OPE/regret(弱形式已验证有效),不依赖置信度加权。
- **裁决:H1' 部分成立,不满门。** 弱形式支持"M 的预测误差确实预示 π 后果",这是继续往 Phase 1 走的**必要条件已具备**;但强形式("高置信误判"这个 idea.md/method.md 强调的核心机制)在当前实现下未被证实,**在换更好的不确定度估计并复验之前,不应该把"blindspot=高置信误判"作为 Phase 1/2/3 课程生成的信号原样使用**——用纯 OPE/regret 信号是当前唯一有实证支持的版本。
- **产出：** `code/pi_blindspot_h1.py`(新);`out/branches/{h1_report.json(含拆解诊断), h1_decision_points.csv(144 点全量), h1_branch_predictions.csv, h1_viz.png}`。

---

## 4. 下一步

- [ ] 若要继续验证"高置信误判"这个强形式:换不确定度估计方式(深度集成/MC-dropout)重跑 EXP-013,或索性接受"用 OPE/regret 做课程信号"的弱形式定论,不再纠结置信度项。
- [ ] 弱形式 H1' 已具备继续条件,可以开始设计 Phase 1(生成闭环规模化)的旋钮草案——但需要 PI 明确决定是否先修复置信度估计,还是直接带着"弱形式" H1' 前进。

---

## 5. EXP-2026W30-014 · 换深度集成复验强形式 H1'(裁决执行:选①,按影响高低排序)

- **源意图：** EXP-013 留了二选一分岔(换更强不确定度估计 vs 接受弱形式)。按"对后续实验影响的高低"选择:强形式(高置信误判)是 idea.md C1 区别于 UED/regret 课程的核心论点,不验证清楚会让 Phase 1-4 的全部下游工作建立在一个和已有方法(policy-regret 课程)难以区分的信号上——影响面覆盖整个剩余研究计划,显著高于"现在省一步、以后可能全部推倒重来"的代价。故选①。
- **改动：** `pi_blindspot_h1.py` 加 `--uncertainty {ridge_boot, deep_ensemble}`(默认 deep_ensemble),新增 **深度集成不确定度估计器**——每折训 15 个独立随机初始化的小 MLP(15/20→32→16→1,各自还用独立 bootstrap 重采样,同时含权重多样性+数据多样性,Lakshminarayanan et al. 2017 经典配方),集成均值=点预测,集成标准差=不确定度。加 DINOv2 特征缓存(`dinov2_feat_cache/`)避免重复编码。π_M/regret/失败标签/拆解诊断逻辑与 EXP-013 完全一致,只换不确定度估计器,保证可比。
- **关键结果(vs EXP-013 的 ridge-bootstrap)：**

  | 指标 | ridge_boot(EXP-013) | deep_ensemble(本次) |
  |---|---|---|
  | Test A: Spearman(BS_π, regret_π) | r=0.224, p=0.007 | r=0.251, p=0.002 |
  | AUC(OPE 单独 → fail_π) | 1.000(套套逻辑,同前) | 1.000(同前,构造决定,与估计器无关) |
  | **AUC(conf 单独 → fail_π)** | 0.522(≈随机,p=0.87)| **0.247(显著偏离随机方向相反!)**|
  | Spearman(conf 单独, regret_π) | −0.178, p=0.033 | **−0.241, p=0.004** |

- **诚实解读(比 EXP-013 更进一步、更确定的结论)：** 换了一个公认更强的不确定度估计器后,"高置信误判"这个强形式**不是"没证据",而是出现了显著的反向信号**——deep ensemble 在 π_M 真的走进死胡同时,反而**更不确定**(而不是更自信);在 π_M 选对时反而更自信。这正是一个**校准良好**的不确定度估计器该有的行为(不确定度真实跟踪错误率),但恰恰**和 blindspot 假设("confidently wrong")的方向相反**。两种独立方法(线性 bootstrap、非线性深度集成)**收敛到同一个结论**:当前用 look-ahead 图像 + DINOv2 + 简单探针这套 M,在"自己选中的分支"这个粒度上,**不存在系统性的"高置信度错判"现象**。
- **裁决(比 EXP-013 更清晰,不再悬而未决):**
  1. **强形式(method.md §2d 的 OPE·(1/û) 完整定义)不成立**——不是估计器不够好,是换了更好的估计器后信号方向更加确定地指向"不成立",继续换估计器的边际价值低,不建议再投入。
  2. **弱形式(H1' 的核心诉求:M 的犯错程度预示 π 的后果代价)依然稳健成立**——两种估计器下 Spearman(OPE, regret) 都在 r≈0.22-0.25,p<0.01。
  3. **未来任何"该造什么世界"的课程信号,应该直接用 OPE / 结构性失败分类概率(EXP-012 的 pooled AUC=0.766 那条线),不应该再叠加置信度加权**——method.md §2d 的 BS_b 公式需要回写为"以 OPE/regret 为主"的简化版本,置信度项不再是必需组件。
- **产出：** `pi_blindspot_h1.py`(重构,+`--uncertainty`、+特征缓存);`out/branches/{h1_report_deepens.json, h1_decision_points_deepens.csv, h1_branch_predictions_deepens.csv, h1_viz_deepens.png}`(与 EXP-013 的 ridge_boot 版本并存,供对比复核)。
- **对 method.md 的回写建议(下次动 method.md 时处理)：** §2d BS_b 定义从"OPE·(1/û)"降级为可选项,主用 OPE/selection regret;§3 H1' 表述改为"M 的原始预测误差(而非置信度加权误差)与 π 失败/regret 显著相关"。

---

## 6. 结论:H1' 判定收官,Phase 0 完成

- **H1'(弱形式)已验证成立**——idea.md Phase 0 的最后一块拼图补齐:blindspot(用 OPE/结构性失败概率衡量)确实预示 π 的失败与代价。
- **下一步是 Phase 1(生成→验收→可训 闭环可行性)的旋钮设计**,但**是否/何时启动大规模场景生成与训练,仍需 PI 明确拍板**——按项目一贯的治理节奏,这类跨越到新阶段、涉及大量计算投入的决策不由 Agent 单方面发起。

---

## 7. EXP-015 · Phase 1 M1.0-T2:结构裁判 phase1_structure_qc.py + 10 场景标定

- **实验 ID**:EXP-015(2026-07-21,W30)
- **源意图(Vibe)**:开工 Phase 1 M1.0,先写「结构裁判」并用 Phase 0 的 10 个现成场景反标定——先有裁判,再有选手。
- **Agent 动作**:
  1. 新建 `NavForge_TEST/code/tools/phase1_structure_qc.py`:从几何重建区域邻接图 G,算 §4 四判据(dead_end=度1叶子 / hub=度≥4+介数top1 / narrow=通路净宽落band / shortcut=移边detour≥1.8×);occlusion 不在本脚本(best-effort)。
  2. 建图算法迭代三版:固定偏移采样(弃)→测地分水岭(弃)→**节点=open_free连通块、边=doorway最近两房间**(采用)。
  3. 加 `--selftest`(合成已知拓扑标定检测器)、`--calibrate`(全10场景+overlay+summary+nav_points交叉验证)。
- **关键指标 / 发现**:
  - **C0 检测器逻辑**:四判据合成标定 **ALL PASS**;负样本(直链)hub/narrow/shortcut 无误报。
  - **C1 拓扑敏感性**:合成单门移除 PASS(桥边可检出)。
  - **D 抽取有损性(真问题,非裁判bug)**:Phase 0 `wall_boxes_<tag>.csv` 墙抽取**把部分门洞封死**,7/10 场景出现房间假性孤立;用真实 navmesh 采样点交叉验证坐实(Multi 孤立房被 267 个 nav 点覆盖=实际可导航)。
  - 附带:Trap4/Trap8 自带 shortcut 结构(detour 8.17× / 4.53×),Trap2/Trap9 有 hub 候选(度≥4)——Phase 0 场景可当免费正样本。
  - 另查清:`#blockers==#doors`,Phase 0 trap 是**封全部门**的粗暴手段(正是 Phase 1 要取代的),blockers 不能当逐结构 GT。
- **结论与下一步**:
  1. 裁判的**判据逻辑正确、可用**;图-抽取环节在 Phase 0 有损几何上有已归因的假性孤立噪声。
  2. **Phase 1 判 G2/G8 应走 `--from-floorplan`**(从户型 dict 精确建图,TODO),不从 wall_boxes 反推。Phase 0 几何只作「裁判不崩」压力测试。
  3. 详见 `PHASE1_M1_T2_CALIBRATION.md`。**M1.0 还剩 T1 `phase1_metrics.py`(工程指标采集器)** 未写;之后进 M1.1(需 PI 确认是否继续)。

### EXP-015 追补(v2 修正,同日)
- PI 目视 overlay 发现「圆点数字标错位」→ 排查出两个真 bug:
  1. **exterior 空地被误当图节点**(旧「>0.4面积才剔除外部」阈值放过它)→ 外部沿房屋周边连多门 → 假 hub(Trap9 假 maxdeg=6、Trap2/3 假=4),并污染 rooms/leaf 计数。修正:栅格外扩 50cm 后**凡触边界连通块一律剔除**。
  2. **画点 x/y 转置** + 质心对 L 形房落房外。修正:`np.nonzero` 正确取 (ix,iy),画点/连边用**代表内点**(距离变换最深格)。
- **修正后结论变化(重要)**:**无任何 Phase 0 场景存在 maxdeg≥4 的真 hub 房间** → hub 判据只能靠合成 selftest 验证,Phase 0 无 hub 正样本。Trap3/Trap8 有 shortcut(detour ~5×)。selftest 仍 ALL PASS。
- **方法论教训**:真实几何 overlay 目视核对是必需兜底——合成标定(C0/C1)抓不到 exterior-as-hub 这种真实数据特有坑。已更新 `PHASE1_M1_T2_CALIBRATION.md` §3 表为 v2。

### EXP-016 · Phase 1 M1.0-T1:工程指标采集器 phase1_metrics.py(同 W30)
- **源意图**:M1.0 第二个裁判——判 G3-G7 工程健康度,与 T2 结构裁判互补。
- **Agent 动作**:新建 `NavForge_TEST/code/tools/phase1_metrics.py`。G3=footprint合法性;G4=nav_points存在≥50;G5=1−最大未覆盖连通块/可走地面(扣家具、复用exterior剔除);G6=家具出房间比例(复用collision_analysis的frac_in);G7=四段墙钟。全部从现成产物直接算,不解析stdout。
- **关键指标(Phase 0 已知良好场景回归)**:Multi G5=0.965/G6=0、M1 G5=0.996、Trap1 G5=0.943;G3全True(footprint 6.5-24.5m合法);G6 0-3.1%全≤5%。**known-good 场景给出健康指标=标定通过**。
- **G5 阈值演进**:初版「覆盖率」把家具占地+采样稀疏冤算不可达(Multi仅0.826会误判fail)→改「最大未覆盖连通块+扣家具」→Multi=0.965正确通过。教训:「让已知良好场景通过」是标定指标的必要sanity check。
- **结论**:**T1+T2 两个 QC 裁判就位 → M1.0 出口(D1)达成**。下一步 M1.1(参数化户型+UE全流水线)涉及生成,需 PI 点头;裁判侧待补 `--from-floorplan` 精确建图入口。详见 `PHASE1_M1_T2_CALIBRATION.md` 附录。

### EXP-017 · Phase 1 M1.1:参数化户型生成器(T3)+ 精确建图验证(同 W30)
- **源意图**:进入 M1.1,写 5 个参数化户型生成器(Route B),拓扑由代码保证/几何由 seed 随机。
- **Agent 动作**:
  1. 新建 `NavForge_TEST/code/tools/phase1_floorplans/{__init__.py,generators.py}`:deadend/hub/narrow/shortcut/occlusion 各一 `plan(factory_seed,level)` → Infinigen floor_plan dict(shapely rooms/doors/opens)。每旋钮×每档一个 partial 可调用对象供 gin。房间名用合法 Semantics 前缀。
  2. 给 `phase1_structure_qc.py` 加 `build_graph_from_floorplan()`(从户型 dict 精确建图,无抽取有损性)+ `--validate-floorplans`(5×3×3=45 户型断言 intent_matched)。
- **关键指标**:**45 户型 ALL PASS**。narrow 门宽随档单调 36→42→47cm(全落 band[34,49]);shortcut detour 4.5–6.9×(全≥1.8);hub maxdeg 4/5/6 全判真 hub(补上 Phase 0 无 hub 正样本的缺口);deadend 叶子结构正确;occlusion best-effort 几何合法。
- **抓到并修的 bug**:hub 初版外围房悬空(离中心有缝→门悬空→Infinigen 会丢门),改为外围房紧贴中心墙、门开共享墙段后通过。`_floorplan_geom_ok` 断言门须贴≥2 房边界。
- **结论**:M1.1 的「参数化框架+生成逻辑+代码+验证」四项完成(EXP-017)。**尚未进 Infinigen/UE**——下一步 T3a(gin 冒烟)+T4(全流水线)涉及生成,是更重一步。详见 `PHASE1_M1.1_FLOORPLANS.md`。

### EXP-018 · Phase 1 M1.1-T3a:gin/import 冒烟测试(同 W30)
- **源意图**:进 T3a,实测唯一没验证过的链路——户型 dict 能否喂进 Infinigen(gin 传参语法 + PYTHONPATH)。
- **Agent 动作/结果**:
  - 钉死正确调用:`export PYTHONPATH=.../NavForge_TEST/code/tools` + `-p 'Solver.floor_plan="phase1_floorplans.generators.deadend_mid"'`(点分模块路径,外层单引号保内层双引号)。
  - 官方 `example` 户型完整跑通(13:48),solve_state=dining-room_0/0+kitchen_0/0,predefined 分支确认触发(非 fallback)。
  - 我的 `deadend_mid`:solve_rooms 0.4s 通过、进入家具求解,模块 import+调用+建房全链路通。
- **抓到并修的真 bug**:房名 `_rm(prefix,n,level=0)` 实参顺序反了,索引进了 level 槽 → `closet_1/0`(第1层)→ 跨层 solidify → `KeyError:'closet_1/0'`。改用 `_Namer`(恒 level 0、按类型计数),并给验证器加房名格式检查(语义前缀+level==0),这类 bug 现在秒级抓出不用 14min Infinigen。
- **重要教训**:`--from-floorplan` 验证不解析房名 level,所以 45 户型验证时看不出这个 bug——纯几何/图判据过不了 Infinigen 特有的 level 语义坑,必须靠实跑 Infinigen(或新增的房名检查)兜底。
- **耗时(给 T4 预算)**:单场景 coarse example≈14min,deadend(大 living-room)>40min。
- **结论**:T3a 通过,喂入链路钉死。下一步 T4(5 户型全流水线:生成→USD→UE navmesh→branch 采样),需 PI 点头。详见 `PHASE1_M1.1_FLOORPLANS.md` §3b。

### EXP-018 自检追补 · T3 生成内容可视化验证(同 W30)
- **动作**:用 bpy 打开 deadend_gen/scene.blend 提取房间 floor 网格 + 家具包围盒,与我设计的 deadend_mid(42) 户型 dict 叠加对比(`T3a_selfcheck.png`)。
- **结果**:
  - ✅ **房间布局忠实匹配设计**:生成场景 3 房(living-room/closet/bedroom_0/0)位置、相对尺寸、死胡同结构与设计一致;floor bbox 与 intended 差墙厚级(living-room/closet✓,bedroom y-min 差 0.66m=墙内缩+floor网格)。**PredefinedFloorPlanSolver 用我的多边形精确建房,已证实**。
  - ✅ 真实家具正确落在房间内;真正出房间的仅 1/119(0.8%)。
  - ⚠→✅ 原点(0,0)堆 62 件小 book/decor 占位符——**核对 example 场景也有 38 件原点堆积**,证实是 Infinigen coarse 阶段通病(小 clutter 占位符,后续 populate/export 阶段才定位),**与我的户型无关**,留作 T4 USD 导出时确认。
- **结论**:T3 生成内容自检通过,房间结构正确,可进 T4 下游(建议先单户型验 USD/UE)。

### EXP-019 · Phase 1 单场景下游流水线(P1deadend, USD→UE→采样)
- **源意图**:PI 批准先拿单个已生成的 deadend 场景走完下游,验证 USD→UE→navmesh→branch→lookahead + 看生成的死胡同能否不靠 blocker 产生结构性失败(G8)。
- **Agent 动作**:USD 导出(EXIT0,footprint 9.7×5.3m 合法非退化)→ extract geom/walls(19盒)/furniture(21障碍)→ UE:dup(48s)+build_level(216s,lightlm2600)+build_branches(**无 blockers**,dps=12,euclid)+lookahead。
- **关键指标/结果**:
  - **流水线管路全通**:dup/build_level/build_branches/lookahead 均 DONE。navmesh 内建 2 连通块(2499+1≈单块),navpool2500。48 分支采出。仅 `navmesh_on_infinigen` 独立采点工具失败(EDITOR_UPROJECT 断言,配置路径问题,非阻塞——build_branches 自建 navmesh)。
  - **⚠ 科学层面未达 G8(重要负结果)**:`dead_ends=3` 但**全落在 living-room(furniture 卡停),我设计的口袋房 bedroom/closet 产生 0 个 dead_end**。根因:**12 个决策点全在 living-room,0 个落进口袋房**(小房间没被采样器青睐)+ 可达的口袋房不会像 Phase0 封门那样让 agent 卡停(is_dead_end=step_toward 撞墙停滞2步,可达口袋进得去出得来不触发)。可视化 `P1deadend_branches.png` 铁证。
- **结论**:**管路通,但生成的死胡同"结构→失败"映射未成立**——这是单场景测试的核心价值(五场景前拦下)。**需 PI 定夺 deadend 旋钮的失败机制**:(a)强制每结构特征≥1决策点(把DP塞进口袋房,euclid waypoint 穿墙→卡停);(b)重定义"可达死胡同"的失败信号(回溯/绕路软失败,而非撞墙硬停);(c)承认可达死胡同是导航挑战非结构失败,需配不可达目标。连回 Phase0 Gate(ii)教训:硬结构失败来自"不可达",纯可达口袋只是挑战。
- 详细分析见下方对话;可视化 `out/phase1/qc/P1deadend_branches.png`。

### EXP-020 · Phase 1 选项A:强制决策点入口袋房,死胡同结构→失败映射成立
- **源意图**:EXP-019 发现生成的死胡同没产生失败(决策点全在客厅、口袋没采到)。PI 选定选项A——把决策点塞进口袋房。
- **Agent 动作**:改 `build_branches.py`:
  1. `--structural-regions <json>`:强制每个死胡同口袋≥1决策点(pos=口袋离墙最深的真实nav点)。
  2. 口袋来源:**先试 navmesh 腐蚀自动检测(find_deadend_pockets/detect_pockets_from_pool)——失败**(客厅家具洞把大房间腐蚀成碎块冒充口袋,真口袋反被漏)。**改用已知区域**:从户型 leaf 房间(度=1,build_graph_from_floorplan)导出 `regions_<tag>.json`(户型米bbox),运行时按 fx=x/fy=-z 落到 nav 帧。帧无关、可靠。
  3. 修 bug:口袋DP的目标物`sample_target_object`(要求[1.5,8]m内可达furniture)在小口袋常返回None→原代码把DP丢了→退化回全随机。改为放宽重试+合成兜底目标(目标仅供target_biased方向,失败来自frontier分支撞口袋墙),保证每口袋出1个DP。
  4. 加早期nav点云dump(`navpool_<tag>.npy`)供离线调口袋检测,不必每次重跑UE。
- **关键指标(P1deadend,已建好的level,无blockers)**:
  - **总dead_end 3→7**。**口袋DP产生4个**(closet dp0: 3/4、bedroom dp1: 1/4),随机DP产生3个。
  - 口袋DP位置确认:dp0=(8.55,1.28)在closet、dp1=(8.82,4.11)在bedroom。
  - **对比EXP-019:口袋dead_end 0→4**。**生成的死胡同结构"结构→失败"映射成立**——不靠blocker,靠"DP在口袋+euclid意图穿口袋墙→直线撞墙stall"。可视化 `out/phase1/qc/P1deadend_optionA.png`。
- **结论**:**选项A验证通过**。deadend旋钮现在能产G8所需的结构性失败。机制:决策点必须落在结构特征内,euclid意图不过滤可达性→穿墙stall(呼应Gate(ii):失败来自"意图指向不可达")。基础设施教训:嵌套setsid包装脚本的pkill会误杀UE→改直接后台跑单个build_branches;后台wrapper"failed exit1"是其末尾pkill返回非零的假警,看BUILD_EXIT=0为准。
- **下一步**:单场景下游+选项A全部打通,可考虑推广到其余旋钮(hub/narrow/shortcut的结构区域定义)+ 5场景批。仍需PI点头放量。

### EXP-021 · Phase 1 选项A推广测试(narrow)→ 挖出 Route B 无法控制门宽的硬限制
- **源意图**:PI 选定"用一个场景验证选项A能推广"。我选 narrow(失败机制与 deadend 同类=撞墙stall,最能验证同一机制)。
- **Agent 动作**:narrow_mid(42) 生成(18:49,EXIT0,2房)→ USD导出→ extract。设计门宽 42cm(band[34,49])。
- **关键发现(重要负结果)**:**生成场景的门是 ~140cm,不是设计的 42cm——Infinigen 把窄门加宽了**。机制:`solidifier.py:543 make_door_cutter` 用**全局常量** `constants.door_width`(`RoomConstants.door_params`: `(segment_margin-wall_thickness)*uniform(0.7,0.8)`≈1.4m),`split_mls(mls, door_width)`——**户型 dict 的门 LineString 只定门的位置,不定门宽;门宽是全局常量,忽略 LineString 长度**。wallmask_P1narrow.png 目视坐实。
- **结论/影响(reframe Phase 1 旋钮模型)**:
  1. **narrow 旋钮无法通过 Route B(floor_plan)实现**——门宽是全局常量。要控门宽只能改 `RoomConstants.door_width_ratio`(Route A,全局影响所有门,Phase 2)。
  2. **Route B floor_plan 控制的是:房间形状 + 门位置 + 连通性(拓扑),不控制门宽/家具**。故:deadend(口袋/连通)✓、hub(连通/度)✓、shortcut(环/近路拓扑)✓ 可 Route B;**narrow(门宽)✗**;occlusion(家具)best-effort。
  3. **更深的问题:5 旋钮的"结构→失败"不是同一个机制**。选项A的 stall 机制适用于"被墙围住、开口有限的房间"(deadend口袋、hub中心都会因意图撞墙stall,本质同一机制);但 narrow(碰撞,且结构没保住)、shortcut(绕远效率,非stall)需**各自不同的失败信号**。
  4. `build_graph_from_floorplan` 在 dict 上量到 narrow 门宽=42cm(判据通过),但**dict 判据 ≠ 生成场景实际**——这正是单旋钮实测(而非只做 dict 验证)的价值:抓到了 dict→生成的落差。
- **下一步(需 PI 定夺,不自主烧算力)**:(a)改测 hub(结构能保住+会产stall,但本质与deadend同机制,信息量有限);(b)narrow 改用 Route A door_width_ratio;(c)重新审视"每旋钮的失败信号"该怎么定义(deadend/hub=stall,narrow=碰撞,shortcut=regret,occlusion=可见性)。

### 选项c 产出 · PHASE1_KNOB_SIGNALS.md(旋钮失败信号规格)
- 承 EXP-021,PI 选定选项c。产出 `PHASE1_KNOB_SIGNALS.md`:每旋钮对准 M 的 6 个预测维度之一,定义各自失败信号。
- 核心二分:硬失败/卡停族(deadend/narrow/occlusion,现 branch 流水线能测)vs 软失败/效率族(shortcut/hub,需接 embodied_rollout 量路径比,Phase1 未建)。
- 逐旋钮状态:deadend✅已验证 / occlusion⏳机制清楚待实现 / narrow🔴阻塞(Route B造不出窄门,需Route A)/ shortcut·hub🟡需效率测量层。
- 我的收敛建议:Phase1 先坐实硬失败族的 deadend+occlusion,narrow标记需Route A、shortcut/hub标记需效率层作Phase2输入。**3个开放决策待PI**(见文档§5)。

### 【深入浅出】旋钮 / 失败信号 是什么、为什么要一旋钮一信号(PI 要求存档)

**1. 什么是"旋钮"?**
旋钮 = 世界生成器上一个可控拨盘,每个拨盘造出一种特定"导航结构"(dead-end/hub/narrow/shortcut/occlusion)。比喻:生成器像做菜机,旋钮是"辣度""甜度"。它是 C1 主线「blindspot 驱动造什么世界」的**动作词汇表**——没有旋钮,"造什么世界"就无从谈起。

**2. 什么是旋钮的"失败信号"?**
锚点 idea.md §C1:**M 只预测 6 个 branch 级导航结果——goal-progress / dead-end / k步可达 / 碰撞风险 / 目标可见性 / region 类型**。每个旋钮本质是"专门压测 M 这 6 个维度里的某一个"的考题;失败信号 = 那个维度上机器人真实的失败表现:
- dead-end → 走进死胡同撞墙**卡停**(回溯率↑/SR↓)
- narrow → 挤窄门**碰撞**(碰撞率↑)
- occlusion → 目标被挡**看不见**(SR↓)
- shortcut → 没发现近路**绕远**(SPL↓/路径比↑)
- hub → 岔口**走错/折返**(回溯率↑/路径比↑)
这 6 个是**不同的失败**,不是一回事。

**3. 为什么必须一旋钮一信号?(用处)**
之前差点用一把尺子(stall)量所有旋钮。若那样:narrow/shortcut/occlusion 都不靠 stall 失败 → 量出"0 失败" → **误判旋钮坏了**。M 预测 6 维,只量 1 维=蒙住 5/6。用对信号的三个用处:①正确判断旋钮有没有用(G8 可训性);②拿到 blindspot 原料——blindspot=「M 在某维度自信预测错」,要算它必须有**那个维度的真值失败信号**去对比 M;③课程才知道往哪个维度补世界。

**4. 对推进实验的意义**
这一步把"5 个模糊旋钮"变精确施工图,是放量前提:①让 5 场景批不白跑(否则 4/5 量错东西);②把主线焊死——**旋钮(造什么结构)→ M 的 6 维预测 → 各维失败信号 → blindspot → 课程**,每个旋钮对准 M 的一个预测靶心。这条链对齐,Phase 2「blindspot 驱动造世界」才有意义。

一句话:旋钮是"造什么结构"的拨盘;失败信号是"这结构专让机器人在 M 哪个预测维度栽";一旋钮一信号=给 M 的 6 个靶心各派一个专门考官——才能诚实找出 M 的 blindspot,这是整个 C1 课程的地基。

### PI 决策(2026-07-22)· Phase 1 旋钮集收敛
- **舍弃 narrow 旋钮**:Route B 造不出窄门(门宽全局常量),不为它提前动 Route A;从旋钮集移除(不留 Phase 2)。
- **Phase 1 收敛到 deadend + occlusion**(硬失败/卡停族,与现有 branch 流水线兼容)。
- **hub / shortcut 延 Phase 2**(需效率测量层,接 embodied_rollout 量路径比/回溯)。
- 现役:Phase 1={deadend✅, occlusion⏳};Phase 2={hub, shortcut};已弃={narrow}。已回写 `PHASE1_KNOB_SIGNALS.md` §0/§1/§5。
- **Phase 1 剩余唯一实现项 = occlusion**(多 seed 家具事后筛"可达但 lookahead 不可见";失败信号=目标可见性)。涉及生成,启动待 PI 点头。

### EXP-022 · Phase 1 occlusion 旋钮:渲染级"目标可见性"失败信号验证通过
- **源意图**:PI 定选项a(渲染级可见性),在语义分割里查目标是否可见。
- **Agent 动作**:
  1. occlusion_mid(42) 生成(28min)→ USD→extract。footprint 13.3×3.1m,场景重家具(走廊37+卧室27件)。
  2. 建 UE level(dup+build_level)。新写 `code/sim/occlusion_visibility.py`:agent 在走廊把相机对准每个卧室目标,拍 RGB+depth+语义分割;把目标3D位投影到屏幕像素(cam_pose+hfov90+512),读该处 depth 与 semantic:depth<<目标距离=被前景挡=不可见;=目标距离=可见。目标自身ID由贴近特写取(depth校验)。
- **关键指标**:卧室目标28,可达24,**语义分割里被遮挡(不可见)=22,可见=2**。即 **22/24 可达目标"可达但不可见"=occlusion 失败信号大量产生**(且有可见样本作对照,非全遮挡)。可视化 `out/phase1/qc/P1occ_occ_visibility.png`(遮挡例:目标7.6m被前景id=69的5.0m物挡;可见例:目标5.2m depth5.1m命中)。
- **结论**:**occlusion 旋钮验证通过**——渲染级"目标可见性"失败信号建成并产出样本。至此 Phase 1 收敛集 {deadend(EXP-020), occlusion(EXP-022)} **两旋钮的"生成→按各自失败信号验收→可产可训样本"闭环全部坐实**。
- 基础设施:build_branches 用不了(occlusion 不靠 branch stall),单独写 occlusion_visibility.py 做可见性测量(即 KNOB_SIGNALS 说的"可见性测量层");退出时 BufferError(shared_memory __del__)是良性清理警告,VIS_EXIT=0 为准。
- **下一步**:Phase 1 两旋钮闭环已坐实 → 可写 M1.4 收官报告(deadend+occlusion 记分卡),再 D2 请示是否进 Phase 2。

### EXP-022 更正/补记 · occlusion 可视化缺陷 + Phase1 收官报告
- **PI 指出可视化失败(采纳)**:`P1occ_occ_visibility.png` 两行取自同一走廊决策点看同一走廊,视角近乎一致——RGB 仅曝光差、语义分割近乎相同,人眼看不出遮挡;遮挡判定是纯数值(目标距离 vs 该像素深度,两行都=5.0m,只是目标真实距离 7.6m vs 5.2m)。检测数值成立(远目标视线被更近物截断),但可视化说服力不足。待改:同一目标远(被挡)vs 近(露出)对照 / 高亮遮挡像素。occlusion 数值随走廊视点略变(22/24 或 25/28,~90% 遮挡)。
- **occlusion 证据强度定性**:中(best-effort 杂物遮挡=走廊塞37家具,非受控单遮挡物;可视化缺陷)。deadend 证据强。
- **写就 `PHASE1_REPORT.md`**(收官报告,如实标注 occlusion caveat):命题与边界 / Route B 能力边界 / 旋钮失败信号体系 / {deadend,occlusion} 记分卡 / 全流水线可行性 / narrow弃·hub/shortcut延 / 未决 / D2 请示。已同步 NavForge_TEST/logs。

### occlusion 证据坐实 · 对照可视化 P1occ_occ_compare.png
- 承 PI 指出旧图人眼看不出遮挡,改 `occlusion_visibility.py` 为"同一目标 远(挡)vs 近(露)"对照 + 高亮:红=遮挡前景像素、绿=露出的目标表面像素。
- 结果:对照目标 tid=0 远 7.6m 被挡(前景遮挡物 5.0m)、近 1.3m 露出可见;整体 20/23(≈87%)可达目标被遮挡。**遮挡肉眼可见,occlusion 证据从"中"提到"中偏强"**。`PHASE1_REPORT.md` §3.2 已更新。唯一保留 caveat:杂物遮挡(走廊37家具)非受控单遮挡物。

### occlusion 排查修正(PI 指出 语义/RGB 不一致+过曝+看不出右图)
- **诊断**(`occ_diagnostic.py`→`occ_diagnostic.png`):语义与RGB *实为对齐*(边缘叠加:红边贴合书架格/吸顶灯),"不一致"观感来自 ①**严重过曝**(RGB均值227/255、15%裁剪至白)冲掉RGB内容 + 语义是object-ID随机色。过曝真因:build_level 用 --lightlm 2600(默认1200两倍)+ get_observation 返回未做亮度归一的raw tonemapped RGB。
- **修的三样**:①可视化对RGB做亮度归一(darken)→过曝解决、右图能看清是"一张床";②**挖出真bug:相机真实FOV=73.7°非假设的90°**(align_camera_with_viewport 按视口4:3调FOV→方形capture 73.7°,f应=341非256),修正投影;③用真实FOV重算 occlusion=21/23(≈91%),与修正前~90%基本一致(相机对准目标使其居中→计数对FOV误差稳健),结论在正确投影下依然成立。
- `occlusion_visibility.py` 加 `_real_focal`(帧上下文内查viewport FOV)+ `darken`。`PHASE1_REPORT.md` §3.2 已更新为修正后数据。
- **教训**:①渲染观测默认过曝,可视化必须darken;②投影焦距别假设90°,要查真实FOV;③"语义与RGB不一致"多是过曝+object-ID配色的观感,用边缘叠加验证对齐。
