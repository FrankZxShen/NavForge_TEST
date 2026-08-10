# 💬 Discussion：当前问题讨论区

> 发帖式讨论，每个 Thread 末尾写明决策性结论。

## 0. 参与角色

- **PI / 一作**：用户（博士）— 把方向、拍板关键决策、跑 Ubuntu 侧实验。
- **Agent**：Claude — 代码实现、文档整理、分析；在 Mac 侧编排，产出 Ubuntu 可跑的脚本。
- **环境**：Mac（讨论/可视化/小验证）｜ Ubuntu headless + H100（生成/渲染/训练，**无 GUI**）。

---

## Thread #1 — Infinigen 多房间 house 房门关闭 → navmesh 跨房不连通

**当前问题（一句话）：**
Infinigen 生成的多房间 house，房门可能是关闭的实体几何，导入 UE build NavMesh 后**房间之间不连通**，导致无法采集跨房间导航分支 → 阻塞 Track B（在 UE 复验 E1）。

【Agent】【2026-06-26】
- 约束：Ubuntu headless，**不能靠 GUI 截图验 navmesh**；连通性必须**程序化**判定。
- 三条解法（优先级降序）：
  1. **生成/导出侧(Blender)**：导出 USD 前，用 bpy 把门扇(PanelDoor 等)**移除或转开**——最稳，且不依赖 SPEAR。导航不需要真实门，开口即可。
  2. **导入侧(UE)**：导入后检测门 actor 旋转/删除——需要 UE Python/SPEAR API。
  3. **navmesh 侧**：调大 agent step height / 接受门洞——治标。
- 先走 1。第一步：**清点门的表示**（门扇是不是独立 object？命名？包围盒？）才能安全地开/删。
- SPEAR(UE↔Python 桥)此阶段**用不到**；它在后续 Track B 采数(渲染+navmesh 查询)时才需要。

**决策（待 PI 确认/否决）：** 采解法 1。本周 EXP-2026W26-001 = 在 Blender 里清点门 → 移除门扇 → 重导 USD；连通性用程序化 navmesh 检查裁决。

【PI】【2026-06-26】 清点结果：19 门相关 object = 10 个 `*Factory*.spawn_asset`(门扇本体, parent=door.00X/entrance) + 9 个 `door.00X`(无 parent, 门框/洞口)。**不移除，保持打开。**
【Agent】【2026-06-26】 据此修正解法 1：从"移除门扇"改为"**旋转开门**"——只转 10 个 Factory 门扇绕铰链 90°(门框留着、视觉真实)。铰链在**局部坐标**定(宽度轴一端竖直边)，绕世界竖直轴转。`code/inspect_and_open_doors.py` 增 `--open rotate`。**结论：解法 1 = 旋转开门(非删除)。**

---

## Thread #3 — 批量生成出现不完整/缺结构场景

【PI】【2026-06-26】 批量随机生成部分场景完全不完整、大量缺结构(俯视图：terrain 从右侧啃进室内)。
【Agent】【2026-06-26】 根因(核 Infinigen 文档)：① **terrain 开着且与建筑相交**(批量命令缺 `terrain_enabled=False`)——图里现象主因，室内导航不需要 terrain；② **`fast_solve` 少求解步 → 随机难户型摆不全**(文档:sacrifices quality for speed)；③ **批量崩溃是已知的、无内置失败过滤**(文档:"scenes which crash")。
- **解法两层**：A 生成端配置(每条加 `terrain_enabled=False`；正式集去 `fast_solve`；过量生成)；B **建 C2 verifier 筛坏场景**——`code/inspect_and_open_doors.py` 增 `--audit`(成分统计 + terrain/空场景标记，headless、先于 UE)。
- **结论**：不追求 Infinigen 零失败；用 `terrain_enabled=False` + verifier 过滤。`--audit` 是 verifier v0。

---

## Thread #2 — 预测器 M 定位：弃 Exp-A latent-PE，改导航结果预测器

【PI】【2026-06-26】 我们可能不需要 Exp-A 的方法（需调整）。
【Agent】【2026-06-26】
- 拆两层：**管线**（采样/probe/grounded 真值/统计 + ue_bridge 仿真接口）= 方法无关，复用；**方法核心**（Exp-A 的 DINOv2 自监督 latent-PE + E1 正交性）随 M 重定义而弃用。
- **决策（PI 选定）**：M = **导航结果预测器**，预测 goal-progress / dead-end / k步可达 / 碰撞风险 / 目标可见性；blindspot = 高置信结果误判 / 分支误排序 / 选择 regret。验 **H1'**（高置信误判 ↔ π 失败/低 U），见 `method.md` §2–§3。
- **影响**：`ue_bridge` 契约不变（仿真接口与方法无关）；下游不再用 latent-PE，改 OPE/排序；`run_all.py` 的 PE 步骤需替换为结果预测+OPE（待 house 连通后实现）。

**结论：** 方法核心切换至导航结果预测器（已写入 `method.md`/`idea.md`）。Exp-A latent 结果保留为早期 sanity。

---

---
## Thread #4 — Exp-A 去留 + outcome-M 路线 + 场景/HM3D 时机门（2026-07-15）
【PI】【2026-07-15】 ①分析 Exp-A 是否值得继续；②先可视化已有结果。批准固化决策并开始路线；场景/HM3D 时机由 Agent 定。
【Agent】【2026-07-15】
- **Exp-A 去留裁决**：E1（latent-PE⊥VC, r=−0.217, p=5e-11, LOSO 过）是 blindspot 前提、**已完成**且为坚实 greenlight。但方法已 pivot 到**结果预测器 M**（Thread #2），Exp-A 的 latent-PE 是**被取代的 M 形态**。→ **停止扩 Exp-A（HM3D latent-PE），且不把"在 UE 复刻 Exp-A 的 r"当目标**（它复验被取代的 latent-M）。分析栈（sample/probe/compute_U/analyze/偏相关·LOSO）**复用**，repoint 到 outcome 形态。
- **可视化确认**（`branches_viz_Multi.png`）：grounded U 按 branch_type 合理排序（target_biased μ0.99 > frontier 0.49 > random_far 0.35），进/离目标二分清晰 → U 是有效 grounded 效用信号。隐忧：小样本里 U 较可由几何预测，blindspot 要非平凡需更硬结构+更多分支。
- **确认路线**：① 在**现有 UE 场景（M1+Multi）规模化 branches**（更多 DP）→ ② 建 **outcome-M**（从**观测** o_b 预测 U/结果，DINOv2 编码器 per method.md）测 **blindspot = 高置信预测误差**（BS_b，见 method.md §d），验 H1' 前驱（M 高置信误判是否落在结构性难分支）。
- **场景/HM3D 时机门（Agent 定）**：
  - **HM3D：暂不入回路**——只用于最终**跨仿真迁移**验证（泛化卖点，远期）；现在用它=倒退回被弃的 latent-M 路径。
  - **更多 Infinigen 场景：暂不生成**——先在现有场景做 outcome-M 可行性。**放量门 = 可行性同时满足：(i) U 可由观测学习（LOSO 预测 vs 实测 U 显著正相关）；(ii) blindspot 非平凡存在（高置信残差落在结构性难分支）。** 满足则生成 ~10–30 Infinigen 场景做正式 dataset。
**结论（待 PI 否决前有效）：** 停 Exp-A latent 复刻；复用分析栈转 UE outcome-M；HM3D 与放量生成**均延后**，由上述可行性门触发。

---
## Thread #5 — 放量门判定:Gate(i)✅+Gate(ii)✅,放量解锁(2026-07-17)
【PI】【2026-07-17】 模型固定本地目录(HF 被墙走 ModelScope),按序执行微步(Gate(ii) 判定)。
【Agent】【2026-07-17】
- **数据可信性修正(前提)**:旧 48 分支的 9 个"结构性失败"**全是连通块标注碎裂伪影**(`_label_components` 覆写 bug → 假 inf);同批修复 find_paths 退化点对服务端断言(帧状态机永久 error 的根因)与帧恢复(`EngineService.initialize()`)。修后 96 分支干净数据零帧错误。
- **Gate(i) ✅**(EXP-008):look-ahead obs-M 预测 U,Spearman 0.61/R²0.35(n=96,几何 oracle 0.82/0.70)。
- **"无失败"根因(方法级发现)**:Exp-A 采样器对 waypoint/target 都做**可达性过滤**→ 不可行意图被系统性滤除 → 全连通场景+短程 probe **原理上不产生结构性失败**。→ **分支定义 v2**:waypoint=决策时**意图**(Euclidean 近,不过滤可达),被挡意图 stall → `is_dead_end` 真值(`--wpmode euclid`)。
- **造硬结构不重建 level**:`SimEnv._spawn_blockers` 运行时 spawn 不透明 BlockAll cube 封门洞(`find_doorways.py` 自动检测),navmesh 照 carve,RGB 可见。
- **Gate(ii) ✅(带 caveat)**(EXP-009):硬世界 96 分支出 4 个真 dead-end(2 个真不可达 pocket+2 个贴墙意图);**obs-M 全部以最高置信漏判**——失败分类 **AUC 0.174 ≪ 0.5**(z≈2.2),其中 2 例 look-ahead 完全是正常房间视野(视觉不可见的结构陷阱)→ **blindspot 非平凡且有结构(系统性把死端评得更"安全"),正是 H1' 现象学前驱**。caveat:正例仅 4,点估计不稳——失败稀缺性本身就是放量论据(要刻画 blindspot 分布需更多带陷阱的世界)。
**结论(待 PI 否决前有效):放量解锁。** 路线:① M1+Multi 双场景 LOSO;② Infinigen 结构旋钮(dead-end/窄道/封门)生成 ~10–30 场景 + 失败富集采样(trap-biased);③ Phase 0 本体(最小 π,blindspot↔fail 验 H1')。

---
## Thread #6 — M1+Multi 双场景 LOSO:跨场景泛化不成立,放量②改路(2026-07-17)
【PI】【2026-07-17】 启动 M1+Multi 双场景 LOSO 验证跨场景泛化。
【Agent】【2026-07-17】
- **M1 关卡重建**(level 槽换回,含全部 Bug1/2 修复)+ **第三处帧/连通性坑修复**:M1 自测首次 6/9,`_label_components` 把单室 navmesh 误判成两个近似对半的连通块(窄门瓶颈处 flood 采样密度不足,30cm 阈值欠合并——与 Multi 曾经的"误合并"相反的失败模式)。用 `find_paths` 真值核验最近跨块点对(25-27cm,全部证实连通)确认是标注 bug,加第三道 `find_paths` 核验合并遍修复,M1 自测转 9/9。
- **M1 hard-world 域内独立复现 blindspot**:dead_ends=4(与 Multi EXP-009 一致),结构性失败分类 AUC=0.747(良好,与 Multi 域内 0.174 强烈反差,说明 blindspot 严重程度是场景相关的,不是固定常数)。
- **跨场景零样本 LOSO(PCA/ridge 仅在训练场景拟合)不成立**:结构性失败 AUC 训 Multi→测 M1=0.648、训 M1→测 Multi=0.458(≈随机);U 回归方向不对称(M1→Multi Spearman 0.367 显著但 R²为负,反向 −0.14 不显著)。caveat:每方向正例仅 4,AUC 置信区间宽,是"不确定"而非"证伪"。
**结论(待 PI 否决前有效):** 单场景 blindspot 已在 Multi/M1 两个独立场景复现,H1' 前驱证据扎实;但当前 obs-M(单场景训练的 ridge+DINOv2-PCA)是 scene-specific 的,尚未学到跨场景通用的"死端长什么样"。**放量②的目标调整**:不再是"零样本验证泛化",而是"多场景混合训练出跨场景通用 M"——需 Infinigen 结构旋钮生成 ~10-30 场景 + trap-biased 失败富集采样,训练集本身跨场景混合。

---
## Thread #7 — 放量门 B:混合训练泛化成立,裁决进 Phase 0 本体而非 Phase 1/2/3(2026-07-20)
【PI】【2026-07-20】 更新日志,解释每一步执行的意义;检查实验是否对齐 idea.md;判断何时该启动大规模数据生成/训练。
【Agent】【2026-07-20】
- **对齐检查**:EXP-003~012 全部严格在 idea.md Phase 0 内,每步都是对上一步诊断的直接回应(EXP-010 诊断"过拟合单场景"→EXP-011 造多场景数据→EXP-012 验证是否解决),没有提前跳到 Phase 1/2/3。
- **放量门 B 判定**:`pooled_loso_outcome.py` 10 场景留一场景法,dataset-wide OOF 结构性失败 AUC=**0.766**(9/10 折优于随机),U 回归 Spearman 0.201(p≈0)。相比 EXP-010 单场景零样本(AUC≈0.46-0.65,不显著),**混合训练让泛化从"不成立"变成"成立"**。
- **何时放量的裁决(明确写入日志,供后续对齐)**:放量门 A(单场景 blindspot 非平凡)与放量门 B(混合训练可泛化)都已通过,但这只批准了"继续在 Phase 0 内工作"(即下一步做最小 π + H1' 相关分析),**不批准跳到 Phase 1/2/3 的大规模场景生成/课程训练**——idea.md 的 Phase 0 尚缺最后一块:blindspot 是否真的预示策略失败(H1' 本体)。在此之前生成更多场景属于本末倒置(还没验证"blindspot 该不该驱动课程"就先造课程要用的场景)。
**结论(待 PI 否决前有效):** 进入 Phase 0 收官阶段——设计最小可成败 π,做 blindspot(BS_b)↔π 失败 相关分析验 H1'。Phase 1(生成闭环规模化)在 H1' 通过后才启动。

---
## Thread #8 — H1' 本体:诚实拆解后弱形式成立、强形式(高置信误判)未证实(2026-07-20)
【PI】【2026-07-20】 开始设计最小可成败 π,定义失败标签。
【Agent】【2026-07-20】
- **π_M 设计**:每个决策点贪心选 M 判定失败概率最低的分支(只用预测,不用真值,是可部署策略的最简实现)。失败标签:二元(选中分支真是死端)+ 连续 regret(oracle 最优 − π 实际)。
- **表层 Test B(BS→fail_π) AUC=1.000** 看起来完美,但**拆解 `BS=OPE×conf` 后发现是构造性套套逻辑**:π 的选择规则本身让所有候选的 fail_hat 逼近 0(两组均值 0.019 vs 0.029,不显著),于是 OPE=|fail_hat−真值| 几乎直接编码了标签本身——AUC 逼近 1 是定义决定的,不是"M 预判到了危险"。
- **单独检验置信度项(bootstrap-ridge 集成标准差)**:AUC(conf→fail)=0.522(≈随机,p=0.87),甚至与 regret 轻微负相关(r=−0.18,p=0.033)。**method.md §2d 定义的"高置信"这半机制,在当前实现下没有判别力**——这不是 H1' 本身错了,是当前的不确定度估计器(线性 ridge 的 bootstrap 重采样,PCA 降维后特征高度相关导致重采样彼此一致)不够好。
- **弱形式站得住**:OPE 单独与 regret 显著相关(r≈0.22-0.24,p<0.01)——M 的原始预测误差确实预示 π 的后果代价,这是有意义、非套套逻辑的信号。
- **独立正面发现**:即便绝对校准差,π_M 靠 M 在决策点内部做**相对排序**仍然比随机选分支失败率更低(3.5% vs 5.9%)、regret 更低(0.589 vs 0.677)——样本小(5 个失败)不结论性,但方向支持 EXP-012 的 pooled AUC=0.766。
**结论(待 PI 否决前有效):** H1' 弱形式(误差预示后果)成立,强形式(高置信误判)当前实现下未证实——这是不确定度估计器的问题,不是假设本身的问题。**下一步二选一,需 PI 裁决**:①换更强不确定度估计(深度集成/MC-dropout)复验强形式;②接受弱形式,课程信号(未来 Phase 1/2/3)改用纯 OPE/regret,不加置信度权重。任一选择确定后才启动 Phase 1 旋钮设计的正式工作。

---
## Thread #9 — 二选一裁决:强形式反向显著不成立,弱形式稳健,Phase 0 收官(2026-07-20)
【PI】【2026-07-20】 请深入浅出解释两条路的区别,并按对后续实验影响的高低选择执行。
【Agent】【2026-07-20】
- **两条路的本质区别(类比)**:弱形式只看"M 最后说得对不对";强形式还看"M 说错的时候是不是自信满满"。后者才是 blindspot 课程区别于已有 UED/policy-regret 课程的全部论点所在(method.md §4"为什么奏效"整段建立在"高置信误判"这个机制上)。丢掉置信度项,方法在数学上退化成 regret 课程的另一种实现,C3 Bake-Off 会变成"自己打自己"。
- **裁决依据**:强形式关系到整个 Phase 1-4(生成闭环、课程训练、Bake-Off)是否在测试一个真正新颖的信号,影响面覆盖剩余全部研究计划;弱形式的省事是一次性的、局部的。故选①(换更强不确定度估计器复验),而非省事的②。
- **执行结果**:深度集成(15 个独立初始化+bootstrap 的小 MLP)复验后,**强形式不是"无证据"而是"反向显著"**——`AUC(conf 单独→fail)` 从 ridge-bootstrap 的 0.522(≈随机)变成 deep-ensemble 的 **0.247**(Spearman conf-regret = −0.241, p=0.004):π_M 真正走进死胡同时,估计器反而更不确定,这是一个**校准良好的不确定度估计器的正常行为**,但恰恰**和"blindspot=confidently wrong"的方向相反**。两种独立方法收敛到同一结论,继续换估计器边际价值低。
- **弱形式稳健**:两种估计器下 Spearman(OPE, regret) 都在 r≈0.22-0.25,p<0.01,不受估计器选择影响。
**结论(待 PI 否决前有效):** Phase 0 收官。H1' 以弱形式成立——M 的原始预测误差(不需要置信度加权)确实预示 π 的失败代价。未来任何课程信号(Phase 1/2/3)应直接用 OPE/结构性失败概率,不叠加置信度权重;method.md §2d/§3 待回写简化。**下一步是 Phase 1 旋钮设计**,但大规模场景生成/训练的启动时点仍需 PI 明确拍板,不由 Agent 单方面发起。
