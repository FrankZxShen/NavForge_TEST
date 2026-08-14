# Method（数学方法说明）— NavForge blindspot 课程

## 1. 方法定位

- **方法名**：Blindspot-Driven Curriculum for Navigation World Generation
- **核心改进目标**：用 M 的高置信认知盲区选择"造什么世界"，提升 π 在未见导航结构/外观上的 OOD 鲁棒性。
- **数学层级**：中等（可数学解释；待 UE 新栈给出 H1' 证据）。
- **预测器定位（2026-06-26 决策）**：**M = 导航结果预测器**（直接预测 branch 级导航结果），**非**自监督 latent 预测。**Exp-A 的 latent-PE 方法作为核心弃用**（仅留作早期 sanity 证据）；其**管线**（分支采样 / rollback-probe / grounded 真值 / 偏相关·LOSO 统计）复用。

---

## 2. 形式化定义

**符号**：决策点 $d$（位姿 $(p,\theta)$ + 目标 $g$），其 $K$ 个候选分支 $b\in\mathcal B_d$，分支局部观测 $o_b$（多视角 RGB-D + 语义）。

**预测器** $M_\phi:\ o_b \mapsto (\hat y_b,\ \hat u_b)$，其中导航结果向量
$$\hat y_b=\big(\widehat{\Delta\mathrm{geo}}_b,\ \hat p^{\text{de}}_b,\ \hat p^{\text{reach}}_b,\ \hat c_b,\ \hat v_b\big),$$
分别为 goal-progress、dead-end 概率、$k$ 步可达、窄道碰撞风险、目标可见性；$\hat u_b$ 为不确定度。

**grounded 真值** $y_b$ 由仿真 rollback-probe 揭示（harness 已产出：`geo_start/geo_end/geo_per_step`、`is_dead_end`、语义覆盖），M 不给自己打分。

**(a) 结果预测误差 OPE**
$$\mathrm{OPE}_b=\sum_j w_j\,\ell_j(\hat y_b^{\,j},\,y_b^{\,j}),\quad
\ell_{\text{reg}}=\mathrm{Huber}(\widehat{\Delta\mathrm{geo}}-\Delta\mathrm{geo}),\ \
\ell_{\text{cls}}=\mathrm{BCE}(\hat p^{\text{de}},\mathbb 1[\text{dead-end}]).$$

**(b) 不确定度** $\hat u_b$：ensemble 方差或学习式方差头。

**(c) grounded 效用 U**（排序金标准，沿用 Exp-A）
$$U_b=\big(\mathrm{geo}(p,g)-\mathrm{geo}(p_b^{\text{end}},g)\big)+\alpha\,U_{\text{cov}}-\lambda\,\mathbb 1[\text{dead-end}_b].$$

**(d) blindspot score**（逐个比选，最终定一/聚合）
$$\mathrm{BS}_b=\underbrace{\mathrm{OPE}_b\cdot(1/\hat u_b)}_{\text{高置信误判}}\ \ \text{或}\ \ \mathrm{Var}_{\text{ens}}(\hat y_b)\ \ \text{或}\ \ \underbrace{1-\tau(\widehat{\mathrm{rank}},\mathrm{rank}_U)}_{\text{分支误排序}}\ \ \text{或}\ \ \underbrace{U_{b^\star}-U_{\hat b}}_{\text{选择 regret}},$$
$\tau$=Kendall-$\tau$，$b^\star$=oracle 最优分支，$\hat b$=M 选的分支。

---

## 3. 关键结论

- **H1'（C1，待验，替代 Exp-A 的 E1）**：M 的**高置信结果误判 / 分支误排序**与 π 失败相关。
  - 起步用 U 作 π-proxy：高 BS 是否集中在 low-U / dead-end 分支 —— $\mathrm{corr}(\mathrm{BS}_b,\,-U_b)>0$ 显著，或高 BS 子集的 $U$ 显著更低。
  - 升级到真 π：$\mathrm{corr}(\mathrm{BS}_b,\ \mathrm{regret}_\pi)>0$，$\mathrm{regret}_\pi=U_{b^\star}-U_{\pi\text{-choice}}$。
- **H2（C3，核心赌注，bake-off）**：$\varphi^\star=\arg\max_\varphi \mathbb E_{w\sim G_\varphi}[\mathrm{BS}(w)]\ \text{s.t.}\ \mathrm{Verifier}(w)=\text{valid}$；训出的 π 在 held-out/OOD 上优于 Random/Diversity/Regret。
- **早期 sanity（latent 版，已弃为方法）**：Exp-A $r(\mathrm{PE},U\mid\mathrm{VC})=-0.217$（HM3D/DINOv2）→ "预测可靠性携带超出视觉变化的导航信息"。

---

## 4. 为什么奏效

- 对 regret(UED) 的差异：regret 需 π 已能区分难易；**blindspot 直接读 M 预测可靠性**，π 尚弱时即可定位"模型自信但其实错"的结构，信号更早、更省 rollout。
- 信息论：高置信误判 = 后验过窄而真值在尾部，是最大化有效信息增益的样本。

---

## 5. 与实验日志对齐

- 方法决策（M=导航结果预测器）：`LOGS/2026-W26.md`。
- 复验/推进 H1'：待多房间 house navmesh 连通后，在 UE 新栈上测（EXP-2026W26-002+）。
- 方法有实质变更时更新本文件并在日志回链。
