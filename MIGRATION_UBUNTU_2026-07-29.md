# 迁移到 Ubuntu ＋ 复现路线（D7 结案后）

> 2026-07-29 晚 · 分支 `stage-a/v7-frontier-semantic-search`
> PI 决定：**舍弃大部分自建生成的方式，先复现 SceneSmith 或 Holodeck，在复现的基础上让 Agent 生成针对失败策略的旋钮代码。**

---

## 一、为什么是这个方向（一句话）

自建栅格生成器把"造世界"这件事做到了毫秒级、20/20 自测通过——**但造出来的世界撑不起有因果分量的机制**：干预式效应量 0.54–0.55，反而**小于**观察式的 0.71–0.77（周志 §26）。
所以瓶颈不在"能不能造"，在"造出来的世界有没有真实的布局先验和语义结构"。这一段 Holodeck / SceneSmith 已经做完了，不该重造。

**同时保留的结论**：观察式签名分析**确实**大部分是混杂——同一个变量，观察 AUC 0.773 对应因果效应仅 0.548（"沙发不是坑，沙发只是坑的标记"）。所以**干预式验证这个方法本身要留**，只是要挂到一个更好的生成器上。

---

## 二、代码资产：留什么、降什么

| 模块 | 处置 | 理由 |
|---|---|---|
| `exp_intervention.py` 的**统计层** | ⭐ **留存，直接复用** | 配对设计 / 换标签零分布 / **同数据上的观察 vs 干预对照**——与生成器无关，换个生成器就能挂上去 |
| `reference_body.py`（EXP-041 修复后） | ⭐ **留存** | 三处正确性修复；E1/E2/E3 契约与 24 项自测不变 |
| `selftest_body.py` / `selftest_dsl.py` | ⭐ **留存** | 五个坑都写死成了判据 |
| `semantic_task.py` / `evidence_pack.py` / `verify_predictions.py` | 留存 | 决策级 regret、证据包、可执行谓词闸门 |
| `world_dsl.py` + `specs/*.json` | 🔻 **降为参考实现**（不删） | EXP-042 的证据来源；也是"闭合词表 → 可求解 → 可拒绝"这条设计的可跑样例 |
| `DESIGN_v8_DSL_AND_TOPDOWN.md` §5 落地顺序 | ❌ 作废 | §0–§3 保留为参考 |

---

## 三、迁移步骤（Ubuntu）

### 3.1 取代码

```bash
git clone https://github.com/FrankZxShen/NavForge_TEST.git
cd NavForge_TEST
git checkout stage-a/v7-frontier-semantic-search
```

> 分支已包含全部改动。`.env`（DashScope key）**不在仓库里**，需在 Ubuntu 上另建；`out_stage_a/`（结果，124MB+）与 `datasets/` 也不在仓库里，需另行拷贝。

### 3.2 建环境（按 SAGE README 的 pin，不要自己挑新版本）

```bash
conda create -n sagenav python=3.9 -y && conda activate sagenav
conda install habitat-sim=0.2.5 headless -c conda-forge -c aihabitat -y
pip install "numpy==1.23.5" "opencv-python-headless==4.10.*"
python -c "import habitat_sim, numpy; print(habitat_sim.__version__, numpy.__version__)"
```

> ⚠ **最危险的一个坑**：装 torch/ultralytics 会把 numpy 顶到 2.x，**静默破坏 habitat-sim**（要求 <1.24）。装完任何新包都要重跑上面那行验证。

### 3.3 先跑离线自测（不需要数据集）

```bash
cd code
python -m tools.stage_a.selftest_body     # 期望 24 PASS / 0 FAIL
python -m tools.stage_a.selftest_dsl      # 期望 20 项 0 失败
```

### 3.4 复算 EXP-042（不需要数据集，~7 分钟）

```bash
NAVFORGE_OUT=<repo>/out_stage_a python -u -m tools.stage_a.exp_intervention --n-pairs 150
```

期望复现：S1 干预 0.540 / 观察 0.710；S2 干预 0.548 / 观察 0.773；零分布 0.50±0.01。

### 3.5 ⚠ 放量前的**硬前置**：重跑 HM3D 普查

EXP-041 的缺陷 ① 是正确性 bug，**此前全部 HM3D 结果（33,984 次决策、第三轮的 AUC 0.585）都是在带着它的执行体上跑出来的**。

```bash
export HM3D_ROOT=<datasets 路径>
python -u -m tools.stage_a.semantic_task --n-per-scene 30 --semantics l2 --tag _postfix041
```

拿它与 `out_stage_a/stage_a/census_semantic_regret_20b_l2.json` 对比，量化缺陷 ① 挪动了多少。**没做这一步之前，任何基于 0.585 的判断都不作数。**

---

## 四、复现路线：Holodeck vs SceneSmith

| | Holodeck (arXiv 2312.09067, AI2) | SceneSmith (arXiv 2602.09153, MIT+TRI) |
|---|---|---|
| 做法 | LLM 输出**空间关系约束**（靠墙/挨着/在角落），布局优化器求解 | designer(工具集: place/move/scale) ↔ critic(**看渲染图**打分+自然语言反馈) ↔ orchestrator(接受/要求修改/**回滚检查点**) |
| 可行性 | 代码公开（`allenai/Holodeck`），依赖 **AI2-THOR + Objaverse** | **需先确认代码是否已放出**（2026-02 论文，我没有确证） |
| 对我们的价值 | 「LLM 说约束、求解器执行」= **旋钮代码的天然落点** | 「critic 看图给反馈 + 回滚」= **诊断闭环的天然落点** |
| 风险 | Objaverse 资产下载量大；AI2-THOR 需 GPU + headless X | 代码可用性未知 |

**建议顺序：先 Holodeck，后借鉴 SceneSmith 的 critic 循环。**
理由：① 代码确定可得；② 它的「约束 DSL → 求解器」结构与我们已经写过的 `world_dsl.py` 同构（那份参考实现可以直接对照迁移）；③ 目标是「让 Agent 生成针对失败策略的旋钮代码」，而 Holodeck 的约束层就是旋钮该长出来的地方。

> ⚠ 上表中 SceneSmith 的代码可用性、以及 Holodeck 仓库的当前依赖版本，**都需要在 Ubuntu 上实地确认**，不要照抄本文档。

### 复现的验收标准（别一上来就接旋钮）

1. 能按一段文本生成一个可导航的室内场景；
2. 能导出**可通行栅格 + 带类别标签的物体位置**（这是 `FrontierBody` 唯一需要的接口，`GridPathfinder` 已定义好签名）；
3. 同一段文本 + 不同 seed 能生成**多个**场景（干预实验需要配对样本）；
4. 能做**受控改动**（改一处约束 → 其余尽量不变），否则配对设计做不了。

第 4 条是最容易被忽略、也最关键的一条——EXP-042 的全部统计功效都来自它。

---

## 五、下一阶段的待决问题（2026-07-30 回写）

1. ~~D8~~：✅ PI 已于 2026-07-30 采纳“换成会用语义的 π”；实现与 W4 闸门见
   `WORKFLOW_STAGE_A_v9.md` §6、周志 §31。
2. **门限**：0.65 是给**观察式** AUC 标定的。干预式实验该用什么验收标准？（配对 episode 级的 `dz`、或最小可检效应量）
3. **旋钮代码的形态**：Agent 是生成 Holodeck 的约束片段，还是生成一段可执行的场景变换函数？前者安全（闭合词表），后者表达力强（但要沙箱）。

---
*关联：`logs/research_log_2026-W31.md` §25–§31、`logs/idea.md` §7 (D7/D8 已结案)、`HANDOFF_2026-07-29.md`（v8 原计划，**其第四节六步已作废**）。*
