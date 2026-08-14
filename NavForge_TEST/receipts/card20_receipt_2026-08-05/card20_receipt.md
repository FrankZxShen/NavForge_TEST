## 执行卡 20 · 回执

**日期**: 2026-08-05
**状态**: 部分完成（主线 T1✅ T3✅ / Infinigen A✅ B✅ / T2 T4 T4C-E 受阻或未执行）

---

### T0 key
- 已撤销 / 冒烟 = PASS ✅

---

### 主线 · 闭环

#### T1 · Holodeck 5 场景
- 成功：**5/5** ✅
- DeepSeek 适配正常（`HOLODECK_LLM_BACKEND=deepseek` + `DeepSeekLLM` 适配器）

| # | 房间 | 可走面积 | 物体 | 类别 | episode | wall time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 117 m² | 148 | 65 | 10 | 16:09* |
| 2 | 6 | 84 m² | 67 | 55 | 10 | 7:21 |
| 3 | 6 | 82 m² | 68 | 46 | 10 | 9:06 |
| 4 | 6 | 104 m² | 212 | 56 | 10 | ~8 min |
| 5 | 6 | 84 m² | 76 | 44 | 10 | 8:02 |
> \* 首次运行含 AI2-THOR runtime asset cache 建立

**① 单场景生成时间**：首场景 16 min（一次性缓存），后续 **~7–9 min/场景**。1000 场景 ≈ 120–150 h 单机。

**② 多样性**：
- 面积：94 ± 14 m²，CV = **0.15**（场景间有实质差异）
- 类别并集 = **153**（每场景 44–65，分布各异）
- 房间数 = 恒为 6（同一 query 约束）
- 场景**不是**高度雷同 ✅

**③ DeepSeek 调用**：Holodeck 内部 log 不含 token 统计（DeepSeekLLM 适配器未记录 usage）。预估每次生成调用 ~3–5 次（房间选择 + 家具选择 + 物体放置），需改进适配器以记录 token。

#### T2 · AI2-THOR 渲染
- **受阻**：`Controller(scene=scene_json)` 需要 `commit_id=8524eadda...` 的 AI2-THOR 构建，但该版本在 Linux 上无构建。
- 本地已有 Holodeck 使用的构建（`thor-Linux64-3213d486...`），但 `Controller` API 不兼容。
- **需要从 Holodeck 源码中抄正确的起法**（`utils.py:44` 等处直接传 `commit_id=THOR_COMMIT_ID`，同样会失败——但 Holodeck 在生成过程中成功使用了 AI2-THOR，说明存在其他起法）。

#### T3 · SAGE 数据契约 ✅
- `SAGE_DATA_CONTRACT.md` 已写，四问均有出处：
  1. 目录树：`CG-DATA-InteriorGS/<scene>/traj_NNNN/point_N/{front,left,right}.png`
  2. `poses.jsonl` → 渲染图 → `{problem, images, answer}`：`pipeline_trajectory_and_render.py:770-958`
  3. `answer` = EQA 导航经验文本（`:201`）
  4. 每条样本对应 **3×N 张图**（N = 轨迹点数）

#### T4 · 训练冒烟
- 未执行（等 GPU 时间窗口 + SAGE 环境搭建）

---

### 副线 · Infinigen

#### A · 耗时解析 ✅
- parse_infinigen_timing selftest: 7/7 PASS
- gen_42 + gen_43 合计 387 min，平均 **193.5 min/scene**
- 无未分类阶段 ✅（gen_42 的 `some_new_stage` 在 gen_43 中被分类为 `solve_medium`）

#### B · 定位 ✅
- 最贵的三个：**solve_large** (44.4%) + **solve_medium** (22.8%) + **populate_assets** (18.4%)
- 直接可省（solve_small + pose_cameras + skirting 等）：**23.9 min/scene (12.4%)**
- 含 populate_assets：额外 **38.2 min/scene (19.7%)**

#### C · 降本生成
- 安全档（`navforge_cheap.gin`）：**失败**——`solve_large` 阶段求解器无法满足 lighting 约束
- 耗时仅 **~2 min**（vs ~3h），说明配置有效减时但关掉了必需阶段
- 激进档未跑（安全档先失败，按卡要求停止）

#### D · 验收
- 未执行（依赖 C 产出场景）

#### E · 可控性
- verify_infinigen_spec selftest: **6/6 PASS** ✅
- 未执行完整流程（依赖 C 产出场景）

---

### T5 · 周志与 idea
- §33.42–33.44 已写 ✅
- idea.md diff: §9.1⑥（更正 D3 桥定位）、§9.3（Infinigen DSL 可控性）、§7 D2（最小闭环路线）

---

### 打包
- grep 'sk-' = clean ✅
