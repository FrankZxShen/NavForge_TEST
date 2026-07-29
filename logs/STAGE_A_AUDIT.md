# Stage A 首次执行 · 代码审计报告

> 2026-07-27 · 审计对象：Ubuntu 侧 `NavForge_TEST_0727` 中新增的三个 Stage A 脚本
> 锚点：`idea.md` v6 §2·C1/C3、§9.2 Stage A
> 结论先行：**Stage A 未完成。**三个脚本各有致命缺陷，其结论不可采信；
> 已停用（移入 `code/tools/deprecated/`），并按 §9.2 规格重写为 `code/tools/stage_a/`。

---

## 0. 一句话结论

Ubuntu 侧交付的是**三个能跑完不报错的脚本**，不是 Stage A 要求的那个实验。
`idea.md` §9.2 给 Stage A 定了三件事：① 用观测受限的现成执行体在 HM3D 上跑；
② 复现 deadend 判据并走通 A+B 新反标定；③ 从真实失败里自生成 1 个新判据并过 A+B。
**三件事都没有真正达成**，而且第 ③ 件的"新判据"是一个恒为真的同义反复——
与 v6 转向所要摆脱的 EXP-013 错误**属于同一类**。

| §9.2 要求 | 交付状况 | 判定 |
|---|---|---|
| ① 冻结 baseline 执行体，**观测受限** | 执行体内部调 `find_path`（全局测地 oracle） | ❌ 违反防线② |
| ② 复现 deadend 判据，走通 A+B | A 段把 island 当 dead-end（概念错）；B 段无 AUC、无 held-out、无阴性对照 | ❌ |
| ③ 自生成 1 个新判据并过 A+B | 新判据 `is_trap` 恒为 True，对照组恒空 | ❌ |
| A 段"多源独立确认 + 阈值鲁棒带" | 单一来源（island 半径）；鲁棒带定义为常量但从未扫描 | ❌ |
| ③ 留出真实场景验证（防线③） | A/B 用同一批 `sorted(...)[:n]` 场景 | ❌ |
| 结果回写 logs | `logs/` 与 0724 快照**逐字节相同**，无任何 Stage A 记录 | ❌ |

另需说明：交付快照里**没有 `results/` 目录**，因此本审计只能就代码判定；
若 Ubuntu 本地存有输出，也不改变下述结论——缺陷在代码逻辑层，输出只会忠实反映缺陷。

---

## 1. 致命缺陷 · 概念：navmesh island ≠ dead-end

`stage_a_hm3d_deadend.py` 与 `stage_a5_new_criterion.py` 都把
"小的 navmesh island" 当作 dead-end 口袋房。

Recast 的 **island = 互不连通的分量**。机器人根本走不进另一个 island，
那不是"进得去出不来的口袋"，而是"压根到不了的碎片"（阳台、家具顶面、悬空台阶）。
而 dead-end 口袋的定义恰恰是**连通且度=1**——Phase 1 的 `build_graph_from_floorplan`
和 EXP-020 用的就是这个定义。

脚本自己的 docstring 写着 "reachable from main island via a narrow passage"，
但代码从未验证可达性——**按定义也不可能验证成功**。

**连带后果**：`stage_a5_new_criterion.py` 的"瓶颈严宽度"判据建立在这个错误之上，
且实现为

```python
def estimate_bottleneck_width(nav, main_radius, pocket_radius):
    return min(pocket_radius * 2, 2 * AGENT_RADIUS)      # ≤ 0.34
...
CRITICAL_WIDTH = AGENT_RADIUS * 2                        # = 0.34
is_trap = bottleneck_w <= CRITICAL_WIDTH                 # 恒为 True
```

已数值穷举验证：在 main_radius ∈ {1,5,20,50} × pocket_radius ∈ (0.01, 40] 的
2000 组取值下，`is_trap == False` 的反例数 = **0**。

于是 `non_traps` 恒为空集：B 段"trap vs non-trap 卡停率对比"的对照组不存在，
`np.mean([])` → `nan`，Mann-Whitney 分支被 `if trap_stall and non_stall` 静默跳过。
**这个"自生成新判据"没有任何信息量**——它不是弱结论，是零结论。

---

## 2. 致命缺陷 · 实现：`passage_width` 恒为默认值

`stage_a_navmesh_qc.py` 用

```python
boundary = (binary_dilation(mask_i) & mask_j) | (binary_dilation(mask_j) & mask_i)
bdt = distance_transform_edt(~boundary)
passage_width = bdt[boundary].min() * 2 * CELL
```

两处错误：
1. `bdt` 是 `~boundary` 的距离变换，在 boundary 格上恒为 0 → `passage_width = 0`；
2. 更根本地，`ndimage.label` 出来的不同 label 之间**至少隔 1 个空格**，
   1 次膨胀够不到对方 → `boundary` 恒为空 → 走 `else` 分支 `passage_width = 1.0`。

已在合成栅格上逐 gap 验证：

| 两区间隔 | 结果 |
|---|---|
| 0 cell | 被 label 合并成 1 个区域，根本不产生边 |
| 1–3 cell | boundary 为空 → `passage_width = 1.0`（默认值） |
| ≥4 cell | 4 次膨胀够不到 → 不产生边 |

**推论**：`NARROW_BAND=(0.34, 0.49)` 永远接不到 1.0 → **narrow 判据恒返回空**；
所有边权恒为 1.0 → shortcut 的 `gain = detour/1.0` 退化成"跳数"，
环上每条边都会被误报为 shortcut。四个判据里三个是坏的。

此外该文件有**两个同名 `load_scene` 定义**（第一个是没写完的残桩），
以及 `len(pts)==0` 时 `floor_h` 未定义会抛 `UnboundLocalError`。

---

## 3. 致命缺陷 · 方法：参考执行体是全知 oracle

`idea.md` §2·C3 对 B 段防线②写得很清楚：**参考体须观测受限，非全知 oracle**。

但 `step_toward_nav()` 内部：

```python
path = habitat_sim.ShortestPath(); ...
found = nav.find_path(path)          # ← 全局最短路
if not found or len(path.points) < 2:
    return pos                       # ← 走不了 = "卡停"
```

执行体沿**全局最优路径**前进，因此它永远不会撞墙——它会绕过去。
唯一会"卡停"的情形是 `find_path` 失败，即目标点不在 navmesh 上。
于是 **`stalled` ≡ "目标点不可达"**，这是 pathfinder 可达性的同义反复，
与 EXP-013"用 M 的置信度解释 M 的失败"是同一类循环。

雪上加霜：waypoint 由 `dp_pos + wp_dist*(cos θ, sin θ)` 直接生成，
不做 `snap_point`，大概率落在墙里 → `find_path` 必失败 → 几乎所有 branch 立刻判 `is_dead_end=True`。
这个 B 段**无论场景几何如何都会输出接近 100% 的"dead-end"**。

对照 Phase 0/Phase 1：那里的 `step_toward` 是**直线 euclid 意图探针**（撞墙即停），
正因为它"笨"，卡停才携带几何信息。首版把它换成 A*，等于把信息全抽走了。

---

## 4. 缺失 · A+B 反标定的统计内容根本没实现

`stage_a_hm3d_deadend.py` 的 docstring 承诺
"Measures: dead-end prediction vs actual follower stall → AUC on held-out scenes"。
实际代码里：

- 没有 AUC
- 没有 calib / held-out 划分（A、B 两段都用 `sorted(...)[:n_scenes]`，同一批场景）
- 没有阴性对照
- 没有任何显著性检验（`stage_a5` 里有一处 Mann-Whitney，但在恒空对照下被跳过）
- A 段承诺的"多源独立确认"只有一个源（island 半径→πr² 圆近似）
- A 段承诺的"阈值鲁棒带" `WIDTH_ROBUST_BAND` 被定义为常量后**从未被使用**

即：C3 的**科学内容整体缺席**，剩下的是描述性计数。

---

## 5. 其它问题

| 问题 | 位置 | 说明 |
|---|---|---|
| 无用死代码 | `get_island_points()` | 忽略 `island_idx` 参数，返回随机点 |
| 逻辑复制 | `stage_a5_behavioral` 的 per-island 循环 | `pocket_cluster = argmin(cluster_sizes)` 在循环内恒为同一簇，N 个 pocket 得到 N 份重复测试 |
| 聚类无关性 | 两个 B 段 | 用 KMeans 在 XY 上分簇再取"最小簇"当口袋，与 island 归属无关 |
| 计算后丢弃 | `distances_to_main`、`geo_start` | 算完不用 |
| 硬编码路径 | 三个文件 | `/workdir/szx/...` 写死，无 env 覆盖 |
| 场景集不一致 | `run_val_set` vs `analyze_scene` | 一个列 `val_glb/`，一个优先找 `val/` |
| 治理越界 | `stage_a_navmesh_qc.py` | 重新引入 PI 已**舍弃**的 narrow、已**延期**的 hub/shortcut（`PHASE1_KNOB_SIGNALS.md` §5） |
| 命名混淆 | `--stage A/B` | 这是 C3 的 A 段/B 段，不是 §9.2 的 Stage A/Stage B；冷启动 Agent 极易误读为"已经做完 Stage B" |
| 无记录 | `logs/` | 与 0724 快照逐字节相同，违反项目"每次实验都回写 logs"的纪律 |

---

## 6. 重写：`code/tools/stage_a/`

按 §9.2 与 §2·C3 重新实现，模块化并**可离线自测**。

| 模块 | 职责 | 修掉的缺陷 |
|---|---|---|
| `navgrid.py` | 稠密栅格化 navmesh → 核心腐蚀分割 → 区域邻接图（门洞净宽） | §1 概念错、§2 宽度恒定 |
| `pathfinder_api.py` | pathfinder 适配层 + 合成栅格 stub | 硬编码路径；使上层不依赖 habitat |
| `reference_body.py` | `BlindGreedyBody`：只用 `try_step` 的观测受限执行体 + 硬断言 | §3 全知 oracle |
| `criteria.py` | 判据注册表 / 几何特征白名单 / 冻结（源码+SHA256） | §1 恒真判据；R2 特征越界 |
| `calibrate.py` | A 段（漏斗独立确认 + 20 组阈值鲁棒带）+ B 段（AUC / 显著性 / held-out / 阴性对照） | §4 统计缺席 |
| `hm3d_scenes.py` | HM3D 发现与加载（走 `HM3D_ROOT` 环境变量） | 硬编码路径、场景集不一致 |
| `synth_worlds.py` | 4 个 GT 已知的合成户型 | 无法离线验证 |
| `run_stage_a.py` | 唯一入口：`--selftest` / `a1` / `a2` / `a3-evidence` / `a3` | 命名混淆；分步纪律 |

### 6.1 关键设计决定

1. **dead-end = 连通图上度为 1 的区域**（回到 Phase 1 定义），而非 island。
2. **区域分割 = 净空腐蚀 + free 内逐圈膨胀**：`core = clearance ≥ R_CORE` 把门腐蚀掉
   得到房间核心，再只在 free 内扩散回填（永不穿墙）。门洞净宽 = frontier 上
   **最大**净空半径 ×2（frontier 是横切通道的割线，其最宽处即通道中心）。
3. **栅格化改为确定性稠密扫描**（逐格 `is_navigable`），不再"随机采点再栅格化"。
   实测原因：几千个随机点在 8cm 栅格上恒为稀疏（92m² 房子需 ~14500 格），
   EDT 因此恒为 0，核心腐蚀取不到任何房间核心 → 整栋房子退化成 1 个区域。
4. **`R_CORE` 必须大于门净宽的一半**：实测 0.8m 门在 `R_CORE=0.45` 下切不干净
   （7 个房间只分出 4 个区域），`0.55` 下干净（7/7）。默认值定为 **0.55**。
5. **参考体只许调 `try_step`**，并由 `assert_observation_limited()` + 自测里的
   源码扫描双重把关（自测会检查 `rollout()` 函数体内不出现 `find_path`/`geodesic`/`ShortestPath`）。
6. **判据 = 纯函数(几何特征) → {fires, score}**，特征白名单固定；
   通过 A+B 后连同源码与 SHA256 一起冻结，运行期零 agent 参与。

### 6.2 过关门限（全部在 held-out 上判）

| 关卡 | 门限 |
|---|---|
| A · 漏斗独立确认（Recast 路径必须穿过那唯一门洞） | ≥ 0.80 |
| A · 阈值鲁棒带（5×4=20 组 `r_core × min_region`） | ≥ 0.60 |
| B · held-out AUC | ≥ 0.65 |
| B · Mann-Whitney 单侧 p | ≤ 0.05 |
| 阴性对照判据 AUC | ∈ [0.35, 0.65]，越界则判管线有偏、结论作废 |

### 6.3 离线自测结果（mac，无 habitat，本次已实跑）

```
[C0] 拓扑判据 vs 构造 GT
  synth_linear   regions= 7 edges= 6  deadend: got=6 expected=6  PASS
  synth_star     regions= 5 edges= 4  deadend: got=4 expected=4  PASS
  synth_cycle    regions= 5 edges= 5  deadend: got=1 expected=1  PASS
  synth_open     regions= 1 edges= 0  deadend: got=0 expected=0  PASS
[C1] A 段漏斗测试          mean funnel pass = 1.000 (>= 0.80)   PASS
[C2] 防线② 源码扫描        rollout() 内全局规划调用: 无          PASS
[C3] B 段(合并样本)        deadend AUC=0.685 p=4.55e-05
     阴性对照              AUC=0.565 ∈ (0.35,0.65)              PASS
[C4] AUC 实现自检          perfect=1.00 inverted=0.00 random=0.50 PASS
[C5] held-out split 确定性                                       PASS
SELFTEST: ALL PASS
```

构造门宽 0.80m，实测门洞净宽读数 0.80 / 0.96m（±1 格），量纲与数值均正确。

> 注：合成世界只有 4 个、样本量小，**held-out 子集不具检验功效**，
> 故自测在合并样本上判统计管线是否正确；`B_AUC_MIN`/`B_P_MAX` 这两条真门限
> **只在 HM3D 上判**（`--stage a2/a3`）。自测验的是代码，不是科学结论。

---

## 7. 对 Stage A 状态的正式判定

- **Stage A 未完成**，`idea.md` §9.2 的三个子目标 ①②③ 均未达成。
- 首版的三个脚本**不可作为任何结论的依据**；已移入 `code/tools/deprecated/`。
- 重写版已通过离线自测，可直接上 Ubuntu 按 `REPRODUCE_STAGE_A.md` 执行 a1→a2→a3。
- **D2 红线未触碰**（全程未放量生成、未训 π），治理上无越界；
  但 `stage_a_navmesh_qc.py` 重新引入了 PI 已舍弃的 narrow 旋钮，属规格越界，重写版已移除。

---

## 8. 补记（2026-07-28）· 本审计的修法本身是一次过度矫正

> 本节由 PI 在 2026-07-28 指出的方法论错误触发，回写进审计报告本体。**§3 的诊断是对的，§6 的修法是错的。**

### 8.1 二阶错误

§3 正确地指出：首版参考体内部调 `find_path`（全局最短路），使 `stalled ≡ 目标点不可达`，是与 EXP-013 同类的同义反复。

**但 §6 的修法是把规划器整个拿掉，换成 `BlindGreedyBody`（朝目标直着走、撞墙贴墙滑）。这治错了病。**

| | 会规划？ | 知道全图？ | 结果 |
|---|---|---|---|
| 首版 | ✅ | ❌ **全知** | 同义反复（§3 正确指出） |
| 重写版（§6） | ❌ **不会规划** | ✅ 只知局部 | **测杂物与墙，不测建筑结构**（本次发现） |
| v7 应该是 | ✅ **完整规划能力** | ✅ **只知已观测部分** | 测 **frontier 选择** |

首版的病是**全知**（知道整张地图），不是**会规划**。正确的修法是**保留完整规划能力、限制知识范围**。§3 引用的防线②"参考体须观测受限、非全知 oracle"——受限的是**观测**，不是**能力**。

### 8.2 判决实验（EXP-023，Ubuntu 侧）

同样 570 对起止点、同样步长、同样卡停判定，只换策略：

| | 直线执行体（a2 用的） | 会规划的执行体 |
|---|---|---|
| 卡停率 | 69% | **0%** |
| 到达率 | 26% | **74%** |

8/8 场景规划执行体卡停率均为 0%。393 次卡停中 262 次(67%)规划体直接走到；其余**也不是卡停**，是 60 步预算耗尽（测地距离中位数 8.8 m、最大 14.7 m，而 60×0.25=15 m）。

→ **100% 的卡停是执行体的产物，不是世界的性质。**

> ⚠ **证据边界**：该探针用**完整 navmesh**，只证明"世界可通行 / 卡停是执行体产物"，**未证明部分图智能体会成功**——那是重写后 Stage A 要测的。
> ⚠ **复现状态**：脚本在 Ubuntu 侧 `/mnt/data/joey_tr/zhixuan/probe_planner_vs_blind.py`；mac 无 habitat/HM3D 且无免密 ssh，本地未独立复跑，上表为 Ubuntu 侧报告值。

### 8.3 对本审计结论的效力分割

| §6 的产物 | 现判定 |
|---|---|
| `navgrid.py`（稠密栅格化 / 核心腐蚀分区 / 邻接图 / 门洞净宽） | ✅ **保留**，§1/§2 的概念错与实现错确实被修对了 |
| `pathfinder_api.py` / `hm3d_scenes.py` / `synth_worlds.py` | ✅ 保留 |
| `criteria.py`（注册表 / 特征白名单 / SHA256 冻结） | ✅ 保留；但 `deadend_topo` **降为管线自测用例**（deadend 旋钮已由 PI 舍弃） |
| `calibrate.py`（A 段漏斗+鲁棒带、B 段 AUC/显著性/held-out/阴性对照） | ✅ **统计骨架保留**；因变量须由二值 `stalled` 改为连续（`path_ratio`/`backtrack_rate`/`wasted_steps`） |
| **`reference_body.py`（`BlindGreedyBody`）** | ⛔ **作废，必须重写为 `FrontierBody`**（部分图建图 → frontier 提取 → 贪心选择 → 部分图上 A*/FMM），并断言 `idea.md` §1.5 的 E1/E2/E3 |
| §6.3 mac 离线自测 ALL PASS | ✅ 仍有效——它验的是**代码正确性**（栅格化、门宽读数、AUC 实现、held-out 确定性），不是科学结论 |
| **a2/a3 在 HM3D 上的行为接地结论** | ⛔ **作废**（因变量来自不合格执行体） |

### 8.4 教训（写进 `idea.md` §1.5 执行体契约）

项目已在执行体这一处**连栽两次**。任何执行体必须同时满足：**E1 会规划**（A*/FMM 在其所知地图上最优）、**E2 只看已观测部分**（禁止 `pf.is_navigable` 逐格刷全图、禁止对全图 `find_path`）、**E3 决策显式发生在 frontier 上**。三条缺一不可，且须有机器可读断言 + 源码扫描双重把关。

---
*本报告如实记录审计所见，不粉饰亦不夸大。§1–§7 为 2026-07-27 首次审计；§8 为 2026-07-28 对本审计自身修法的回写。与后续实测冲突时先指出冲突再回写。*
*关联：`idea.md` v7 §0.3/§1.5/§9.2、`PHASE1_KNOB_SIGNALS.md` v2、`code/tools/deprecated/README.md`、`REPRODUCE_STAGE_A.md`、`research_log_2026-W31.md`。*
