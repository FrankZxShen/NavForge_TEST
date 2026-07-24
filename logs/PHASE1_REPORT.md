# Phase 1 收官报告 · 生成→验收→可训 闭环可行性

> 2026-07-22 · 作者 Agent(经 PI「全宇宙最耀眼的夏小星」授意)
> 对象:idea.md §4「Phase 1 · 生成→验收→可训 闭环可行性」。本报告如实记录做了什么、验到什么、边界与未决,不粉饰证据强度。
> 锚点:`idea.md`(C1 主线 / M 的 6 预测维度 / 主指标)、`PHASE1_KNOB_SIGNALS.md`(旋钮失败信号规格)、`LOGS/2026-W30.md`(EXP-015~022)。

---

## 0. 一句话结论

**Phase 1 的核心命题——"能在生成阶段按需造出带指定导航结构的场景,并按该结构对应的失败信号验收、产出可训样本"——在收敛集 {deadend, occlusion} 上成立**;完整单场景流水线(生成→USD→UE→navmesh→采样/渲染)已端到端跑通。过程中挖出并处置了旋钮体系的重大边界(Route B 只控拓扑不控门宽;5 旋钮失败语义不统一),据此把 Phase 1 收敛到这两个"硬失败/卡停族"旋钮,narrow 舍弃、hub/shortcut 延 Phase 2。

---

## 1. 命题与边界(与 Infinigen 的分工)

- Phase 0 用"现成场景 + 运行时封门"制造失败,是诊断期应急;Phase 1 要把"造什么结构"升级成**生成阶段的可控旋钮**,这是 C1「blindspot 驱动造什么世界」能落地的前提。
- **Infinigen 复用不改核**;NavForge 增量 = 给房间约束层加"导航结构旋钮" + 一套"结构是否实现 + 是否产出对应失败信号"的 grounded 验收。
- **Route B(预定义户型 `Solver.floor_plan`)能力边界(EXP-021 实测,重要)**:floor_plan 只控**房间形状 + 门位置 + 连通性(拓扑)**;**不控门宽(全局常量 `constants.door_width`)、不控家具(物体求解器随机摆)**。→ 拓扑类旋钮可 Route B;门宽类(narrow)不可;家具类(occlusion)best-effort。

---

## 2. 旋钮体系与失败信号(方法论核心)

`idea.md` §C1:M 只预测 6 个 branch 级结果——`goal-progress / dead-end / k步可达 / 碰撞风险 / 目标可见性 / region 类型`。**每个旋钮压测其中一个维度,验收时必须量该维度的失败信号**(不能一律量 stall,否则误判)。失败信号分两族:
- **硬失败/卡停族**(deadend / narrow / occlusion):机器人物理上完不成——现有采样/渲染流水线能测。
- **软失败/效率族**(shortcut / hub):机器人能完成但绕远/走错——需效率测量层(接 embodied_rollout 量路径比/回溯),Phase 1 未建。

详见 `PHASE1_KNOB_SIGNALS.md`。**这条"旋钮→M维度→失败信号"的精确化,是 Phase 1 最重要的方法论产出**——它把"5 个模糊旋钮"变成可执行规格,也是 blindspot 课程的地基。

---

## 3. Phase 1 收敛集记分卡 {deadend, occlusion}

### 3.1 dead-end —— ✅ 证据强
| 项 | 内容 |
|---|---|
| 结构 | Route B 造"只 1 门的口袋房"(度=1 leaf),`build_graph_from_floorplan` dict 精确验证 |
| 失败信号 | `is_dead_end`:决策点在口袋深处 + euclid 意图穿口袋墙 → 直线 step_toward 撞墙停滞(选项A) |
| 结果 | **口袋决策点产生 4 个 dead_end(closet 3 + bedroom 1),EXP-019 时口袋 dead_end=0 → EXP-020=4** |
| 全流水线 | USD→UE→navmesh→branch 采样端到端通(单场景 P1deadend) |
| 证据强度 | **强**:机制清晰、可视化直观(`P1deadend_optionA.png`)、有对照(随机决策点仅客厅家具卡停) |

### 3.2 occlusion —— ✅ 证据坐实(渲染级 + 对照可视化)
| 项 | 内容 |
|---|---|
| 结构 | Route B 只造"起始房→走廊→目标室"的直路;遮挡靠家具阶段随机摆(best-effort) |
| 失败信号 | 渲染级"目标可见性":agent 拍朝目标视图,把目标 3D 投影到屏幕像素,该处 depth << 目标距离 = 被前景挡 = 不可见(`occlusion_visibility.py`) |
| 结果 | occlusion_mid(42):可达目标 23,**其中 21(≈91%)在渲染视图里被遮挡(不可见)、2 可见**(用*修正后的真实 FOV*重算;数随走廊视点略变但稳定 ~90%;有可见样本作对照,非全遮挡的平凡情况) |
| 可视化 | `P1occ_occ_compare.png`:**同一目标(一张床),远处(走廊,7.5m)被前景挡住不可见(红=更近的遮挡表面),走近(1.1m)后同一床露出可见(绿=目标表面)**。 |
| 证据强度 | **中偏强**:失败信号在渲染级成立、可视化可读;caveat:①遮挡来自"走廊 37 件家具"的密集杂物(best-effort),非受控单遮挡物;②FAR 图的红色高亮是"目标屏幕位附近所有更近像素",非单一遮挡物,稍糙。 |

> **排查修正(PI 指出后)**:PI 反馈"语义与 RGB 不一致 / 看不出右图 / 过曝"。诊断结论:①**语义分割与 RGB 实为对齐**(边缘叠加验证,红边贴合书架格与吸顶灯),"不一致"的观感来自**严重过曝**(RGB 均值 227/255、15% 像素裁剪至白)冲掉了 RGB 内容 + 语义是 object-ID 随机色;②过曝真实存在——`build_level` 用了 `--lightlm 2600`(默认 1200 的两倍)且 get_observation 返回未做 SPEAR 亮度归一的 raw tonemapped RGB;**已在可视化对 RGB 做亮度归一(darken)修复**;③**挖出真 bug:相机真实 FOV=73.7°(非假设的 90°)**——`align_camera_with_viewport` 按视口宽高比调 FOV(视口 90°/4:3 → 方形 capture 73.7°),投影焦距应 f=341 非 256。修正后重算 occlusion 计数 21/23(≈91%),**与修正前 ~90% 基本一致**(因相机对准目标使其居中,计数对 FOV 误差稳健),occlusion 结论在正确投影下依然成立。诊断图 `occ_diagnostic.png`。

---

## 4. 全流水线可行性(idea.md §4 工程指标)

单场景 P1deadend 端到端验证:USD 导出(footprint 合法,非 1e23 退化)→ geom/walls/furniture 提取 → UE dup+build_level(navmesh 建成)→ branch 采样(无 blockers,结构来自生成)→ 渲染观测。**"生成→验收→可训"闭环工程上可行**。已知小问题:`navmesh_on_infinigen.py` 独立采点报 EDITOR_UPROJECT 断言(非阻塞,build_branches 自建 navmesh);故 phase1_metrics 的 G4/G5 在 Phase 1 场景暂算不了。

生成耗时(放量预算):单场景 coarse ≈ 14–28min + UE 建 level/采样另计。

---

## 5. 处置的旋钮(作为 Phase 2 输入)

| 旋钮 | 处置 | 原因 |
|---|---|---|
| **narrow** | ⛔ 舍弃 | Route B 门宽是全局常量,造不出窄门;不为它提前动 Route A(EXP-021,PI 拍板) |
| **hub / shortcut** | ⏸ 延 Phase 2 | 软失败/效率族,需接 embodied_rollout 的路径比/回溯测量层,Phase 1 未建 |

---

## 6. 未决 / 技术债 / 后续

1. **occlusion 可选强化**:可视化已坐实(`P1occ_occ_compare.png` 同一目标远/近对照);若要更干净的"受控遮挡"(非杂物),可后续用指定大件家具占位。
2. **效率测量层**:为 hub/shortcut 接 embodied_rollout 量路径比/回溯(Phase 2)。
3. **phase1_metrics G4/G5**:修 navmesh_on_infinigen 的 EDITOR_UPROJECT,或换取 nav 点方式。
4. `method.md` §2d/§3:BS_b 定义简化为"以 OPE/regret 为主"(EXP-014 遗留)。

---

## 7. D2 决策点(须 PI 拍板)

- **Phase 1 收敛集 {deadend, occlusion} 的"生成→按各自失败信号验收→可产可训样本"闭环已坐实**(occlusion 带上述 caveat)。
- **请示 PI**:是否启动 Phase 2?其输入包括:hub/shortcut 的效率测量层、occlusion 证据强化、以及"用 blindspot 信号驱动课程选旋钮"的正式接线。**放量生成/训 π 须 PI 明确点头,Agent 不自主发起**。

---
*本报告如实记录 Phase 1 的达成与边界;与后续实测冲突时先指出冲突再回写。关联:`PHASE1_KNOB_SIGNALS.md`、`PHASE1_WORKFLOW.md`、`LOGS/2026-W30.md`。*
