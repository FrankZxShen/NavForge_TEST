# Phase 1 · M1.1 · 参数化户型生成器(T3) — 设计与验证

> 2026-07-21(W30)· EXP-017 · 对应 `PHASE1_WORKFLOW.md` §5·T3(v1.1 合并了原 T5 参数化)
> 代码:`NavForge_TEST/code/tools/phase1_floorplans/{__init__.py,generators.py}`
> 验证:`phase1_structure_qc.py --validate-floorplans`(在 infinigen env 跑,含 shapely)

## 0. 结论先行
- **5 个参数化户型生成器写完并全部验证通过**:5 旋钮 × 3 档(low/mid/high)× 3 seed = **45 个户型,ALL PASS**(occlusion 按 best-effort,只验几何合法不验结构)。
- 验证走 `--from-floorplan` **精确建图**(直接从户型 dict 的 rooms/doors 建图,无 Phase 0 那种墙抽取有损性),再跑 M1.0 已标定的四判据断言 `intent_matched`。
- **尚未进 Infinigen/UE**。下一步 T3a(gin/import 冒烟)+ T4(全流水线)涉及生成,是更重的一步。

## 1. 参数化框架
- 入口:`phase1_floorplans.generators.plan(knob, factory_seed, level)`,以及每旋钮×每档的 module 级可调用对象(`deadend_mid`/`hub_high`/…,`functools.partial`),供 gin `Solver.floor_plan="tools.phase1_floorplans.generators.deadend_mid"` 直接指到。
- **拓扑由代码保证、几何由 seed 随机**:`rng=np.random.default_rng(factory_seed)` 抖动房间尺寸/位置,但控制流保证旋钮的拓扑不变量(口袋房必只 1 门、枢纽必接 N 门、shortcut 必成环、narrow 门宽必落 band)。
- **房间命名合法**:`<语义>_<层>/<编号>`(如 `living-room_0/0`、`closet_0/1`),前缀限 `room/base.py` 的 Semantics 枚举——已在代码注释钉死,避免 `Semantics(...)` ValueError。
- 单位 m(Infinigen 户型用米);验证时 ×100 转 cm 复用判据常量(AGENT_RADIUS=17cm、narrow band=[34,49]cm)。

## 2. 五旋钮实现要点(拓扑不变量 → 判据)
| 旋钮 | level 控制 | 拓扑保证 | 判据命中 |
|---|---|---|---|
| deadend | 口袋房数 1/2/3 | 每口袋房恰好 1 门、互不相连 | 度=1 叶子 |
| hub | 外围房数 4/5/6 | 外围房*紧贴中心墙*(共享墙段)、门开在共享段 → 真连通 | 中心度=N≥4 + 介数 top1 |
| narrow | band 内紧/中/松 | 恰好 2 房 1 门,门净宽 = `LineString.length` ∈ [0.34,0.49]m | 最小门净宽落 band |
| shortcut | detour 目标(走廊下探深度 d=2/4.5/8m) | A-B 直连 open(近路)+ A-竖廊-横廊-竖廊-B(远路)成环 | 移除近路边 detour≥1.8× |
| occlusion | 走廊长 5/7/9m | 仅保证「直路+目标」几何(遮挡靠家具多 seed,见 §4.5) | 户型侧不判(best-effort) |

> **hub 曾有真 bug**:初版外围房放在半径 R 处、与中心*有缝*,门悬空(geom_ok=False,Infinigen 会丢门)。改为**外围房紧贴中心 4 面墙、门开在共享墙段**后通过。教训:门必须落在两房共享墙边界上(`_floorplan_geom_ok` 断言:连接线须贴≥2 房边界 <6cm)。

## 3. 验证结果(45 户型 ALL PASS,节选)
```
knob       level seed rooms edges maxdeg leaf minDoor detour  intent geom_ok
deadend    mid    0     3     2      2    2    98.3   1.00    True    True  OK
hub        mid    0     6     5      5    5    80.3   1.00    True    True  OK   (中心度5=真hub)
hub        high   0     7     6      6    6    80.3   1.00    True    True  OK
narrow     low    0     2     1      1    2    36.1   1.00    True    True  OK   (门宽36cm落band)
narrow     high   0     2     1      1    2    47.5   1.00    True    True  OK   (门宽47cm落band)
shortcut   mid    0     5     5      2    0    80.8   4.68    True    True  OK   (detour 4.68x)
shortcut   high   0     5     5      2    0    80.8   6.95    True    True  OK
occlusion  mid    0     3     2      2    2    90.8   1.00    None    True  OK   (best-effort)
```
- narrow 门宽随档单调(36→42→47cm),全落 band。shortcut detour 全 ≥1.8(4.5–6.9×)。hub maxdeg 随档 4→5→6,全判为真 hub。
- **注意**:此处 hub 能验(合成/精确户型有真 hub),补上了 Phase 0 真实数据「无 hub 正样本」的缺口。

## 3b. T3a gin/import 冒烟 —— **已通过(EXP-018, 2026-07-21)**
**钉死的正确调用方式**(infinigen env):
```bash
export PYTHONPATH=/mnt/data/joey_tr/zhixuan/NavForge_TEST/code/tools:$PYTHONPATH
cd /mnt/data/joey_tr/zhixuan/infinigen
python -m infinigen_examples.generate_indoors --seed 42 --task coarse \
  --output_folder <OUT> -g fast_solve.gin overhead.gin \
  -p compose_indoors.terrain_enabled=False \
     compose_indoors.invisible_room_ceilings_enabled=True \
     'Solver.floor_plan="phase1_floorplans.generators.deadend_mid"'   # 点分模块路径,非文件路径;外层单引号保住 gin 需要的内层双引号
```
- **验证结果**:
  - 官方 `example` 户型完整跑通(13:48),`solve_state.json` = `dining-room_0/0`+`kitchen_0/0`(predefined 分支确认触发,非 fallback)。
  - 我的 `deadend_mid`:**完整 coarse 跑通(26:13,EXIT=0)**,`solve_state.json` 房间 = `living-room_0/0`+`closet_0/0`+`bedroom_0/0`(正是 deadend_mid mid 档:主厅+1closet+1bedroom 两口袋),scene.blend 852MB。模块 import+调用+建房+家具+populate 全链路通。
- **T3a 抓到并修的真 bug(重要)**:房名 `_rm(prefix, n, level=0)` 的实参顺序写反,把索引塞进了 **level 槽** → `closet_1/0`(第 1 层楼!)→ `PredefinedFloorPlanSolver` 跨层 solidify → `KeyError: 'closet_1/0'`。**教训:房名 level 段必须=0(单层),`/n` 是同类型房间的 0 基序号**(如两个 closet = `closet_0/0`,`closet_0/1`)。已改用 `_Namer`(恒 level 0、按类型计数),并给 `_floorplan_geom_ok` 加房名格式检查(语义前缀合法 + level==0),这类 bug 现在纯字符串检查秒级抓出,不用 14min Infinigen 跑。
- **耗时观察(给 T4 预算,实测)**:单场景 coarse 生成 example=13:48、deadend=26:13。取 ~15-30min/场景,T4 五场景光生成 ≈1.5-2.5h,必须后台跑+轮询,别前台阻塞。

## 4. 下一步(需 PI 已允,涉及生成)
- **T3a 已完成**(见 §3b)。
- **T4 全流水线**:5 户型(mid,seed=42)跑 生成→USD→UE navmesh→branch 采样,每场景过 `phase1_structure_qc --from-floorplan`(结构 G2)+ `phase1_metrics`(工程 G3-G7)+ branch 触碰(G8)。
- 复现:`conda run -n infinigen python phase1_structure_qc.py --validate-floorplans`
