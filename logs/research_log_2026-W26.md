# 🧪 实验周志：2026-W26

- **起止日期：** 2026-06-22 ～ 2026-06-28
- **本周核心 Vibe：**
  把 NavForge 收敛进协议；打通"Infinigen 多房间 house → UE 可导航(navmesh 连通)"，为在 UE 复验 E1 扫清阻塞。

---

## 1. 本周概览

- **本周主要问题：** `Discussion.md` Thread #1 — 关门导致 navmesh 跨房不连通(headless)。
- **里程碑：**
  - [x] M1：Infinigen coarse → USDC → UE5 渲染(布局 grounded 合法) — 单场景 1.26GB。
  - [x] 协议初始化(expert) + idea/method 种入 + UE bridge 契约(Q3)锁定。
  - [x] **方法决策**：M = 导航结果预测器(弃 Exp-A latent-PE)，验 H1'。见 `method.md`/`Discussion.md`#2。
  - [ ] 门/navmesh：多房间 house 移除门扇后 navmesh 跨房连通(程序化裁决)。
  - [ ] 写 `code/ue_bridge.py`，在一个连通 house 上复现 H1'(导航结果误判↔π失败)。

### EXP-2026W26-002 · 批量不完整场景：根因 + verifier v0

- **源意图：** 批量随机生成部分场景缺结构(terrain 啃进室内)。
- **根因(核 Infinigen 文档)：** terrain 开着且相交(命令缺 `terrain_enabled=False`) + `fast_solve` 少求解步摆不全 + 批量崩溃无内置过滤。
- **Agent 动作：** `inspect_and_open_doors.py` 加 `--audit`(成分统计 + terrain/空场景标记 = C2 verifier v0)。
- **解法：** A 重生成都加 `terrain_enabled=False`、正式集去 `fast_solve`、过量生成；B `--audit` 批量筛，FAIL 的剔除。
- **决策(2026-06-26，已修订)：** **全量重跑，改用仓库正经批量工具 `manage_jobs`**(自带按内存定并发/重试/per-seed 日志)，不再手写 xargs。
- **两条踩坑纠错：**
  - ⚠️ 手写 `xargs -P 8` 无并发管控/超时/崩溃处理 → 24h 零产出。改用 `manage_jobs` + `local_*.gin`(按 RAM 定并发)。
  - ⚠️ "去 fast_solve" 错 → 整屋全求解过慢。**保留 `fast_solve.gin`**(仓库 Whole Home 示例即用它)。完整度靠 `terrain_enabled=False` + `--audit`，不靠去 fast_solve。
- **coarse-only 做法：** `--pipeline_configs` 去掉 `monocular.gin blender_gt.gin`(渲染/GT) → 只跑 coarse/populate 几何，渲染交 UE。文档无现成 coarse-only 示例，先 `--num_scenes 2` 验。
- **命令(整屋/coarse/无渲染/无 terrain/留 fast_solve)：**
  `manage_jobs --output_folder outputs/indoors_dataset --num_scenes N --pipeline_configs local_<RAM>GB.gin indoor_background_configs.gin --configs fast_solve.gin --pipeline_overrides get_cmd.driver_script='infinigen_examples.generate_indoors' --overrides compose_indoors.terrain_enabled=False`
- **状态：** 待 Ubuntu 跑 `--num_scenes 2` 验(出 coarse 几何? 无 render 任务? 单 seed 耗时?) → 放量。

---

## 2. 实验记录

### EXP-2026W26-001 · 门清点 + 移除门扇 + 连通性裁决

- **源意图(Original Vibe)：** 让 Infinigen 多房间 house 在 UE headless 下房间互通，能采跨房导航分支。
- **Agent 动作：** 新增 `code/inspect_and_open_doors.py`(Blender bpy)。清点支持，并据清点结果加 `--open rotate`：绕铰链(局部宽度轴端竖直边)转 90° 开门，只动 10 个 `*Factory*spawn_asset` 门扇、保留 9 个 `door.00X` 门框。
- **清点(已跑)：** 19 门相关 = 10 门扇(parent=door.00X/entrance) + 9 门框(无 parent)。PI 决策：**旋转开门，不删除**。
- **状态：** 待 Ubuntu 跑 `--open rotate --export` 重导 USD。
- **关键指标(待填)：** 门 object 数 / 移除数 / 重导后 navmesh 岛数 / 跨房 sample 对的可达率。
- **判据：** 移除门扇后，随机房间对的测地距由 inf → 有限 的比例显著上升(目标：主连通分量覆盖 ≥ 绝大多数可行走面积)。

**结论(待填)：**

**下一步(待填)：**
- [ ] 若连通成立 → 写 `ue_bridge.py`，跑 `run_all.py` 复现 E1(EXP-2026W26-002)。
- [ ] 若 bpy 门结构与预期不符 → 据清点输出修正移除逻辑。

---

### EXP-2026W26-005 · 车道B：UE5+SPEAR 栈搭建 + 无头渲染冒烟（绕开关门阻塞）

- **源意图(Original Vibe)：** 趁 navmesh 阻塞未解、coarse 生成只吃 CPU/RAM 时，用空闲 GPU 把 UE5+SPEAR 栈立起来，验 `ue-bridge-contract` 的 12 个仿真接口——这是 Track B 的真正前置，且**不依赖多房间 navmesh 连通**（可用单房间/M1 单场景验证）。
- **机器实况(本机=Ubuntu H100)：**
  - GPU：2× **H100 NVL 95GB**，空闲；磁盘 `/mnt/data` 42T 可用。
  - UE：`UE5.5.4` **已预编译**(`UnrealEditor-Cmd` 在位)；SPEAR `main` 分支官方就是 **UE 5.5** 目标（doc 直接引用 `Linux_Unreal_Engine_5.5.4.zip`）→ **零版本兼容风险**。
  - 前置：conda / gcc13 / g++ / make / cmake 全在（**无需 sudo apt**）；`nvidia_icd.json` 在位（无头 Vulkan）。
  - 场景：M1 USDC 在位 `infinigen/outputs/my_export/export_scene.blend/export_scene.usdc`(609MB)。
- **Agent 动作(已完成)：**
  1. `conda create -n spear-env python=3.11` + cmake。
  2. `git clone --recurse-submodules spear-sim/spear` → `./spear`(boost 171 子模块全齐)。
  3. `pip install -e python`(spear 包) ✓
  4. `install_python_package_in_editor_env.py` → 装进 UE 自带 python ✓
  5. `copy_engine_content.py` ✓
  6. `build_third_party_libs.py --unreal-engine-dir UE5.5.4` —— **后台编译中**(rpclib→boost→yaml-cpp，用 UE 自带 clang)。
- **待执行：** `install_python_extension.py` → `run_uat.py -build -cook -stage -package -archive -pak`(出 `SpearSim.sh` standalone) → `run_executable.py` 开 `apartment_0000` 无头渲染冒烟 → 写 `ue_bridge.py:SimEnv`(对齐 `sage_bridge` 签名) → 单房间端到端跑一条 branch grounded 真值。
- **判据(分级)：**
  - 栈级：`SpearSim.sh` 能 headless 启（`--render-offscreen` + nvidia ICD），开 `apartment_0000` 不崩。
  - 接口级：`get_observation` 三 pass(rgb/depth/semantic)非全零；`geodesic_distance` 通路有限、堵死 inf；`snap_point` 落 navmesh。
  - 集成级(M2)：单房间 Infinigen 场景上 `run_all.py` 出 `branches.parquet`(至少 1 条 branch grounded 真值)。
- **状态：** ✅ 栈搭建完成 + 三支柱接口无头验证通过（详见结论）。

- **关键指标(已测，本机 H100)：**
  - 搭建：第三方库(boost/rpclib/yaml-cpp) ✓；`spear_ext` ✓；`run_uat -build -cook -stage -package -archive -pak` **ExitCode=0，6m54s** → standalone `SpearSim.sh` 生成。
  - **栈级 ✓**(`getting_started`)：SpearSim 无头启(`renderoffscreen`+nvidia ICD)，Python RPC 连上，spawn actor + 调 C++(`GetActorScale3D` 1→4、读 location) → `Done.`。
  - **接口级·RGB ✓**(`render_image`)：渲出 512×512×3 真实图，min/max=0/255、mean=90.05、**颜色多样性 61364**(非全黑/非恒定) → `get_observation` RGB pass 成立。
  - **接口级·NavMesh ✓**(`sample_nav_mesh`)：运行时 `USpNavigationSystemV1.Build()` 构建 `ARecastNavMesh`，`get_random_points` 返回 100 个真实可导航点(z=28=floor)，`get_random_reachable_points_in_radius` 可达性查询成功 → `pathfinder.get_random_navigable_point` / `sample_navigable_point` / 可达性 成立。**直接也为 Thread #1(关门→navmesh 连通) 的"程序化连通裁决"备好了能力。**
- **两处踩坑纠错：**
  - ⚠️ SPEAR main `utils/system_utils.py:14` 用了未导入的 `log`(仅 `ENVIRONMENT_VARS` 非空才触发) → 补 `from spear.utils.log_utils import log`(editable 安装本地修)。
  - ⚠️ 无头机崩在 **cv2.imshow/waitKey**(找不到 X display，core dump)，非 SPEAR 问题 → 渲染示例做去 GUI 的 `run_headless.py` + `QT_QPA_PLATFORM=offscreen`；并发坑：`timeout` 杀 python 会留 SpearSim 孤儿致下次 PID 不匹配，需按 PID 自排除清理。

**结论：** UE5.5.4 + SPEAR(main) 栈在 H100 无头跑通，`ue-bridge-contract` 的三大能力面（驱动/渲染/navmesh）已在内置 `apartment_0000` 上验证 → Track B 的平台前置**解除**，且不依赖多房间连通。

**下一步：**
- [x] **Gap#1 完成** — depth/semantic/geodesic 全验通（见 EXP-2026W26-005b）。
- [ ] **Gap#2：导入 Infinigen M1 USDC** 到 SPEAR（进行中）。
- [ ] 写 `code/ue_bridge.py:SimEnv`（对齐 `sage_bridge` 12 方法签名），单房间场景端到端跑一条 branch grounded 真值(M2 集成判据)。

---

### EXP-2026W26-005b · 车道B Gap#1：depth + semantic + geodesic 补验（内置场景）

- **源意图：** 补全 `get_observation` 的 depth/semantic 两路 + `geodesic_distance` 真值查询，凑齐 `ue-bridge-contract` 的接口面。
- **Agent 动作：** 写 `spear/examples/lane_b_validate/run.py`（合并：navmesh build + `sp_depth_meters_`/`final_tone_curve_hdr_`/`sp_object_ids_uint8_` 三 capture 组件 + `segmentation_service` + `navigation_service.find_paths`）。无头跑通。
- **关键指标(H100 实测，apartment_0000)：**
  - **RGB** 512×512×4，0/255，mean 132.5 ✓
  - **DEPTH** 512×512 float16，**真实米制 2.39–76.75 m**，finite=100% ✓
  - **SEMANTIC** int32，**30 id / 31 descs**，真实 actor 名(`Meshes/02_floor/Floor`、`05_chair/LivingRoom_Chair_01`…) ✓ —— 即契约承诺的"UE actor 层级免费语义"。
  - **GEODESIC** `find_paths` 4 折点，**geodesic=265.2 ≥ euclid=250.6** ✓（路径长≥直线，物理正确）；不可达将返回空路径(→ `geodesic_distance`=inf 的来源)。
- **踩坑：** teardown 时 `BufferError: cannot close exported pointers`（共享内存 buffer 未先释放）——良性，发生在结果取出之后；写 bridge 时在 close 前显式释放 read_pixels 的 buffer 引用即可。
- **API 映射确认：** `get_observation`→3 capture 组件 read_pixels + `segmentation_service.get_segmentation_data`；`geodesic_distance`→`navigation_service.find_paths` 累加折点距；`get_semantic_objects`→`segmentation_data` 的 descs(actorName→category)。
- **状态：** ✅ Gap#1 完成。证据图 `spear/examples/lane_b_validate/out/{rgb,depth,seg}.png`。

---

### EXP-2026W26-005c · 车道B Gap#2：Infinigen M1 USDC → SPEAR 几何导入

- **源意图：** 把验证从 SPEAR 内置 `apartment_0000` 接到我们自己的 Infinigen 数据——即 `ue_bridge.SimEnv.__init__` 说的"打开导入的 USD 关卡"。
- **现状盘点：** UE5.5 自带 `USDImporter`/`USDCore` 插件；SPEAR 无 USD 导入工具 → 走 **UE 编辑器 Python**(`run_editor_script.py --launch-mode full --render-offscreen`)。M1 `export_scene.usdc`(609MB, `PXR-USDC` 有效)。多房间 `6b746232` **只有 .blend，需先 blend→USD** 才能进 SPEAR。
- **Agent 动作：** uproject 启用 `USDImporter`；写 `spear/pipeline/import_infinigen_usd.py`(防御式 `AssetImportTask`+`UsdStageImportOptions`)。
- **关键指标(H100 实测)：** `import_asset_tasks` 返回 **417 对象**，落 `/Game/Infinigen/M1/export_scene/`：**54 StaticMesh + 186 MaterialInstanceConstant + 176 Texture2D + 1 TextureCube**。**工厂名完整保留**(`SM_BedFactory`、`SM_KitchenCabinetFactory`、`SM_GlassPanelDoorFactory`…) → 正是 `get_semantic_objects`(名→category) 的来源。exit=0，无真崩溃("CrashGUID" 是 UE 启动固定日志)。
- **结论：** **Infinigen USD → UE/SPEAR 几何导入打通**。三大平台前置(驱动/渲染/navmesh) + 我们自己的几何导入，全部在 H100 无头跑通。
- **诚实的剩余(完整"可导航"还差)：**
  1. 导入物现在是 editor content 资产，**还没摆进一个 Level**；需 spawn 成 actors + 建 Level。
  2. **navmesh 能否在 Infinigen 网格上 build 取决于碰撞几何**——导入的 StaticMesh 是否带 collision 是下一个要验的点(很可能是真正的 navmesh 阻塞所在，且与 Thread#1 关门问题正交)。
  3. 多房间场景需先 Blender 导出 USD。
- **下一步：** 见 EXP-2026W26-005d（navmesh 落地）与 005e（多房间 blend→USD）。

---

### EXP-2026W26-005d · 车道B Gap#2 收尾：Infinigen 几何上真实生成 navmesh（H100 无头）

- **源意图：** 回答"Infinigen 几何在 UE 里到底能不能走"——把导入几何摆进可导航 Level 并让 Recast 真正在其上 build。
- **Agent 动作（关键管线，均落 `spear/pipeline/` 与 `examples/lane_b_validate/`）：**
  1. `import_infinigen_usd` 的 `AssetImportTask(import_actors=True)` **保留空间变换**把 USD 摆进 Level（几何以 StaticMeshComponent 挂在通用 AActor 下，非 AStaticMeshActor）。
  2. 全部 StaticMesh 的 `body_setup.collision_trace_flag = CTF_USE_COMPLEX_AS_SIMPLE` + 组件 `can_ever_affect_navigation=True`（Infinigen 无简化碰撞，用渲染网格当碰撞）。
  3. **navmesh 引导踩了一串坑**（均已解）：`new_level` 空地图运行时 `Build()` 不会 `SpawnMissingNavigationData`（0.00s 空转）；手放 RecastNavMesh 会在加载时被当"无用"清除；`unreal.CubeBuilder` 不可构造、`BrushBuilder.build` 不暴露；删 SPEAR 场景 actor 触发 `ASpStableNameManager` 断言崩溃。**最终方案：复制已带可用 nav 引导的 `debug_0000` 场景为 `/Game/Maps/InfinigenM1`**（继承已注册的 NavMeshBoundsVolume+RecastNavMesh+WorldSettings），中和其调试几何（关碰撞/导航+挪到 z=-50000，不删），resize nav 体覆盖 Infinigen 包围盒，并把 RecastNavMesh 设 **RuntimeGeneration=DYNAMIC**（否则 Static 只读残留烘焙 tile）。
  4. SPEAR **editor 启动模式**(`LAUNCH_MODE=editor, EDITOR_LAUNCH_MODE=game`)加载未 cook 关卡；`USpNavigationSystemV1` 需 `get_default_object(create_if_needed=True)` 先建 CDO 再包装（库内 `get_unreal_object` 用 False→空指针断言）。
- **关键指标（H100 实测，Infinigen M1 = 11 actor / 113 SM 组件 / 59 网格）：** `Build total execution time` = **0.18s**（真实重建，非 0.00s 空转）；**随机可导航点 200/200**、种子半径 30m **可达 200/200**、`find_paths` 测地路径成立。
- **诚实的核心发现（grounded）：** 可导航点落在 **z=0.67–3.07m、XY 仅 6.4×3.3m 的连通 patch**，**不是 z≈0 主地板**。→ Infinigen 地板"渲染网格当复杂碰撞"**没生成连续地面 navmesh**，Recast 只在抬升面（家具/台面）找到可走区。**这是 NavForge 关心的 grounded 缺陷**：几何可导入、navmesh 可生成，但地面碰撞质量需处理。
- **结论：** **"Infinigen 几何上建 navmesh" = 打通（真实重建+可达+可寻路），但地面覆盖不足是明确的下一步**（Infinigen 地板碰撞治理：mesh 合并/单独地面 collision/CoACD 凸分解，或调 Recast CellHeight/AgentMaxStepHeight）。与 Thread#1 关门问题正交。
- **下一步：** ①Infinigen 地板 collision 治理 → 复采点验地面覆盖率；②写 `code/ue_bridge.py:SimEnv`（对齐 sage_bridge 12 方法）端到端跑一条 branch。

---

### EXP-2026W26-005e · 任务2：blend→USD 可转性分析 + 多房间实证

- **源意图：** blend 能否（在 SPEAR 或 Infinigen 基础上）直接转 USD；并验证多房间 `6b746232`。
- **分析结论：** Infinigen `tools/export.py` 的 usdc 分支底层就是 **Blender 原生 `bpy.ops.wm.usd_export`**，但外包不可省的预处理（apply modifiers、realize/保留 geonode 实例、**把程序化材质烘焙成贴图**、玻璃处理、Omniverse 命名）。裸跑 `usd_export` 会丢全部程序化材质 → **必须走 Infinigen 封装**。`export_scene.blend/` 是该工具产出的**目录**（含 usdc+textures），非 blend 改名。
- **Agent 动作（infinigen env: bpy 4.2.0 + trimesh + gin + coacd 齐全）：** `python -m infinigen.tools.export --input_folder .../6b746232/coarse --output_folder outputs/6b746232_usd -f usdc -r 1024`。
- **关键指标（实测 exit=0）：** 多房间 `coarse/scene.blend`(1.45GB) → `export_scene.usdc` **1.53GB，有效 `PXR-USDC` 头**，贴图已烘焙，另产 `export_scene.zip`(862MB, Omniverse 包)。同一命令对多房间通用（少量 texture-copy warning 是源=目标重名，无害）。
- **结论：** **blend→USD 可直接转（用 Infinigen 封装），多房间已实证**。可接 005d 管线导入 SPEAR 建 navmesh。
- **下一步：** 把 `6b746232_usd` 走 005d 管线（更大/多房间场景，正好压测地面 collision 覆盖问题）。

---

### EXP-2026W26-005f · 车道B Gap#2 修正：Infinigen 地面 navmesh 真相 + 干净地面盒（H100 无头）

- **源意图：** 用户指令"A→B 自动推进"——A=治理 Infinigen 地面 collision 拿到地面覆盖。先诊断 005d 的"z=0.67–3.07m patch"到底是不是 Infinigen 地板。
- **诊断（pxr 直读 USD，权威）：** M1 USD `metersPerUnit=1.0, upAxis=Z`；**单间卧室 6.5×7.5×2.87m**，`bedroom_0_0_floor` = **z=0.101m 零厚度平面**，家具/床顶 0.8–1.9m，吊灯 2.68m。UE 导入 ×100（X 650cm 对齐）。
- **修正 005d 的结论（重要）：** 005d 里"200 可导航点 z=0.67–3.07m"经排查**并非 Infinigen 几何**——而是**模板 `debug_0000` 的 Cube/Sphere 道具**（它们是通用 AActor，非 AStaticMeshActor，被旧的中和逻辑漏掉，我反而给它们开了导航）。按 `SM_*Factory*` 网格名重新分类、把 10 个非-Infinigen sm-actor 全部中和后：**Infinigen 几何单独产生的 navmesh = 空**（Build 0.00s、`get_random_points` RPC 超时）。
- **根因：** USD 导入的 StaticMesh 复杂碰撞对 Recast 导航构建器不可见（`bAllowCPUAccess=False`，且零厚度地板平面），故 Infinigen 网格既不产地面也不产家具障碍。
- **Agent 动作（`build_level_infinigen.py`）：** ①按 `SM_*Factory*`/`'World'` 容器精确分类，只留 Infinigen，其余中和；②按**地板 actor**锚定 nav 体（z 从 26m 错误值修正到 3m 正确范围）；③设 `allow_cpu_access=True`（需 mesh 重建才完全生效，暂未起效）；④**兜底：在地板平面放一块薄碰撞盒（引擎 Cube 缩放）**作为干净可导航地面。
- **关键指标（H100 实测，地面盒方案）：** `Build total` = **1.31s**（真实充分重建）；**随机可导航点 200/200，全部 z=1cm = 连续地面**；XY 覆盖 747×1941cm；可达 200/200；测地路径 12.3m 横跨房间。产 `nav_points.csv` + `navmesh_topdown.png` + `navmesh_3d.html`（本地可视化）。
- **结论（诚实）：** **A 达成——Infinigen 卧室现有连续可导航地面**（经干净地面盒）。**但 Infinigen 家具网格仍不产生障碍**（同一碰撞 cook/CPU-access 限制）；要让家具成为真实障碍，需对 USD 导入网格重建碰撞（`allow_cpu_access`+rebuild，或 CoACD 凸分解生成简化碰撞）。地面盒是合法的导航地面，家具-障碍是下一步。
- **下一步：** ①B：多房间 `6b746232_usd` 走同一管线；②家具碰撞 cook（allow_cpu_access+rebuild / CoACD）让家具成障碍；③写 `code/ue_bridge.py:SimEnv` 端到端。

- **本地可视化交付（Windows/Ubuntu）：**
  - `spear/examples/lane_b_validate/out/navmesh_3d.html` — 交互式 3D nav 点（浏览器打开，可旋转缩放）。
  - `spear/examples/lane_b_validate/out/navmesh_topdown.png` — 俯视+侧视覆盖图。
  - Blender 打开 `infinigen/outputs/my_export/export_scene.blend/export_scene.usdc`（M1）或 `outputs/6b746232_usd/export_scene.blend/export_scene.usdc`（多房间）看完整贴图场景。
  - UE 本地：打开 `spear` 工程的 `/Game/Maps/InfinigenM1` 关卡。

---

### EXP-2026W26-005g · 车道B B步：多房间 6b746232 走同一管线（H100 无头）

- **源意图：** A→B 的 B——把多房间 `6b746232_usd`（1.53GB, 191 网格/7 地板件）走 005f 同一 navmesh 管线，验证规模化。
- **Agent 动作：** `build_level_infinigen.py` 参数化（`--usd/--level/--dest`）；修复多房间的 km 级离群污染——**改用组件 `get_world_location()` 点采样 + 百分位**替代 `get_actor_bounds`（后者对 'World' 容器取并集会被杂散 prim 拉到 17km），地板 z 由 7 个 floor 组件中位数定。
- **关键指标（实测）：** `Build total` = **2.41s**；**200/200 可导航点覆盖 ~18×23m 整屋**（z=14cm 地板），可达 200/200，测地路径 8.5m（3 折点，有拐弯）。产 `nav_points_multi.csv` + `navmesh_multi_topdown.png` + `navmesh_multi_3d.html`。
- **结论：** **管线规模化通过**——单间(M1)与多房间(6b746232)都得到连续可导航地面。地面盒方案通用；家具-障碍仍待碰撞 cook（同 005f）。

---

### EXP-2026W26-005h · 家具变真障碍：USD 导入网格碰撞 cook（H100 无头）

- **源意图：** 用户指令——让 Infinigen 家具在 navmesh 里成为真实障碍（不只是空地面）。
- **诊断（`probe_collision.py`）：** USD 导入的 StaticMesh **`nav_collision=None` 且 `agg_geom={}`（空简单碰撞）** → 对 Recast 导航构建器完全不可见（`allow_cpu_access=True` 已设也没用，因为复杂碰撞的 nav 走 nav_collision）。这就是"Infinigen 几何不产 navmesh"的根因。
- **方案抉择：** 凸分解对**紧凑家具**可行，但对墙/地板/天花等**壳网格会把整房间填实**（壳的凸包=房间盒）→ 只对家具（`SM_*Factory*`，排除 floor/rug/wallart/curtain 等 flat 类）做 `StaticMeshEditorSubsystem.set_convex_decomposition_collisions(sm, 8, 24, 1e5)` 生成简单碰撞 + trace_flag=`SIMPLE_AND_COMPLEX`；壳网格跳过（地面盒供地板）。
- **关键指标（实测）：**
  - **M1**：37 家具网格凸分解，`Build` **1.31→1.87s**（更多碰撞被处理），200/200 可导航点**明确绕开 40 个家具轮廓**（俯视图 gray box 内无点）。
  - **多房间 6b746232**：**143 家具网格凸分解**，`Build` 2.37s，200/200 覆盖 18×23m，**145 个家具轮廓全部被 nav 点绕开**。
- **结论：** **家具变真障碍达成**——Infinigen 家具/物件现在在 navmesh 上挖洞成为障碍，agent 需绕行；地面盒供地板、家具供障碍。可视化（`navmesh_*_obstacles_topdown.png` + `_3d.html`）叠加家具轮廓，直观证明点云绕障。
- **诚实的剩余：** ①墙仍不作分隔（壳凸包问题，房间间无墙阻隔，门-连通性待做——可用 per-wall box 碰撞或复杂碰撞+NavCollision 生成解决）；②个别家具 bbox 有 km 级离群（单个杂散 prim，仅影响侧视图）。
- **下一步：** ①墙-分隔（rooms-by-doors 连通性）；②写 `code/ue_bridge.py:SimEnv` 端到端。

---

### EXP-2026W26-005i · 端到端复跑 + 发现"空地面边框"缺陷并修复（per-floor slab）（H100 无头）

- **源意图：** 用户指令——一步到位跑通端到端（场景完整性→navmesh→完整性验证→可视化），输出"场景几何+导航结构叠加"图证明合理完整覆盖。
- **Step1 完整性（`extract_scene_geometry.py`, pxr）：** M1 USD 69 网格(1 floor/1 wall/44 furniture)，多房间 210 网格(5 floor/5 wall/151 furniture)，均 `metersPerUnit=1.0, upAxis=Z`，bbox-fail=0。确认 UE 导入坐标变换 **UE_X=USD_X, UE_Y=−USD_Y**（Y 翻手性），据此把 USD 帧几何对齐到 navmesh 点帧。
- **诚实缺陷（本次新发现）：** 密采样(1500 点)可视化暴露——旧"单个大地面盒=地板外扩 250cm pad"方案把 **~81%(1217/1500) 的 navmesh 建在房子外的空边框里**（点在墙外 2.5m 环带），只有 19% 落在真实房间地板。这不是忠实的"在家具房间里导航"场景。
- **修复（`build_level_infinigen.py` §4b）：** 单大盒 → **每个地板网格一块薄碰撞盒**（`floor_boxes` 收集 floor 组件世界 footprint，逐块 spawn，+40cm pad 跨墙厚/门洞）。navmesh 只在真实房间地面生成，家具凸分解在其上挖洞。另修可视化：墙壳(room-sized bbox)改**只画边框**不填充，天花从 wall 类移出。
- **关键指标（复跑实测，1500 采样点）：**
  - **M1**：VERDICT NAVIGABLE，1500/1500，1 块地板盒，37 家具凸分解；内-地板占比 19%→**63%**（span 6.9×8.0m≈房间尺寸）；50cm agent 栅格覆盖 **100%**（33m² free）。
  - **多房间 6b746232**：NAVIGABLE，1500/1500，**5 块地板盒**，143 家具凸分解；span 从旧 18.3×23.4m 收紧到 **14×18.8m**（=地板 footprint 13.7×18.7m）；内-地板占比 19%→**89%**；覆盖 **98.6%**（161.5m² free）。
- **可视化产物（本地可验）：** `out/navmesh_{M1,Multi}_scene.png`（左俯视：真实地板/墙边框/家具障碍 + 蓝色 navmesh 可行区 + 1500 采样点 + 覆盖率；右 X-Z 剖面：navmesh 贴地、家具在其上）＋ `_scene.html`（plotly 可旋转）。图中蓝色可行区在家具灰块处留洞、5 房间被墙框界定、无空边框。
- **结论：** **端到端复跑通过且更忠实**——修掉空边框缺陷后，navmesh 收敛到真实房间地面(89% 点在地板内)，家具障碍在其上挖洞，覆盖 M1 100%/多房间 98.6%。工具链修复：`run_editor_script` 无头需导出 `VK_ICD_FILENAMES`(nvidia vulkan) 否则编辑器启动即退出1；标记出现即杀编辑器（挂起退出会浪费 timeout）。
- **诚实的剩余：** ①墙仍不作分隔（同 005h，房间间靠 40cm pad 桥接反而是连通的，rooms-by-doors 结构未做）；②M1 内-地板 63% 因单间小(46m²)pad 占比偏大，可减 FPAD；③多房间 z 仍有 km 级离群 prim（仅影响侧视 clip）。
- **下一步：** ①墙-分隔(rooms-by-doors)；②`code/ue_bridge.py:SimEnv` 端到端。

---

### EXP-2026W26-005j · 墙-分隔(rooms-by-doors) + RGB/深度渲染 + navmesh 质检迭代（H100 无头）

- **源意图：** 用户 6 步流程——①场景完整性 ②RGB+深度采集 ③navmesh ④质检(穿模/bug/迭代) ⑤墙-分隔 ⑥RGB/深度/碰撞/墙 叠加可视化。
- **④质检（`qc_navmesh.py`）：** 家具穿模/出界 **0/44(M1)、0/151(Multi)**（无家具穿墙出房）；nav 溢出 M1 37%/Multi 11%（pad 边缘，被⑤墙修正）；z 离群仅 Multi 1 个 7.8km 杂散 prim。
- **⑤墙-分隔（核心新功能）：** 壳墙凸包会填满房间→改**光栅化真实墙网格三角形**：`extract_walls.py` 取 wall mesh 竖直三角形→投影 XY→按 8cm 栅格标记→合并成薄盒；**门洞天然保留为缺口**（凸包会填死）。M1 15 盒 / Multi 85 盒（`wallmask_*.png` 可见门缝）。`build_level` §4c 逐盒 spawn 楼板→天花高的 BlockAll 墙障；`wall_boxes` 最小厚度 22cm（>Recast 默认体素 19cm 防漏）。
- **迭代修正的 bug（用户要求的"bug 识别与修正"）：**
  1. **墙顶伪 navmesh**：墙盒是实心到顶的立方体→Recast 在其平顶生成不可达 navmesh 岛（M1 z 从 11 涨到 277，**53% 点在墙/家具顶**）→修：`ROOM_H` 400→180，nav volume 顶低于墙顶(~266cm)排除平顶。修后 **z 恢复 11 平地，墙顶岛=0**。
  2. **`cell_size` UE5.5 protected**→放弃，靠 22cm 墙厚防漏。
  3. **RGB 顶视被天花挡**：`hidden_in_game` 对 SceneCapture 不可靠→改 `visible=False`（全视图隐藏），M1/Multi 各隐 1/5 天花。
  4. **顶视 overlay 尺度错位**：透视 FOV 设置没生效→改**正交投影**(`ProjectionType="Orthographic"` 字符串，数字 1 会崩 SPEAR json)+`OrthoWidth`→world XY↔像素精确线性，叠加严丝合缝。
- **关键指标（复跑实测，1500 采样）：**
  - **M1**：NAVIGABLE，z 平 11cm，墙顶岛 0，覆盖 **99.2%**(33m²)，路径绕行 **1.37x**。
  - **Multi**：NAVIGABLE，z 平 14cm，覆盖 **96.3%**(162m²)，路径绕行 **1.68x**（明显穿门绕行）。
  - 顶视渲染：M1/Multi 正交 RGB+深度，天花已隐（M1 深度 min 3.79m 无天花；Multi 顶视 6% 残留天花、56% 家具、8% 地板——家具主导，确认天花隐成功）。
- **⑥可视化产物（本地可验，`out/`）：** `overlay_{M1,Multi}.png`（**正交 RGB+深度 各叠加 navmesh 点+墙盒+穿门路径**，尺度精确对齐）；`navmesh_{M1,Multi}_walls.png`（墙分隔+覆盖率+路径示意）；`collision_{M1,Multi}.png`（碰撞清单：地板/家具/墙盒 + 穿模质检）；`wallmask_{M1,Multi}.png`（墙占据栅格，门缝可见）；`rgb_*/depth_*.png/.npy`。
- **结论：** **6 步全过**——rooms-by-doors 达成（墙障挖洞、门洞连通、路径穿门 1.37-1.68x），并修掉墙顶伪 navmesh、顶视天花、叠加尺度 3 个真 bug；顶视 RGB(M1 家具清晰)+深度+navmesh 精确叠加。工具链：`run_editor_script` 需 `VK_ICD_FILENAMES`；标记即杀编辑器；正交投影解决顶视尺度。
- **诚实的剩余：** ①40cm 楼板 pad + 门洞使房间连通（这正是 rooms-by-doors 目标），但个别 nav 点仍溢出墙外 pad(<11%)；②Multi 顶视 RGB 因视野更广(2.2x)+平顶光照，家具对比度低（但深度证实家具被正确捕获）；③单个 km 级杂散 prim。
- **下一步：** `code/ue_bridge.py:SimEnv` 端到端（12 方法对齐 sage_bridge）。

---

### EXP-2026W26-005k · 端到端具身导航：navmesh 上跑 A* 路径规划 + UE 内具身 rollout 验证（H100 无头）

- **源意图：** 用户——"实现端到端的逻辑，最终能跑动基于场景 navmesh 的具身导航路径规划（例如 A*）验证"。
- **① 自建 A* 规划器（`spear/pipeline/astar_navplan.py`，离线跑于导出 navmesh）：** 将 1500 采样点栅格化成 20cm 占据栅格（free=样本覆盖），墙盒按 agent 半径(18cm)膨胀后**挖成障碍**；8 邻接 octile A*（禁对角切角）；LOS string-pulling 平滑；候选端点对 farthest-point 采样后**取几何/直线绕行比最大**的对，暴露最"绕门"的任务。
- **② 关键 bug + 修正（真发现）：** Multi **NO PATH**——AR=0 仍 35 连通块、起终点分属不同块。诊断非墙膨胀所致，而是 **1500 点对大场景太稀（Multi ~50-60cm 间距）**，门洞(~80cm)常无采样点→栅格断连（而 Recast Detour 本身能连通）。修：对 free mask 做**形态学闭运算**（膨胀 CLOSE=2=40cm 再腐蚀），**先闭合再挖墙**——门洞无墙盒故闭合能穿门连通，墙在闭合后被挖回故绝不穿墙。修后 Multi 起终点同块（主块 2376 格），仍保留 9 个独立房间块（未过度合并成一坨，证墙仍分隔）。
- **③ 具身 kinematic rollout（离线）：** 点 agent 沿平滑路径 15cm 步进，每步测到**原始未膨胀墙盒**的最小间隙；traversable ⟺ 最小间隙 ≥ agent 半径。
- **④ UE 内真具身 rollout（`spear/examples/lane_b_validate/embodied_rollout.py`，在线跑于活 Recast navmesh）：** 载入已建关卡→`sp_nav.Build` 建+沉降 navmesh→**逐段 `find_paths` 交叉验证**我们的 A* 每段在真 navmesh 上可达→驱动 ego 相机(眼高 135cm，yaw=路径切向)沿密化路径走 8 帧→拼 `ego_<tag>.png` filmstrip。
- **关键指标（实测）：**
  - **M1**：单大卧室，A* **475cm**（直线比 1.0，房内无障碍→正确），最小间隙 25cm，具身 traversable；UE 内 **段可达 1/1**，Recast 全程 **475cm ≡ A* 475cm**（直路两法一致）；ego 8 帧走过 床+绿毯+台灯→黑格书架。
  - **Multi**：A* **1615cm** vs 直线 425cm = **绕行 3.8x**（绕墙穿门），6 waypoint，最小间隙 23cm(>18)，traversable；UE 内 **段可达 5/5**，Recast 全程 1551cm vs A* 1615cm（**差 4%**，栅格 A* vs 连续 Detour，吻合极好）；ego 8 帧走过 客厅(紫沙发/圆毯)→**门洞走廊**→餐厅(桌椅)→厨房(橱柜/水槽)。
- **结论：** **端到端打通**——真场景 RGB→navmesh→自建 A* 规划→UE 内具身 agent 实走，并被活 Recast navmesh 逐段交叉验证（M1 1/1、Multi 5/5，长度 4% 内一致）。产物 `out/`：`astar_{M1,Multi}.png`（3 联：真 RGB 叠 A* 路径 | navmesh 栅格 A* | 具身间隙 rollout）、`astar_path_*.csv`、`ego_{M1,Multi}.png`（UE 内 ego filmstrip）、`rollout_report_*.json`。
- **诚实的剩余：** ①闭运算 40cm 为补采样稀疏，若门实际 <40cm 可能误连（当前场景门 ~80cm 安全；根治是提高 navmesh 采样密度）；②M1 大卧室连通块内无内墙障碍故绕行比=1.0（Multi 才显门路由 3.8x）；③ego 部分帧贴墙偏暗（近几何真实现象）。
- **下一步：** `code/ue_bridge.py:SimEnv` 端到端（12 方法对齐 sage_bridge），把该 A*+rollout 封成 curriculum 可调用的导航任务生成器。

---

### EXP-2026W26-005m · 用户 Bug 报告修复：家具障碍识别 + 封顶/光照（H100 无头）

- **源意图：** 用户 Bug 报告——Bug1：navmesh 无视家具（M1"床"被穿过），A* 穿过家具；Bug2：Multi 光照异常/大量黑暗、M1&Multi 天花板未封顶。
- **Bug1 定位（量化确认）：** geom 家具盒**需 Y 翻转**(UE_Y=−USD_Y)后比对——**17.3%(M1)/26.3%(Multi)** nav 点落在家具下（床53/垫44/桌38…；地毯虽也"覆盖"但平铺可走，正确）。根因：§3 家具用**凸分解(8 hull)保留床下凹腔**，Recast 允许"钻过悬空障碍"→把床/桌下地面网格化。
- **Bug1 修复（两层）：**
  1. **A* 规划器（权威层，`astar_navplan.py`）：** 从 geom 读**实体家具**（顶>20cm 且底<40cm 落地、按名排除 rug/mat/blanket/door/curtain）Y 翻转后**挖出栅格障碍**（agent 半径膨胀）；地毯天然保留可走。→ M1 绕行 1.37/Multi **3.10x 绕家具穿门**，min-clear≥agent、traversable，**路径可视化确认绕开床/桌**。
  2. **源 navmesh（`build_level` §4d + `extract_furniture.py`）：** 每件实体家具 spawn floor→(ROOM_H+60) **实心 nav-relevant BlockAll 盒**（顶高于 nav volume 避免墙顶式岛，实测 z 保持平 11/14）。
- **Bug1 诚实剩余：** 盒法只把 live Recast 下家具点从 17%→~9%（**盒子在 slab 上未被 Recast 完全 carve**——排除 visible=False/only_owner_see/盒底位置后仍残留，判定为 Recast 对 slab 上实心障碍的已知限制，根治需 NavModifierVolume+NavArea_Null）。**但不影响交付**：A* 层显式挖家具→路径不穿家具；ego rollout 沿 A* 路径走→同样不穿。权威避障在规划器。
- **Bug2 修复（用户选"封顶+室内灯+顶视运行时隐藏"）：**
  - **封顶**：`build_level` 默认不再隐藏天花板（`--hide-ceiling` 才隐），ego 看到真实封闭房间。
  - **室内光**：§4e 每房 spawn PointLight（`--lightlm` 默认 **2600 lumens**，近天花、cast_shadows off）+1 SkyLight。**踩坑**：初值 40000lm→**全白过曝**；降到 2600lm 后 RGB mean 176-182 正常。
  - **顶视看进房间**：弃用运行时隐藏天花板（**额外 begin/end frame 破坏 SPEAR 帧协议→begin_frame AssertionError**；组件级 tag 定位也无法安全 SetVisibility），改**正交相机置于天花板下方**(`--camz`，floor+225<天花 268/290)——俯视正交相机上方物体在其身后不渲染，天花自动落画外，零切换零崩溃。
- **关键指标（复跑实测）：** 两场景 NAVIGABLE 1500/1500、z 平（M1 11/Multi 14）；ego rollout M1 段可达 3/3、Multi 5/5（Recast vs A* 4-7% 一致）；顶视 RGB 均值 176-182（不黑不爆）、天花消失、家具清晰；ego filmstrip 天花封顶可见+室内照亮。
- **产物（`out/` 已刷新）：** `astar_{M1,Multi}.png`（RGB 叠 A* 绕家具路径 | 家具挖洞栅格 | 间隙 rollout）、`rgb_{M1,Multi}.png`（封顶+照亮+无天花顶视）、`ego_{M1,Multi}.png`（封闭照亮房间 ego）、`furniture_obst_{M1,Multi}.csv`。
- **结论：** Bug1 在规划器层根治（A* 不穿家具、地毯仍可走）、源 navmesh 部分改善并诚实标注 Recast 限制；Bug2 封顶+室内灯+相机下置全修复。工具链新坑：光强需≪初值防过曝；顶视用正交相机下置而非运行时隐藏天花。

---

### EXP-2026W26-005n · 光照真实感修正 + 天花板材质约束（H100 无头）

- **源意图：** 用户反馈——①场景过亮且偏卡通，非 Infinigen 真实光照；②天花板不允许用透明/反光材质构建。
- **定位：** 项目 `DefaultEngine.ini` 已开 **Lumen GI + 光追反射**(`DynamicGlobalIlluminationMethod=1`, `ReflectionMethod=1`)——渲染器本身支持真实感，卡通/过亮是**我的灯光**问题：`cast_shadows=False`（无阴影→平/卡通）+ 2600lm 过强（地面过曝）+ 单裸点光。
- **修复（§4e）：** 每房 PointLight 改为 **投影阴影**(`cast_shadows=True`，Lumen 出真实阴影+GI 反弹) + **柔化**(`source_radius/soft_source_radius=30`) + **暖白**(`use_temperature`, 5000K) + 强度 2600→**1200lm**（真实灯泡量级）；SkyLight 开 `real_time_capture` 补环境光防死黑。
- **天花板约束：** 代码**从不修改天花板网格/材质**——保持 Infinigen 原始**不透明**材质；顶视靠**正交相机置于天花板下方**（非透明/反光技巧），完全满足约束。
- **实测：** M1/Multi 均 NAVIGABLE 1500/1500、z 平；ego 段可达 M1 3/3、Multi 8/8；RGB 均值 M1 176→**Multi 169.7**（更收敛）；ego/顶视均出现**真实阴影与墙面光衰渐变**（不再平/卡通），天花板不透明可见带灯罩辉光。
- **结论：** 卡通=补阴影（Lumen），过亮=降流明，两者修复；天花板始终不透明、无材质 trick。产物 `rgb/ego/astar_{M1,Multi}.png` 已刷新。
