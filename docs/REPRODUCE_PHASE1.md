# REPRODUCE_PHASE1.md — 在新 Ubuntu 机器从头复现 NavForge Phase 1

> 面向"另一台 Ubuntu 机器上的 Agent 从头复现"。**平台层(Phase 0:Infinigen→UE→navmesh→branch)的安装/环境见 `README.md` §3–4;本文只补 Phase 1 特有部分 + 端到端命令 + 复现阻断坑。**
> Phase 1 = 生成阶段可控的"导航结构旋钮"(现役 **deadend / occlusion**)→ 按结构对应的**失败信号**验收 → 产出可训样本。详细科学定义见 `logs/PHASE1_KNOB_SIGNALS.md`、`logs/PHASE1_REPORT.md`。

---

## 0. 现役旋钮集(重要,别在弃用的上浪费时间)
| 旋钮 | 失败信号 | Route B 能生成? | 状态 |
|---|---|---|---|
| **deadend** | 撞墙 stall(`is_dead_end`) | ✅ | ✅ 已验证 |
| **occlusion** | 渲染级"目标可见性=否" | ⚠ best-effort(家具随机) | ✅ 已验证 |
| hub / shortcut | 路径比/回溯(软失败) | ✅(拓扑) | ⏸ 延 Phase 2(需效率测量层,未建) |
| narrow | 碰撞 | ❌ **Route B 造不出窄门(门宽是全局常量)** | ⛔ 已弃 |

---

## 1. 前置重资产(新机器最耗时)
- Ubuntu + NVIDIA GPU + Vulkan headless。
- **UnrealEngine 5.5.4**(Linux 版,含 `Engine/Binaries/Linux/UnrealEditor`)。
- **SPEAR 仓库 + 已构建的 SpearSim.uproject**(`$SPEAR/cpp/unreal_projects/SpearSim/SpearSim.uproject`、`$SPEAR/tools/run_editor_script.py`)。
- **Infinigen 仓库**(已安装,`python -m infinigen_examples.generate_indoors` 可跑)。
- conda envs(README §3):`infinigen`(bpy/pxr/**shapely 2.0.5**/scipy/networkx/numpy)、`spear-env`(spear/torch/transformers/scipy/**cv2**/pandas/pyarrow/modelscope)。
- DINOv2(ModelScope 离线,README §4.3)—— **仅"分析层"需要;生成/采样/occlusion 不需要**。
- 本仓库 `NavForge_TEST`。

---

## 2. ⚠ 复现最大阻断:硬编码绝对路径 + 环境变量
代码里大量 `/mnt/data/joey_tr/zhixuan/...`、`/home/joey_tr/...` **硬编码**。新机器**先做**:
```bash
grep -rl "/mnt/data/joey_tr/zhixuan\|/home/joey_tr" NavForge_TEST/code   # 列出所有硬编码文件,按新路径批量替换
```
可用 env 覆盖的(优先设 env,少改代码):
| env | 本机默认值(示例,请改) | 含义 |
|---|---|---|
| `NAVFORGE_OUT` | `/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out` | 所有产物根目录 |
| `EXPA_ROOT` | `/mnt/data/joey_tr/zhixuan/SAGE_Pro/头脑风暴/Exp-A` | Exp-A 分析栈(`build_branches` import) |
| `SPEAR_USER_CONFIG` | `.../lane_b_validate/user_config_editor.yaml` | SimEnv 配置(指向 UE 项目 + level 槽) |
| `OUTCOME_ENCODER` | `/mnt/data/joey_tr/zhixuan/models/dinov2-base` | DINOv2(仅分析) |
| `PYTHONPATH` | — | **生成时须含** `$REPO/code/tools`(import `phase1_floorplans`) |
| `VK_ICD_FILENAMES` | `/usr/share/vulkan/icd.d/nvidia_icd.json` | UE headless Vulkan |
编排里的 UE 路径(建议也改成 env):`UE_DIR`(UE5.5.4 根)、`SPEAR`、`REPO`(=NavForge_TEST)、`LEVEL=/Game/Maps/InfinigenM1`、`DEST=/Game/Infinigen/M1_level`。
非 env 的硬编码(须 grep 替换):`code/sim/build_branches.py` 的 `_DEF_OUT`/`EXPA`、`code/sim/ue_bridge.py`、`code/orchestrators/*.sh` 头部、`code/tools/phase1_*` 的默认 OUT。

先设好(按本机为例):
```bash
export REPO=/mnt/data/joey_tr/zhixuan/NavForge_TEST
export SPEAR=/mnt/data/joey_tr/zhixuan/spear
export UE_DIR=/mnt/data/joey_tr/zhixuan/UE5.5.4
export INFINIGEN=/mnt/data/joey_tr/zhixuan/infinigen
export NAVFORGE_OUT=/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export LEVEL=/Game/Maps/InfinigenM1 DEST=/Game/Infinigen/M1_level
```

---

## 3. Phase 1 关键代码(都在 `$REPO/code/`)
- `tools/phase1_floorplans/{__init__,generators.py}` — 5 参数化户型生成器(Route B)。档位:`<knob>_<low|mid|high>`。
- `tools/phase1_structure_qc.py` — 结构裁判 + `build_graph_from_floorplan`(dict 精确建图)。命令:`--selftest`(检测器合成标定)/`--validate-floorplans`(**须 infinigen env**)/`--calibrate`(Phase 0 场景)。
- `tools/phase1_metrics.py` — 工程指标 G3–G7(`--regress`)。
- `sim/build_branches.py` — branch 采样;`--structural-regions <json>`(选项A:强制决策点入死胡同口袋);`--wpmode euclid`;Phase 1 **无 `--blockers`**。
- `sim/occlusion_visibility.py` — occlusion 失败信号(渲染级目标可见性 + 远/近对照可视化;含 `_real_focal` 查真实 FOV、`darken` 压过曝)。
- `pipeline/{extract_scene_geometry,extract_walls,extract_furniture,dup_template,build_level_infinigen}.py`。

---

## 4. 端到端复现

### 4.A deadend 旋钮(tag=P1deadend)

**(1) 生成(infinigen env)** — 单场景 coarse ≈ 15–28 min
```bash
conda activate infinigen
export PYTHONPATH=$REPO/code/tools:$PYTHONPATH
cd $INFINIGEN
python -m infinigen_examples.generate_indoors --seed 42 --task coarse \
  --output_folder $NAVFORGE_OUT/phase1/smoketest/deadend_gen -g fast_solve.gin overhead.gin \
  -p compose_indoors.terrain_enabled=False compose_indoors.invisible_room_ceilings_enabled=True \
     'Solver.floor_plan="phase1_floorplans.generators.deadend_mid"'
```
> 点分模块路径,**外单引号保内双引号**;确认 solve_state.json 房间是设计的房间(living-room/closet/bedroom)。

**(2) USD 导出 + 提取(infinigen env)**
```bash
python -m infinigen.tools.export --input_folder $NAVFORGE_OUT/phase1/smoketest/deadend_gen \
  --output_folder $NAVFORGE_OUT/phase1/smoketest/deadend_usd -f usdc -r 1024
USD=$NAVFORGE_OUT/phase1/smoketest/deadend_usd/export_scene.blend/export_scene.usdc
cd $REPO
python code/pipeline/extract_scene_geometry.py $USD $NAVFORGE_OUT/geom_P1deadend.csv P1deadend   # 验 footprint 房屋量级(非 1e23)
python code/pipeline/extract_walls.py     $USD P1deadend
python code/pipeline/extract_furniture.py P1deadend
```

**(3) 结构区域 json(选项A;infinigen env,需 shapely)**
```bash
python - <<PY
import sys,json; sys.path.insert(0,"$REPO/code/tools")
import phase1_floorplans as FP, phase1_structure_qc as Q
fp=FP.plan("deadend",42,"mid"); G,_=Q.build_graph_from_floorplan(fp)
leaves=[n for n,d in G.degree() if d==1]
json.dump([{"name":rn,"bbox_xy":list(rv["shape"].bounds)} for rn,rv in fp["rooms"].items() if rn in leaves],
          open("$NAVFORGE_OUT/regions_P1deadend.json","w"))
PY
```

**(4) UE 建 level(spear-env,后台+marker+pkill;见 §5)** — ≈ 4–10 min
```bash
conda activate spear-env
RUN=$SPEAR/tools/run_editor_script.py
# dup(marker: DUP DONE)
python $RUN --script $REPO/code/pipeline/dup_template.py --unreal-engine-dir $UE_DIR --launch-mode full --render-offscreen --level $LEVEL --dest $DEST
# build_level(marker: BUILD LEVEL DONE) ⚠ --lightlm 1200(别用 2600,会过曝)
python $RUN --script $REPO/code/pipeline/build_level_infinigen.py --unreal-engine-dir $UE_DIR --launch-mode full --render-offscreen --map $LEVEL --usd $USD --level $LEVEL --dest $DEST --walls $NAVFORGE_OUT/wall_boxes_P1deadend.csv --furniture $NAVFORGE_OUT/furniture_obst_P1deadend.csv --lightlm 1200
```

**(5) branch 采样(spear-env)** — ≈ 10–20 min
```bash
cd $REPO/code/sim
python build_branches.py --tag P1deadend --dps 12 --wpmode euclid --structural-regions $NAVFORGE_OUT/regions_P1deadend.json
# marker: BUILD BRANCHES DONE。结果 $NAVFORGE_OUT/branches/branches_P1deadend.parquet
# 验收:口袋(closet/bedroom)决策点应产生 dead_end 分支(结构性失败);随机决策点大多不产生
```

### 4.B occlusion 旋钮(tag=P1occ)
- (1)(2)(4) 同上,把 `deadend_mid`→`occlusion_mid`、tag→`P1occ`。**不需要**(3)结构区域。
- (5) 换成可见性检测(spear-env,level 已建好):
```bash
cd $REPO/code/sim
python occlusion_visibility.py --tag P1occ    # 出 $NAVFORGE_OUT/phase1/qc/P1occ_occ_compare.png
# 结果:可达卧室目标里 ~90% 渲染视图中被遮挡(可达但不可见)= occlusion 失败信号;
#       对照图:同一目标 远(挡)vs 近(露)
```

### 4.C 纯离线自检(无需 UE / 生成,快)
```bash
python $REPO/code/tools/phase1_structure_qc.py --selftest        # 四判据合成标定,应 ALL PASS(base env)
conda run -n infinigen python $REPO/code/tools/phase1_structure_qc.py --validate-floorplans   # 45 户型验证
python $REPO/code/tools/phase1_metrics.py --regress              # Phase 0 场景工程指标(需现成 geom/nav_points)
```

---

## 5. Phase 1 复现必守坑(都是别处踩过的血泪)
1. **UE 后台跑法**:`setsid nohup python ... >log 2>&1 </dev/null &`;轮询日志里的完成 marker(`DUP DONE`/`BUILD LEVEL DONE`/`BUILD BRANCHES DONE`/`OCC_VISIBILITY_DONE`);然后 `pkill -9 -f SpearSim.uproject; pkill -9 -f UnrealEditor`(headless 退出会 hang)。判存活看日志/CPU 增长,别信退出码。**别用带末尾 pkill 的嵌套 wrapper——会误杀正在跑的 UE**(用直接后台跑单进程)。后台任务报 "failed exit 1" 多是末尾 pkill 返回非零的**假警**,以 marker/`*_EXIT=0` 为准。**level 槽 `/Game/Maps/InfinigenM1` 全局唯一,一次一个场景**(建新场景=替换)。
2. **渲染过曝**:`get_observation` 返回**未做亮度归一的 raw tonemapped RGB**;`--lightlm 2600` 会过曝(用 **1200**)。可视化前对 RGB 做亮度归一(见 `occlusion_visibility.py::darken`,按 90 分位亮度归一)。检测本身(depth 判据)不受曝光影响。
3. **相机真实 FOV ≠ 90°**:由 `align_camera_with_viewport` 按视口宽高比调——视口 90°/4:3 → 方形 capture **73.7°**(焦距 f=341,非 90° 的 256)。把 3D 目标投影到屏幕像素**必须查真实 FOV**(见 `_real_focal`,须在 `begin_frame/end_frame` 内查 `rendering_service.get_current_viewport_desc()`),别假设 90°。
4. **Route B 能力边界**:`Solver.floor_plan` 只控**房间形状 + 门位置 + 连通性(拓扑)**;**不控门宽(全局常量 `constants.door_width`)、不控家具**。→ narrow(门宽)造不出已弃;occlusion 靠家具随机 + 多 seed(best-effort)。
5. **房名**:`<合法语义>_0/<编号>`(如 `living-room_0/0`、`closet_0/1`);**level 段必须=0**,否则 `KeyError:'<type>_1/0'`(被当上层楼跨层 solidify 崩)。合法语义前缀:`kitchen bedroom living-room closet hallway bathroom garage balcony dining-room utility staircase-room`。
6. **坐标帧**:UE 世界 = cm;`get_semantic_objects` 中心 = external m(含 `UE_Y=−USD_Y` 翻转);branch `dp_pos`/`waypoint` = SPEAR external m,俯视映射 **fx=x, fy=−z**;户型 dict = Infinigen 米(内墙多边形,比真实可走房子小 ~0.3–0.6m 墙厚)。叠图用 `geom_<tag>.csv`(UE cm /100)的实际外轮廓,别用户型 dict 内墙多边形。
7. **RPC 超时**:重场景首帧捕获可能超 60s RPC 超时(`rpc::timeout`);`ue_bridge._capture` 已加 3 次重试,`build_branches`/`occlusion_visibility` 逐单元 try/except 容错。
8. **env 分工**:生成/户型验证(shapely)在 **infinigen env**;UE 采样/occlusion 在 **spear-env**;结构裁判判 Phase 0 在 base 即可。`退出时 BufferError(shared_memory __del__)` 是良性清理警告,看 `*_EXIT=0` 为准。

---

## 6. 当前验证到的程度(复现应能达到)
- **Phase 0**(平台层 + blindspot 假设):收官(README §1、`logs/research_log_2026-W29.md`)。
- **Phase 1**:{deadend, occlusion} 两旋钮 **"生成→按各自失败信号验收→可产可训样本"闭环坐实**(deadend=口袋决策点产生撞墙 stall;occlusion=~90% 可达目标渲染视图不可见)。narrow 弃、hub/shortcut 延 Phase 2。
- 权威文档:`logs/PHASE1_REPORT.md`(收官报告)、`logs/PHASE1_KNOB_SIGNALS.md`(旋钮失败信号规格)、`logs/PHASE1_WORKFLOW.md`(执行蓝本)、`logs/phase1_log_2026-W30.md`(EXP-003~022 全程,含 Phase 1 逐步记录)。

---
*本文与实测冲突时先指出冲突再回写。硬编码路径是主要复现障碍——新机器务必先 grep 替换。*
