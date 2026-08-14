# UE Bridge 接口契约（Q3 锁定）— 2026-06-25

> 目的：在 UE5/SPEAR 上复验 Exp-A 的 E1（blindspot 正交性），**最大化复用** `Exp-A/exp_a/src/` 的分析栈。
> 做法：写 `ue_bridge.py`，提供一个与 `sage_bridge.py:SimEnv` **同名同签名**的类 `SimEnv`，其余代码（`sample_branches / probe_with_rollback / compute_PE / compute_U / compute_VC / analyze / decide`）**零改动**。
> 预测器：暂沿用 `facebook/dinov2-base`（隔离"平台"变量），V-JEPA 留作 C4 ablation。

---

## 1. `SimEnv` 必须实现的方法（下游唯一依赖面）

| 方法 | 返回 | grounded 真值来源 | UE5/SPEAR 映射（待按你装的 SPEAR 版本确认） |
|---|---|---|---|
| `__init__(scene_id, cfg)` | — | 加载场景 + 构建 navmesh | 打开导入的 USD 关卡；`UNavigationSystemV1` build RecastNavMesh |
| `floor_height: float` | 地面高度 | 任一可导航点的 z | 取一个 navigable point 的高度 |
| `pathfinder.get_random_navigable_point()` | `[x,y,z]` | NavMesh | `GetRandomReachablePointInRadius` / `GetRandomPoint` |
| `geodesic_distance(a, b)` → float | 测地距（堵则 inf） | **NavMesh 路径长度（核心真值）** | `FindPathToLocationSynchronously` → 累加路径段长 |
| `get_path_points(a, b)` → list | 路径折点 | NavMesh | 同上，取 `PathPoints` |
| `snap_point(pos)` → `[x,y,z]` | 投到最近可导航点 | NavMesh | `ProjectPointToNavigation` |
| `sample_navigable_point()` | `[x,y,z]`（限当前层） | NavMesh + floor 过滤 | 包一层随机采样 + z 过滤 |
| `sample_navigable_point_near(pos,min,max,tries)` | `[x,y,z]` 或 None | NavMesh + 测地距过滤 | 采样 + `geodesic_distance` 过滤 |
| `step_toward(pos,angle,wpt,step_len)` → `(new_pos,new_angle,reached)` | 沿最短路走一步 | NavMesh 路径 | 取路径前 `step_len` 米的点；朝向由位移算 |
| `get_observation(pos,angle)` → `{rgb,semantic,depth,cam_pose}` | 该位姿渲染 | UE 渲染 | SPEAR 相机：RGB + depth pass + **语义（Custom Depth Stencil / actor tag）** |
| `get_multiview_observations(pos,base_angle,n_views,view_angle_deg)` → list | n 个视角 | UE 渲染 | 循环 `get_observation` |
| `get_agent_state()` / `set_agent_state(s)` | 存/恢复位姿（rollback） | — | 读/写 agent actor transform（teleport） |
| `get_semantic_objects()` → `{obj_id:{category,center,n_points}}` | 物体注册表 | **UE actor 层级（免费）** | 遍历 USD 导入的命名 actor：名→category，bounds→center |
| `sample_target_object(from_pos,rng,min,max,tries)` → `{object_id,category,center,nav_point,geo_dist}` 或 None | 采导航目标 | NavMesh + 注册表 | 复用上面两项即可，逻辑可照搬 |

> **观测约定（与 Habitat 对齐，避免改 compute_*）**：
> - `rgb`：H×W×3 uint8；`depth`：H×W float32（米，相机前向正值）；`semantic`：H×W int32（object_id）；`cam_pose`：4×4。
> - 相机内参由 `hfov + img_w/h` 推（见 `sage_bridge` 第 400–405 行）。**坐标系/朝向约定**：habitat 是 yaw=0 面向 −Z；UE 是左手系 Z-up。`step_toward` 里 `arctan2(-dx,-dz)` 这类约定**必须在 bridge 内部消化掉**，对外保持"角度→朝向"的同一语义，否则 multiview 偏移会错。

## 2. 数据契约（schema 不变 = 分析栈不改）

- `branches_raw.json`（来自 `sample_branches.py`）：`dp_id, branch_id, branch_idx, branch_type∈{target_biased,random_far,frontier}, waypoint[3], dp_pos[3], dp_angle, target{object_id,category,center,nav_point,geo_dist}, geo_dp_to_waypoint`。
- `probe_metadata.json`（来自 `probe_with_rollback.py`）：`geo_start, geo_end, geo_per_step[k], n_steps_taken, end_pos[3], sem_ids_start[], sem_ids_end[], is_dead_end_raw`。
- 落盘 RGB/semantic：`data/expA/rgb/{scene_id}/{branch_id}_{start|end}.npy`、`_sem_{start|end}.npy`。
- 最终 `branches.parquet`（`analyze` 输入）列含：上述 + `PE`（DINOv2 预测残差）、`U`（grounded 效用：goal-progress + coverage − dead-end 罚）、`VC_enc/VC_flow`（视觉变化代理）。

## 3. 相对 Habitat 的差异（实现 `ue_bridge.py` 时要注意）

1. **语义免费**：HM3D 当年要 `_scan_scene_for_objects` 三角化；UE 里直接读命名 actor（Infinigen 工厂名）→ `get_semantic_objects` 大幅简化，无需 depth 反投。
2. **navmesh**：HM3D 自带 `.navmesh`；UE 要**运行时/构建期 build RecastNavMesh**（这是单独要验的点，见下）。
3. **坐标系**：habitat (y-up, 右手) → UE (z-up, 左手)。位姿、朝向、depth 约定全部在 bridge 内转换，**对外签名保持不变**。
4. **场景规模**：单场景 USDC 1.26 GB；多房间 home 更大。→ 数据/渲染**全程留在 Ubuntu**；考虑导航用 LOD/抽面降体积。

## 4. 验收（写完 bridge 后）

- 单元级：`geodesic_distance` 对一条已知通路返回有限值；堵死通路返回 inf；`snap_point` 落在 navmesh 上；`get_observation` 三个 pass 非全零（尤其 semantic）。
- 集成级：在一个多房间 home 上跑 `run_all.py` → 出 `branches.parquet` → `analyze` → 看 r(PE,U|VC) 是否与 HM3D 同号显著（**= M2 里程碑**）。
