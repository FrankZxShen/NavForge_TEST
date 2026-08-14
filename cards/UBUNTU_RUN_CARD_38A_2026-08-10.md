# Ubuntu 执行卡 · 第三十八张 A · 冒烟 · 2026-08-10

> **一天之内给出八个是/否。不要修、不要优化、不要放量 —— 只回答"还能不能用"。**
> 这八条决定整个项目的场景基座：**通了就全线搬到 UE/Infinigen；关键项不通就留在 RoboTHOR。**
> **卡 38B 可以同时开跑**（后台生成，零风险，不依赖本卡结论）。

## 为什么突然回 UE

PI 指出 THOR 和 Infinigen 的**纹理域差**，并提议：既然干预都是物体级的，
不如**直接在 Infinigen 场景里用 SPEAR 干预物体，然后就在 UE 上训**——单基座，没有域差。

我核了 W26/W29 的日志，这条路比我上一轮说的活得多：

```
UE5.5.4 + SPEAR main，H100 无头                  ✅ 跑通（EXP-2026W26-005）
ue_bridge.py 12 方法 SimEnv 契约                 ✅ 验收 ALL PASS 8/8（W29）
Infinigen USD → UE 几何导入                       ✅ 打通（005c）
Infinigen 几何上 Recast navmesh                  ✅ M1/Multi NAVIGABLE 1500/1500
find_paths 测地真值 / A* / 具身 rollout           ✅ M1 3/3、Multi 8/8、Trap1 6/6
RGB + depth(m) + semantic 三 pass                ✅ 512×512、semantic registry 210 obj
```

**而且最关键的一点：Agent 出的 S2 spec 要"多房型 + 各房型特征家具"，
RoboTHOR 的 60 栋固定公寓做不到，Infinigen 的参数化户型生成是原生能力。**

**但最后一次验证是 7 月底。** 所以先冒烟，别直接投。

```bash
conda activate spear-env            # 不是 szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export NAVFORGE_OUT=<W26/W29 那批 out 目录，geom_M1.csv 所在处>
export SPEAR_USER_CONFIG=<…/lane_b_validate/user_config_editor.yaml>
export QT_QPA_PLATFORM=offscreen    # W26 记过：无头机 cv2.imshow 会 core dump
```

⚠ **W26 记过的并发坑**：`timeout` 杀 python 会留 **SpearSim 孤儿进程**，
下次 PID 不匹配。**每一步开始前先按 PID 清一次孤儿。**

---

# 八条冒烟（**按顺序做，前面挂了后面不用做**）

## S1 · SpearSim 还能不能起（**30 分钟**）

```bash
cd $NAVFORGE_REPO && python code/sim/ue_bridge.py --tag M1 2>&1 | tee $NAVFORGE_WORK/c38a_s1.log
```

- **过**：打印出 `[SimEnv] scene=M1 navpool=… floor_height=…`
- **不过**：**立刻停，把完整报错贴回来。** 大概率是 UE 版本 / VK_ICD / 授权路径。
  别花超过 1 小时修。

## S2 · 12 方法契约自测（**当初 8/8**）

同一条命令的后半段会打 `SELF-TEST`。抄下这 9 项各自的 PASS/FAIL：

```
geodesic_finite_on_path / geodesic_inf_when_blocked / snap_on_navmesh
rgb_nonzero / depth_metric / semantic_multi_id / semantic_registry
step_toward_moves / sample_target_object
```

- **过**：≥8/9
- **降级了**：报哪几项掉了，**别修**，先往下走 S3。

## S3 · ★★★ FOV 能不能设到 120（**决定性，不过就停**）

**我查出了根因，你们不用再找**：`ue_bridge.py:75`

```python
self._hfov = float(cfg.get("hfov_deg", 90.0))    # ← 赋了值，然后全文件再没用过
```

**`_hfov` 是个死参数。** 相机 FOV 实际来自 `_spawn_camera()` 里的
`rendering_service.align_camera_with_viewport(...)`，跟着 viewport 走
—— 这就是 EXP-022 实测 **73.7° ≠ 90°** 的原因，不是玄学。

**要做的**：在 `_spawn_camera()` 里 `align_camera_with_viewport(...)` **之后**，
对三个 `USpSceneCaptureComponent2D`（`final_tone_curve_hdr_` / `sp_depth_meters_` /
`sp_object_ids_uint8_`）显式设 FOV，然后**读回来验证**：

```python
for c in comps:
    c.set_editor_property("FOVAngle", 120.0)      # 或 us.set_object_properties(...)
    print("FOVAngle readback =", c.get_editor_property("FOVAngle"))
```

⚠ `align_camera_with_viewport` 很可能会**覆盖** FOV，所以**必须设在它之后**，
并且**必须读回来**——写进去不等于生效，这个坑 THOR 那边我们踩过一次。

- **过**：读回 **120.0**，且渲出来的图视野明显变宽
- **不过**：**停。** SAGE 的三视角要平铺 360° 就必须 FOV=120（`120×3=360`）；
  设不到就意味着 UE 这条线出不了合规的 CG-DATA。**把你们试过的设法列出来发回。**

## S4 · ±120° 三视角

`get_multiview_observations` 本来就是参数化的（`ue_bridge.py:468`）：

```python
env.get_multiview_observations(pos, base_angle, n_views=3, view_angle_deg=120.0)
```

它给的是 `base+0°, base+120°, base+240°`。**240° ≡ −120°，集合是对的**，
但**文件命名必须照 SAGE 的反直觉约定**（`process_HM3D_data.py:729-731` 逐字）：

```python
ROTATIONS = [(0, ""), (-120, "_120"), (120, "_-120")]
```

- **过**：三张图非全黑、互不相同（报 pairwise 像素差均值）
- 顺手报：`EYE = 1.35` m（`ue_bridge.py:24`），而 **SAGE 用 `sensor_height=1.5`**
  —— 一行改掉即可，但**要在回执里确认改没改**

## S5 · ★★★ SPEAR 能不能 spawn 物体（**决定单基座成不成立**）

**好消息：这条已经有现成实现了。** `ue_bridge.py:104 _spawn_blockers()` 干的就是这件事：

```python
mesh  = us.load_object(uclass="UStaticMesh", name="/Engine/BasicShapes/Cube.Cube")
actor = us.spawn_actor(uclass="AStaticMeshActor", location=..., rotation=...,
                       spawn_parameters={"SpawnCollisionHandlingOverride": "AlwaysSpawn"})
smc.SetStaticMesh(NewMesh=mesh); smc.SetCollisionEnabled(NewType="QueryAndPhysics")
smc.SetCollisionProfileName(InCollisionProfileName="BlockAll")
spac.SetCanEverAffectNavigation(ActorComponent=smc, bCanEverAffectNavigation=True)
```

**要验的是把它从"灰盒子"升级成"真物体"：**

```python
# ① 换成场景里真实存在的 Infinigen StaticMesh 资产路径（不是 BasicShapes/Cube）
#    先列出来看有哪些可用：
actors = us.find_actors()                      # 或 get_all_actors / find_actors_as_dict
# ② 复制一个已有家具 actor 的 StaticMesh，spawn 到别的位置
# ③ 再验移动和删除：
actor.K2_SetActorLocation(NewLocation={...})
us.destroy_actor(actor=actor)                  # 名字若不同，从 unreal_service 里找对应方法
```

- **过**：spawn / move / destroy 三个动作都成功，且**新物体在 RGB 里看得见**
- **不过**：**单基座方案不成立，回 RoboTHOR 内环**，UE 只做 OOD 臂。别硬修。

## S6 · 干预后 navmesh 对不对

**注意现有代码的顺序（这是个好消息）**：`__init__` 里是

```
_spawn_blockers(...)   ←  先放物体
_build_navmesh()       ←  再建 navmesh，Recast 直接把它当障碍碾进去
```

**所以我们根本不需要"动态重建"** —— 干预在建 navmesh 之前做就行。

**要验的**：spawn 一个挡在通路上的物体，`geodesic_distance(a,b)` 应当**变长或变 inf**。

```python
d0 = SimEnv("M1").geodesic_distance(a, b)                          # 不放
d1 = SimEnv("M1", cfg={"blockers":[{...挡在路上...}]}).geodesic_distance(a, b)
assert d1 > d0 or not math.isfinite(d1)
```

- **过**：`d1 > d0`（报两个数）
- **不过**：说明 `SetCanEverAffectNavigation` 没起效，报出来

## S7 · ★★ 新物体进不进语义表

**我已经查到这是个真缺口**：`get_semantic_objects()`（`ue_bridge.py:480`）
**读的是磁盘上的 `geom_<scene>.csv`**，不是活场景 —— 所以 **spawn 的物体一定不在里面**。

```python
reg = {}
gp = os.path.join(self._out, f"geom_{self.scene_id}.csv")   # ← 静态文件
```

**这不难，但必须确认修法可行**：我们 spawn 的时候**自己知道类别和位置**，
所以直接往 registry 里追加即可（**比从场景反查更可靠**）：

```python
env._sem_registry[new_id] = {"category": "toilet", "name": "spawned_toilet_0",
                             "center": [x, y, z], "n_points": None}
```

**同时要验 object-id pass**：新物体在 `sp_object_ids_uint8_` 里有没有独立 id
（可见性判据要用它）。

- **过**：registry 追加可行 **且** 新物体在 semantic 图里有独立 id
- **只有前半过**：可以接受，但**可见性判据要改用 registry+深度投影**，回执里说清楚

## S8 · 成本

```
渲一帧多少秒（跑 20 帧取中位）           → ___ s/frame     （THOR 是 1.72 s）
起一个 SimEnv 多少秒                    → ___ s           （THOR RoboTHOR 是 23 s）
```

反推并报：**50 栋 × 8 seed × ~30 帧 的墙钟成本 = ___ 小时**。

---

# 交付

写 `c38a_smoke.json`，**八条各一个布尔 + 关键数字**：

```json
{"S1_spearsim_starts": true,
 "S2_contract": {"passed": 9, "total": 9, "failed_items": []},
 "S3_fov": {"can_set": true, "readback": 120.0, "tried": ["…"]},
 "S4_multiview": {"ok": true, "n_views": 3, "view_angle_deg": 120,
                  "pairwise_pixel_diff": [0.0, 0.0, 0.0], "eye_height_m": 1.35},
 "S5_object_ops": {"spawn": true, "move": true, "destroy": true,
                   "visible_in_rgb": true, "asset_path_used": "…"},
 "S6_navmesh_after_intervention": {"ok": true, "geodesic_before": 0.0, "geodesic_after": 0.0},
 "S7_semantics": {"registry_appendable": true, "has_object_id_in_seg": true},
 "S8_cost": {"s_per_frame": 0.0, "s_per_env_init": 0.0, "est_hours_50x8": 0.0},
 "verdict": "GO | NO-GO",
 "note": "一句话"}
```

**判据（我来定，你们照填就行）**：

| 结果 | 含义 |
|---|---|
| **S3 且 S5 且 S6 都过** | **GO** —— 单基座立项，卡 39 直接在 UE 上写 |
| **S3 不过** | **NO-GO** —— 出不了合规 CG-DATA，回 RoboTHOR |
| **S5 或 S6 不过** | **NO-GO（内环）** —— 干预做不了，UE 只当 OOD 臂 |
| S7 只过一半 | 可接受，标注即可 |
| S2 降到 <8/9 | 不阻塞，报出来 |

```bash
python -m tools.stage_a.pack_receipt \
  --manifest "$NAVFORGE_REPO/c38a_manifest.txt" --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c38a_blocked.txt" \
  --extra "$NAVFORGE_WORK/c38a_receipt.md" --extra "$NAVFORGE_WORK/c38a_s1.log" \
  --code-dir "$NAVFORGE_REPO/code/tools/stage_a" \
  --out "$NAVFORGE_WORK/navforge_card38a_receipt.tar.gz"
```

## 回执模板（**短**）

```markdown
## 卡 38A · 冒烟回执

| # | 项 | 结果 | 数字 |
|---|---|---|---|
| S1 | SpearSim 起来 | 是/否 | |
| S2 | 12 方法契约 | __/9 | 掉的项：__ |
| S3 | **FOV=120** | 是/否 | readback=__ ｜ 试过：__ |
| S4 | ±120° 三视角 | 是/否 | 两两像素差=__ ｜ eye 改 1.5 没：__ |
| S5 | **spawn/move/destroy** | 是/否 | 用的资产路径=__ |
| S6 | **干预后测地变长** | 是/否 | before=__ after=__ |
| S7 | 语义表可追加 / seg 有 id | 是/否 · 是/否 | |
| S8 | 成本 | | __ s/frame ｜ 50×8 ≈ __ h |

**verdict = GO / NO-GO**，一句话原因：
```

---

# 红线

**本卡不许做的事**：不改 `reference_body.py`；**不放量生成**（那是 38B）；
**不训练**；不为了让某一条过而降低验收（比如 FOV 设不到 120 就报，
**不许改成 90 然后说"三视角覆盖 270° 也行"**——那正是卡 21 那个盲区 bug）；
不提交不推送。

> **八条里任何一条卡住超过 1 小时，停下来写进 `c38a_blocked.txt` 往下走。**
> 这张卡的价值在于**当天给出八个答案**，不在于修好任何一个。
