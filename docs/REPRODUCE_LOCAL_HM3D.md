# 在 mac 上本地验证 HM3D（Stage A 几何侧全流程）

> 2026-07-28 · 实测可行。本文件回答一个问题：**Stage A 需要多少数据才能在本地跑？**
> 答案：**每个场景一个 `.navmesh` 文件就够了**——不要 GLB、不要渲染器、不要 GPU。

---

## 0. 结论先行

| 能力 | 本地(mac) | 说明 |
|---|---|---|
| 区域分割 / 门洞净宽 / 邻接图（a1'） | ✅ | 纯 numpy/scipy，只用 `pf.is_navigable` |
| `FrontierBody` rollout（a2'） | ✅ | 只用 `pf.is_navigable` + `pf.try_step` |
| oracle 测地距离（评分器 `path_ratio` 分母） | ✅ | `pf.find_path` |
| A 段漏斗确认 / 鲁棒带 / B 段统计 | ✅ | 同上 |
| **渲染类判据（occlusion）** | ❌ | 必须在**部署基座的渲染**里标定（EXP-022 的 FOV=73.7° 教训），属 Stage B |
| UE/SPEAR、Infinigen 放量生成、SAGE 训 π | ❌ | 留在 Ubuntu |

**为什么只要 navmesh 就够**：Stage A 的全部世界交互都走 `PathFinder`，而裸 `habitat_sim.nav.PathFinder()` 加载一个 `.navmesh` 之后就具备全部所需方法——
`is_navigable / try_step / find_path / snap_point / get_random_navigable_point / navigable_area`。
用的是**同一份 Recast navmesh、同一套 API 语义**，所以本地结果与 Ubuntu **科学等价**，不是"近似替代"。

---

## 1. 环境（已装好，无需重做）

按 SAGE README 的 pin（`python=3.9` + `habitat-sim=0.2.5`）。
⚠ habitat-sim **0.2.5 只有 osx-64 构建**（osx-arm64 频道最早才 0.3.2），Apple Silicon 走 Rosetta：

```bash
CONDA_SUBDIR=osx-64 conda create -n sagenav-mac -c conda-forge -c aihabitat \
    python=3.9 habitat-sim=0.2.5 numpy scipy networkx -y
```

实测：`platform.machine() = x86_64`、`habitat_sim.__version__ = 0.2.5`、`PathFinder()` 正常。

**SAGE README 里 mac 不需要的部分**：
- `headless` —— linux-only 的 EGL 包，mac 上没有；**Stage A 不渲染，不需要**。
- `torch / pytorch3d / faiss / open-clip / ultralytics` —— SAGE 感知栈依赖，Stage A 一概不需要。

自检：
```bash
conda run -n sagenav-mac python -c "import habitat_sim; print(habitat_sim.__version__)"
```

---

## 2. 需要你提供的数据（轻量包）

**首选：只要 `.navmesh`。** HM3D 每个场景的 navmesh 通常几百 KB～2 MB，8 个场景 ≈ 10 MB 量级。

放成下面任一布局都能被自动发现（`hm3d_scenes.list_scenes()` 两种都支持）：

```
# 布局 A（平铺，最省事）
$HM3D_ROOT/val_navmesh/
    00800-TEEsavR23oF.basis.navmesh
    00802-wcojb4TFT35.basis.navmesh
    ...

# 布局 B（HM3D 官方结构）
$HM3D_ROOT/val/
    00800-TEEsavR23oF/00800-TEEsavR23oF.basis.navmesh
    ...
```

设环境变量后跑发现：
```bash
export HM3D_ROOT=/path/to/hm3d          # 指到包含 val_navmesh/ 或 val/ 的那一层
export HM3D_SPLIT=val
cd code/tools && conda run -n sagenav-mac python -m stage_a.hm3d_scenes
```
应打印 `habitat_sim: 0.2.5`、`n_scenes: N`、`kinds: ["navmesh"]` 及场景清单。

**次选：`.glb`。** 若某场景没带 navmesh，`load_pathfinder()` 会用 `create_renderer=False` 的
Simulator 打开 GLB 并以默认 Recast 参数现算一份（mac 实测可行）。代价是 GLB 大得多
（每场景几十～几百 MB），且"现算的 navmesh"与 Ubuntu 那份是否逐位一致取决于参数，
**能给 navmesh 就别给 GLB**。

> 建议优先挑 **a2 旧实验用过的那 8 个场景**，这样新旧结果可以直接对照（旧 a2 的
> 570 对起止点、69% 卡停率就来自它们）。

---

## 3. 现在就能跑的（不需要任何数据）

```bash
cd code/tools
conda run -n sagenav-mac python -m stage_a.selftest_body    # FrontierBody 离线自测
conda run -n sagenav-mac python -m stage_a.run_stage_a --selftest   # 原有管线自测
```

`selftest_body` 在 6 个合成户型上验 7 组共 24 项：执行体契约 E1/E2/E3、E2 的运行期强制、
部分图 ≠ 全图、会规划、decoy 效应、决策可诊断、以及 **EXP-023 的合成世界复现**。
2026-07-28 实跑 **24 PASS / 0 FAIL**。

---

## 4. 数据到位后的第一条命令

```bash
export HM3D_ROOT=/path/to/hm3d
cd code/tools
conda run -n sagenav-mac python -m stage_a.hm3d_scenes            # ① 确认场景被发现
conda run -n sagenav-mac python -m stage_a.run_stage_a --stage a1 # ② 结构侧（区域图/门洞/漏斗）
# ③ a2' 需先把 calibrate.py 的因变量从二值 stalled 改成连续量（尚未做，见 §5）
```

---

## 5. 尚未完成的接线（诚实记账）

- `calibrate.py` 的 B 段仍以二值 `stalled` 为因变量、仍 `import BlindGreedyBody`。
  需改成 `FrontierBody` + 连续量（`path_ratio` / `backtrack_rate` / `wasted_steps`），
  统计骨架（AUC / Mann-Whitney / held-out / **阴性对照**）不用重写，改秩相关即可。
- a1' 的判据靶子要从 `deadend_topo`（旋钮已舍弃）换成 **decoy 的几何判据**
  （`geodesic/euclid ≥ τ`），τ 走 20 组阈值鲁棒带。
- **判读标准见 `logs/PHASE1_KNOB_SIGNALS.md` v2 §4**：重点是 `path_ratio` 必须随结构变化、
  且**不再随起止点路程长短混杂**（旧 a2 的 60 步预算 × 8.8 m 测地距离混杂必须消失）。

---
*关联：`logs/idea.md` v7 §1.5/§9.2、`logs/PHASE1_KNOB_SIGNALS.md` v2、`logs/STAGE_A_AUDIT.md` §8、`logs/research_log_2026-W31.md`。*
