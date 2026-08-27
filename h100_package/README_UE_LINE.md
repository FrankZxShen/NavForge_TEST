# UE 线在 H100 上跑 · 差异说明（2026-08-27 加）

本包在原「训练/评测」栈之上，**并入了 mac 侧的全部研究代码**，
目的是让评测 → 归因 → 生成 → 渲染 → 训练 → 评测在一台机器上闭环。

## 目录变化

```
navforge-pipeline/
├── bin/ lib/ configs/ docs/ env/ patches/   原样未动
├── tools/stage_a/    110 个 py   ← 原 15 个 + mac 侧 105 个（4 个 A100 独有的已保留）
├── tools/*.py          6 个 py   ← mac 侧 tools 根目录
├── sim/               18 个文件  ← ★ 新增。**必须与 tools/ 同级**
├── pipeline/          14 个 py   ← ★ 新增。Infinigen USD → UE 关卡
└── scene_configs/     42 个文件  ← ★ 新增。10 个 TAG 的 wall_boxes/furniture_obst/doorways
```

⚠ **`sim/` 的位置不能改。** `intervene_spear.py` 用的是
`from sim.ue_bridge import SimEnv`，所以运行时的 cwd 必须是 `navforge-pipeline/`，
`tools/` 和 `sim/` 都在它下面。

## 跑之前必须改的两处

### ① SPEAR 的 user config 是 **mac 路径**

`sim/user_config_editor_mac.yaml` 指向 `/Users/Shared/Epic Games/UE_5.5/...`，
**H100 用不了**。同目录的 `sim/user_config_editor.yaml` 是 Linux 版，
但里面写的是 A100 的路径：

```yaml
EDITOR_EXECUTABLE: "/workdir/szx/UE5.5.4/Engine/Binaries/Linux/UnrealEditor"
```

按 H100 的实际路径改。另外 mac 版里有一条**解掉 idle 闸门的关键设置**，
Linux 版若缺要补上：

```yaml
SP_SERVICES:
  WORLD_REGISTRY_SERVICE:
    OVERRIDE_GAME_PAUSED: False
    GAME_PAUSED: False
```

⚠ 这一条是 2026-08-25 才查出来的：不设它，`get_game()` 会卡在
`num_remaining_build_tasks = 12` 永不 idle（曾卡了两周）。

### ② agent 半径必须是 **10 cm**

`SpearSim/Config/DefaultEngine.ini` 的 `SupportedAgents`：

```
AgentRadius=10.000000     ← 与 habitat-sim 默认一致（SAGE 用的就是它）
```

⚠ **别改成别的值。** 关卡里序列化的 `RecastNavMesh` 是按 10 建并保存的，
改了会让它注册失败（`NavData RegistrationFailed_AgentNotValid`），
navmesh 直接建不出来。同文件里 `[RecastNavMesh] AgentRadius=34` 是被覆盖的，不用管。

## 环境

UE 线的 python 需要 `spear` + `spear_ext`。**`spear_ext` 是编译产物，平台绑定**，
H100 上必须是 Linux 构建的那份，不能从 mac 拷。

## 自检（在 `navforge-pipeline/` 下跑）

```bash
python -m tools.stage_a.intervene_api      --selftest     # 期望 PASS
python -m tools.stage_a.sage_decisions     --selftest     # 期望 29/29
python -m tools.stage_a.decision_attribution --selftest   # 期望 17/17
python -m tools.stage_a.thor_efficiency    --selftest     # 期望 6/6

# UE 真机（要 SPEAR 环境）
python -m tools.stage_a.intervene_api --backend spear --scene M1 --conformance   # 期望 11/11
```

## 已知未决

- **原生对象 move 不支持**：`apply_spec` 移动已存在的 Infinigen 物体时会
  **响亮抛错**（缺 CSV 对象 → live actor 的映射）。配对干预这条路目前是断的。
- **RPC 累积**：同一进程连开第三个 SPEAR 实例会初始化失败。批量跑请**一场景一进程**。
- **场景只有 1 栋**：`scene_configs/` 里 10 个 TAG 只有 wall_boxes/furniture_obst，
  **缺 `geom_*.csv`**。没有它建不出栅格，UE 线实际可用的只有 InfinigenM1。
