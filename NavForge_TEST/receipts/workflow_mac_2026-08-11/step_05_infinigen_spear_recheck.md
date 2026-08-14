# 卡 39 · Step 05 · Infinigen + SPEAR 本机最小复测

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PARTIAL / BLOCKED**
- 范围：只使用本机已有 UE、Blender、conda 环境和资产；未联网、未安装依赖、未改 sibling 仓库源码。

## Infinigen 生成

- 本机 Blender：**5.1.2**（arm64）；仓库 `pyproject.toml` 固定要求 `bpy==4.2.0`。
- Blender headless 加载仓库路径后，`import bpy, infinigen`：**PASS**。
- 真正执行最小 `generate_indoors`（`singleroom + no_objects + fast_solve`）：**FAIL**，启动阶段即报
  `ModuleNotFoundError: No module named 'gin'`，没有生成场景。
- `navforge-infinigen-mac` 环境可导入 `infinigen 1.19.1`，但 `gin`、`bpy` 均缺失。

结论：源码能被现有 Blender 载入，但已安装环境不是仓库声明的完整 4.2 运行时；在不新增依赖的
约束下，**Infinigen 场景生成仍被阻塞**。

## UE5.5.4 + SPEAR + InfinigenM1

### 编辑器模式

- 引擎：**UE 5.5.4-40574608，arm64，Apple M4 Pro**。
- 源工程地图 `/Game/Maps/InfinigenM1`：成功加载；日志记录加载 **216** 个 mesh。
- SPEAR 插件：成功挂载；Python client：成功建立 RPC。
- 阻塞点：SPEAR `get_game()` 的 editor-idle 闸门持续报告
  `num_remaining_build_tasks = 12`，其他异步加载、资产、shader、streaming 指标均为 0；数值不再下降。
  因而桥接自检尚未进入 navmesh/sample/observation 阶段，人工结束等待。

复现配置：`user_config_editor_mac.yaml`。

### Standalone Development 模式

- 现有 arm64 app 可启动，确认同为 **UE 5.5.4**，SPEAR RPC server 正常初始化。
- 但 app 的 `SpearSim-Mac.pak` **没有 cook `InfinigenM1`**；进入地图时报
  `Failed to load package '/Game/Maps/InfinigenM1'` 后退出。

复现配置：`user_config_game_mac.yaml`。

## 判定

本机链路比旧回执更进一步：**UE5.5.4 + M1 源地图 + SPEAR RPC 已真实连通**，不是拿示例地图
替代；但端到端 `ue_bridge` 自检尚未通过。下一步需二选一：修 editor-idle 对永久导航任务的判定，
或重新 cook 含 `InfinigenM1` 的 standalone app；Infinigen 生成还需补齐匹配 Blender 4.2 的依赖环境。
