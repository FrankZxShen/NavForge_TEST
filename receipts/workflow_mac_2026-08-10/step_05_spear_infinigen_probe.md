# Step 05 · 0.3b SPEAR + Infinigen 本机探测

- 时间：2026-08-10（Asia/Singapore）
- 状态：**PARTIAL / BLOCKED**
- 范围：验证 SPEAR 平台本身、M1 地图桥接前置资产，以及 Infinigen 本地生成环境。

## 已通过部分

1. `navforge-spear-mac` 能从本地 sibling 仓库导入 `spear`。
2. 运行 SPEAR 官方 getting-started 示例成功：
   - packaged macOS app 启动；
   - RPC 建连；
   - 生成 `BP_Axes`；
   - scale 读写从 `1` 到 `4`；
   - 异步位置读取为 `{-10, 280, 50}`；
   - 日志正常结束于 `Done.`，退出码 `0`。
3. `sagenav-mac python -m tools.stage_a.ue_scene_health --selftest`：**9 PASS / 0 FAIL**。
4. 仓库外的 SPEAR 源工程含 `Content/Maps/InfinigenM1.umap`。

## 阻塞证据

1. 当前可运行的 packaged app 未 cook `InfinigenM1`，只包含默认地图。
2. 直接启动开发二进制加载源地图失败：本机没有预期的完整 UE 5.5 安装
   `/Users/Shared/Epic Games/UE_5.5`；补入 packaged dylib 路径后仍因缺少
   `ChaosVehiclesPlugin` 等 Engine 插件退出。
3. 工作区中没有 `nav_points_M1_dense.csv` 或 `nav_points_M1.csv`；只有
   `NavForge_TEST/results-macos/geom_M1.csv` 及 walls/furniture 几何 CSV。
4. `code/sim/user_config_editor.yaml` 仍指向 Ubuntu 的 UnrealEditor、uproject 和地图路径，不能直接用于本机。
5. `navforge-infinigen-mac` 可导入 `infinigen`，但 `import bpy` 报
   `ModuleNotFoundError`；本地 Infinigen 目录内也未发现 `Blender.app` 或独立
   `blender` 可执行文件。
6. 仓库当前没有 `tools.stage_a.intervene_spear` 实现；在 M1 场景不能启动、导航点缺失的前提下，无法诚实运行真实后端 10 项 conformance。

## 判定

- **SPEAR 平台核心：PASS**。
- **SPEAR + M1 场景桥接：BLOCKED**。
- **Infinigen 本机生成链路：BLOCKED**（缺 Blender Python 运行时）。
- **SPEAR 真实后端 conformance：NOT RUN**，不得记为失败或伪造通过。

按 `WORKFLOW_MAC.md` 的时间纪律，本轮到此停止继续排查 0.3b。修复前置条件是：

1. 将 `InfinigenM1` cook 进可运行的 macOS SPEAR app，或安装完整且匹配的 UE 5.5；
2. 生成/恢复 M1 导航点 CSV；
3. 提供带 `bpy` 的 Blender/Infinigen 运行时；
4. 随后实现 `intervene_spear.py` 并重新执行同一套 10 项契约。

机器可读结果见 `spear_infinigen_status.json`。
