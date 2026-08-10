# Step 06 · 0.4 主后端选择

- 时间：2026-08-10（Asia/Singapore）
- 状态：**PASS**
- 决策：**THOR 作为 Stage A 主力后端；SPEAR 暂作增量 / OOD 支线。**

## 选择依据

| 候选 | 真实后端契约 | 场景可启动 | 当前判定 |
|---|---:|---:|---|
| THOR | 10/10 PASS | 是 | 主力后端 |
| SPEAR + Infinigen M1 | NOT RUN | 否（M1 未 cook，导航点缺失） | 增量 / OOD 支线，待修复 |

`WORKFLOW_MAC.md` 的选择规则是“谁先达到 10/10 就作为主力”。THOR 已满足规则；
SPEAR 平台核心虽可运行，但不能把默认示例地图的 RPC 成功等同于 M1 干预契约通过。

## THOR 实现边界声明

- 后端使用真实 RoboTHOR player、真实场景对象与传感器帧。
- blocker 对象是真实可碰撞对象；局部 geodesic 适配器还会以对象 footprint 对
  reachable graph 做保守遮罩。因此 `227 -> 154` 是适配器所用可达图的变化，
  **不宣称** Unity/Recast 在运行时完成了动态 navmesh 重建。
- player build 中运行时 prefab 创建不可用，spawn 通过 `SetObjectPoses` 复制场景已有的
  `AlarmClock` 实例；remove 通过 `DisableObject` 实现。这些差异已写入 Step 04 回执，
  没有用 stub 替代或伪造结果。

## 后续入口

主线下一步进入 **A1：准备地图/场景池**。SPEAR 的修复不会阻塞 THOR 主线，但完成后仍需
用同一套 10 项 conformance 重新争取增量/OOD 后端资格。
