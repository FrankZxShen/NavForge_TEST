# 卡 39 · Step 02 · 75 场景可 spawn 类别统计

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 输出：`$WORK/spawnable_categories.json`
- 完成：**75/75**
- 失败场景：无
- 每场景类别数：中位 **32** ｜ 最小 **21** ｜ 最大 **42**

## 跨 75 个场景都存在的类别

共 17 类：

`AlarmClock / Apple / BaseballBat / BasketBall / Bottle / Bowl / Floor /
GarbageCan / HousePlant / Laptop / Mug / Painting / Pillow / RemoteControl /
SprayBottle / Television / Vase`

其中结构类 `Floor` 不作为物体干预候选；实际使用仍须服从后端复制对象的物理约束。

## 12 类 RoboTHOR 标准目标覆盖率

| 类别 | 出现场景数 |
|---|---:|
| AlarmClock | 75/75 |
| Apple | 75/75 |
| BaseballBat | 75/75 |
| BasketBall | 75/75 |
| Bowl | 75/75 |
| GarbageCan | 75/75 |
| HousePlant | 75/75 |
| Laptop | 75/75 |
| Mug | 75/75 |
| SprayBottle | 75/75 |
| Television | 75/75 |
| Vase | 75/75 |

## 执行纪律

- 使用一个 `ThorBackend` 实例逐场 `load()`，没有并发创建 75 个 Controller。
- 单场异常捕获逻辑已启用；本次没有触发。
- 统计来自实时 `list_objects()`，未从旧回执或静态清单推断。
