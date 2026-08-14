## mac 卡 39 · 回执

### ① 收紧后的 conformance
- intervene_api --selftest = 11/11 ｜ THOR conformance = 11/11
- 有没有哪一项掉了 = 无

### ② 可 spawn 类别
- 跑完 75/75 个场景（失败的：无）
- 每场景类别数：中位 32 ｜ 最小 21 ｜ 最大 42
- **跨场景都存在的类别** = AlarmClock / Apple / BaseballBat / BasketBall / Bottle / Bowl / Floor / GarbageCan / HousePlant / Laptop / Mug / Painting / Pillow / RemoteControl / SprayBottle / Television / Vase
- **12 类标准目标各出现在多少场景** = AlarmClock 75、Apple 75、BaseballBat 75、BasketBall 75、Bowl 75、GarbageCan 75、HousePlant 75、Laptop 75、Mug 75、SprayBottle 75、Television 75、Vase 75

### ③ 语料库
- 入库 75 ｜ verify = PASS ｜ house_id 是语料库哈希 = 是

### ④ 渲染 ★★
- 场景 75 ｜ episode seed 80 ｜ n_train=1100 ｜ n_val=222
- **gt_index_hist = {0:342, 1:315, 2:356, 3:309}**
- **top_goal_share = 0.1073（≤0.35）** ｜ goal_balance_ok=1
- disjoint=1 ｜ n_val_houses=15 ｜ contradictions=[]
- check_navdataset = 11/11

### 挡住下一步的问题（只写这类）
- Infinigen 已安装环境缺 `gin`，且 Blender 5.1.2 与仓库要求的 bpy 4.2.0 不一致，最小生成未开始。
- UE5.5.4 editor 可加载 InfinigenM1 并连通 SPEAR RPC，但 editor-idle 固定剩 12 个导航 build task；已有 standalone 包又未 cook M1，`ue_bridge` 端到端自检尚未通过。
