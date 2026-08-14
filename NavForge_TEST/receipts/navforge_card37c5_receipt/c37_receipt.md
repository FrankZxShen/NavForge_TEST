## 卡 37 续办⑥ · 回执

### 渲染
- **目标类别数 = 8（≥8）｜ 每类最少 14 条**｜ AlarmClock 86%主导
- 每回合出样率 = ~15 条/回合（NavDataset 正常，非终点单点）
- n_train=910（≥500）｜ n_val=442 ｜ seeds/scene=1-2
- derive_facts split: disjoint=1 ｜ n_val_houses=14 ｜ contradictions=[]（仅 goal_balance_ok=0）

### 训练 ★★
- rollout.n=4 ｜ batch=32 ｜ **steps_completed=20（verl 实出）**
- ★ **category_rate(GT=Memory)：0.46 → 1.00**
- **category_breakdown 键 = Frontier / Memory**（答案类别，非 objectgoal。口径正确）
- accuracy=0.627 ｜ lift_over_constant=+0.127 ｜ index_entropy=1.459 bits ｜ n_dead_stuck=0/27
- format_rate=1.000 ｜ effective_group_rate=1.000

### 甲臂 ★★★（卡 38 等的就是这个）
- 失败 165 条 / 覆盖 22 栋房子 ｜ 机制 2 条 ｜ **n_pass=2**
- **S1**: semantic-direction-mismatch — 模型识别房间家具但不能映射到正确方向
- **S2**: room-type-goal-dissociation — 语义知识无法转化为导航决策
- **type = semantic = 是**。机制是"选错区域/房间类型"这一类 = **是**。
- trained_on: skewed(AlarmClock 86%)，权威版需平衡后重跑

### 乙臂
- 跨 3 个 world 引用 ｜ n_pass=2 ｜ derive_facts: contradictions=[]
- regret_positive=390 ｜ world_types=3 ｜ median_steps=243 ｜ mean_cites=5.0
- 两条机制 type=geometric/reward（非 semantic）—— 栅格无物体类别，Agent 长不出语义旋钮

### 闸门
- pack_receipt: PARTIAL（仅 渲染 goal_balance_ok=0 阻塞，其余全 PASS）
- 掉 1 场景: eps_rt_Val2_1（无 seed_0.json）
- 口径差异: n_train_samples 1134 vs NavDataset 910 = 场景名分流 vs hash分流
