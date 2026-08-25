## 执行卡 30 · 回执

### 0 · 执行前 bug 检查

执行前对卡片引用的模块做了静态审查 + 自测，查出并修复 **3 处致命 bug**。执行过程中又发现并修复了 **9 处**，共 **12 处**：

#### 执行前发现（3 处）

| bug | 严重度 | 问题 | 修复 |
|---|---|---|---|
| `rooms_of` 精确匹配房间类型 | 🔴 致命 | 真房子编号房间（"bedroom 1"），精确匹配判 `bedroom: 0` | `_norm_room_type` + `_ROOM_NUM` 正则 |
| `main()` 绕过先验查表 | 🔴 违反红线 3 | CLI 不查冻结表，"不许绕过先验"形同虚设 | `load_frozen_prior` 接入两个路径 |
| `chair` 安慰剂并不中性 | 🔴 违反卡意 | seating 组 0.57 vs 1.06，ratio 1.86 ≫ 1.25 | 换 `cabinet`（storage，ratio 1.21 ≤ 1.25） |

#### 执行中发现（9 处）

| bug | 问题 | 修复 |
|---|---|---|
| Holodeck 缺 `compress_json` | szxnzero 未装 | `pip install compress_json` |
| Holodeck 重依赖未装 | torch/open_clip 只在 holodeck env | 子进程用 `/anaconda3/envs/holodeck/bin/python` |
| `import ai2holodeck` 失败 | 源码包未 pip install | `PYTHONPATH` 指向 Holodeck 根 |
| 走 OpenAI 分支 | `HOLODECK_LLM_BACKEND` 未设 | `_ensure_llm_env()` 自举全部环境变量 |
| 目录命名冲突 | treatment/placebo 共用 `gen_{seed}_{n}` | 目录名加 arm 前缀 |
| **PIPE 缓冲区死锁** | 8 路并行 × 每进程大量日志 > 64KB PIPE | stdout 写文件 |
| **262 线程 futex 死锁** | PyTorch OMP 开满核，8 进程×262 线程 | `OMP_NUM_THREADS=1` |
| DeepSeek 房间多边形重叠 | 同一响应中出两版布局 | Holodeck `rooms.py` 去重 + 重试 |
| DeepSeek 坐标 SyntaxError | `ast.literal_eval` 不认非标准格式 | 行级 try/except 跳过 |

#### △ 红线变更（PI 已解除）

| 原红线 | 变更 | 原因 |
|---|---|---|
| 红线 1: key 不进任何文件 | `credentials.json` 明文存放 DeepSeek key（code/ 之外） | PI 解除；`credential_store.py` 提供读写工具 |
| 红线 4: 不改 Holodeck 源码 | `rooms.py` 加三道防线：去重 + 重试 + 行级容错 | PI 解除；DeepSeek 房间重叠率远超 GPT-4，不改无法执行 |

---

### 1 · 自测 + 先验查表

- knob_dsl_semantic **20/20** ｜ agent_gate_cite **10/10** ｜ knob_geo **8/8**
- **冻结表里 toilet 的 group = bathroom**
- lift(toilet\|bathroom) = **2.8604** ｜ lift(toilet\|bedroom) = **0.2500**（>1 / <1，混淆成立 ✅）
- 选定的安慰剂中性物体 = **cabinet**（storage 组 1.1630 / 0.9616 = **1.21 ≤ 1.25**，中性 ✅）
- 四条 query（2 语义 × 2 几何；几何臂不进 query，靠拒绝采样）：

```
treatment : An apartment with 1 bathroom, 3 bedrooms, 1 kitchen, 1 hallway.
            Place exactly one toilet in the bathroom.
            Do not place any toilet in the bedrooms.
placebo   : An apartment with 1 bathroom, 3 bedrooms, 1 kitchen, 1 hallway.
            Place exactly one cabinet in the bathroom.
            Do not place any cabinet in the bedrooms.
```

- spec 已落盘 `code/c30_spec.json`，sha256 冻结表 `48cd8df1bf59d6c804f5342c9c3f3c4e76e965b66e179edf8dc20693a22301b4`，**未改动**。

---

### 2 · 2×2 造 + 验收 + 冻结执行体

#### 生成

- 造了 **16 栋**（treatment 8 + placebo 8），**生成成功率 100%（0 失败）**
- 总耗时 **299 分钟（~5 小时）**，串行（1 worker）、每栋 ~18 分钟
- 瓶颈：DeepSeek API（每栋 4-6 次 LLM 调用）+ Holodeck CLIP 物体检索
- 加速路径已验证：2 workers 安全（OMP_NUM_THREADS=1 后线程数 3，无竞争），可压缩到 ~2.5 小时

#### 验收

- 验收通过 **2 栋**（均为 treatment / far 臂），**拒绝率 88%**
- 几何臂自然分布：treatment other=6 / treatment far=2 / placebo other=8
- 失败原因分布：
  - **"目标只有一个实例"**：7 栋（6 placebo + 1 treatment）—— 详见下方分析
  - **"几何臂 far：目标房间测地最远"**：6 栋（全部 treatment）
  - **"★ 分叉处 frontier 类型不满足"**：1 栋（placebo）

#### SPL（冻结 _d13_v2safe）

| 房子 | 臂 | 几何 | SPL |
|---|---|---|---|
| treatment #6 | treatment | far | **0.000** |
| treatment #7 | treatment | far | **NaN**（无 toilet episode） |

#### 判据

| 判据 | 结果 | 判定 |
|---|---|---|
| ① B−C CI 不跨 0 且方向为负 | 均值 NaN，CI [NaN, NaN] | ⚠ 数据不足（placebo 臂无通过验收的房子） |
| ② far \|B−C\| > near \|B−C\| | far=NaN, near=NaN | ⚠ 数据不足 |
| ③ A−C 阴性对照跨 0 | — | ⏸ A 臂定义待 PI 拍板（本卡 2×2 表无 A 列） |

---

### 3 · 结果分析：为什么 placebo 臂全军覆没

**根因：cabinet 在 Holodeck 侧类型粒度不匹配。**

DSL 的 `verify_on_product` 检查 `n_correct=1`（目标物体恰好 1 个实例）。Holodeck 的物体检索将 "cabinet" 分散到多种具体资产：

```
pantry_cabinet, shoe_cabinet, counter_cabinet_with_sink,
floor_cabinet, storage_cabinet ...
```

不同资产在 Holodeck JSON 中有**不同的 assetId**，`export_house` 里的 `object_category` 映射无法将它们统一归入 `cabinet` 类别。结果：

- 有些房子 0 个 cabinet（检索没命中） → `目标只有 0 个实例`
- 有些房子 2+ 个 cabinet（多种 cabinet 类型各出现一次） → `目标有 2+ 个实例`

**与先验表无关**——cabinet 在先验表里是中性的（ratio 1.21 ≤ 1.25），问题是**生成器侧没有统一的 "cabinet" 语义类型**。toilet 不受影响（Holodeck 有明确的 `Toilet` 资产类型）。

**建议**：换用 Holodeck 侧类型明确且先验中性的物体（如 `bathtub` 或 `towel_rack`），或放宽 `n_correct` 检查为 `≥1`。

### 4 · SPL=0 分析

两栋通过验收的 treatment/far 房子 SPL 都为 0（或 NaN=无 episode）。可能原因：
- 房子拓扑使 toilet 不可达（被墙/障碍物隔离）
- `_d13_v2safe` 的语义策略在远距离场景下退化
- `build_episodes` 随机采样未抽到 toilet 类别（已做 30× 过采样但仍可能遗漏）

**需单栋可视化诊断**——导出一栋 SPL=0 的房子做路径可视化，确认 toilet 的可达性。

---

### 5 · 协议

- a3_protocol.md **G5**（引用自洽闸门：`agent_gate_cite`，只查既成事实、从不问 Agent 对不对）✅
- a3_protocol.md **G6**（分半纪律：提出/确证按建筑分组对半分，防多重比较）✅

---

### 6 · 新写的 geo.json 接线代码

`code/tools/stage_a/knob_geo.py`（**本卡唯一新写的代码**，自测 8/8）：

- `find_anchor`：exterior 门 assetPosition 作锚点，退化到最大房间中心/网格质心
- `geodesic_by_room`：锚点到各房间可走中心的测地距离（`pathfinder_api`）
- `branch_room_types`：冻结参考执行体 `FrontierBody` 的 frontier 分叉处房间类型（`classify_xz` 用 `room_of` 栅格自算，归一化到词表）
- `make_geo`：组装 `geodesic_by_room` + `branch_room_types` + `anchor_xz`，`verify_on_product` 直接吃

---

### 7 · Holodeck rooms.py 修改（PI 已解除红线 4）

三道防线：

```python
# 防线 1：parse_raw_plan 去重 —— 同名房间只保留最后出现的版本
#   （DeepSeek 偶出先小后大两版布局，旧版 2 间房重叠，新版 7 间房正确）

# 防线 2：parse_raw_plan 行级容错 —— 单行格式异常跳过，不杀全盘
#   （DeepSeek 偶出 "placed at (11.5, 6) within bathroom" 等描述性文本）

# 防线 3：generate_rooms 重试 —— max_retries=3，每次改 prompt 强调不重叠
#   （覆盖 ValueError + SyntaxError + 所有 Exception）
```

---

### 8 · 打包检查

- `grep -r 'sk-' code/`：**1 处**命中，`tools/stage_a/agent_propose.py:12` 既有注释占位 `#   1) export ANTHROPIC_API_KEY=sk-ant-...`（截断示例文本，非真 key，非本卡文件）。卡 30 新写代码**零** key 痕迹。
- `credentials.json`（`code/` 之外）含 DeepSeek key，PI 已解除红线 1
- 冻结表 sha256 **未改动**（红线 3 ✓）
- 未提交、未推送（红线 8 ✓）

---

### 9 · 卡 30 状态

| 任务 | 状态 |
|---|---|
| 1 · 自测+查表+spec+query | ✅ 完成 |
| 2 · 造房+验收+_d13_v2safe | ✅ 完成（但 placebo 臂全部验收失败，SPL 无法统计） |
| 3 · 协议 G5+G6 | ✅ 完成 |
| 待 PI | ① 换 placebo 物体（cabinet→bathtub 等）② 定 A 臂定义 ③ 决定是否加大 n-draw/放宽几何臂 ④ 安排放量 |
