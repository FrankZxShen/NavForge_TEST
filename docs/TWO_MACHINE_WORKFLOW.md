# 两台机器各干什么（2026-08-20 核实）

> 一句话：**mac 造场景、做归因；A100 训练、评测。中间只传三样东西。**

```
        mac                                    A100
  ┌──────────────────┐                  ┌──────────────────┐
  │ 归因 → 配方       │ ── 场景包 ──▶    │ 渲染 → 训练       │
  │ 造场景（Holodeck）│                  │ 评测 → 决策落盘   │
  └──────────────────┘  ◀── 失败包 ──   └──────────────────┘
```

---

## mac

**环境**：`holodeck-mac`（造场景）/ 系统 python3（归因，只用标准库 + urllib）
**入口**：`./run_round.sh`

### 任务：把 A100 的失败，变成下一轮的训练场景

八段流水线（可断点续跑，重跑已完成的会跳过）：

```
frames → attribute → cluster → random → check → generate → render → package
```

| 段 | 干什么 | 工具 |
|---|---|---|
| `frames` | 解开 A100 传来的帧包 | tar |
| `attribute` | **逐条归因**：看「选中 vs oracle」两张图，产出失败机制 | `decision_attribution attribute` |
| `cluster` | 归因聚成 k 类 → **D 臂配方** | `decision_attribution cluster` |
| `random` | 生成 **R 臂配方**（不看失败，条数/词数对齐 D） | `decision_attribution random-arm` |
| `check` | **硬闸门**：双臂不可比就不往下走 | `decision_attribution check-arms` |
| `generate` | 按配方跑 Holodeck 造房子 | `recipe_farm` |
| `render` | 渲成 CG-DATA 训练数据 | `render_arms.sh` |
| `package` | 打成可上传的 tar | `scene_pack` |

### 输入（来自 A100）

```
c47_attrib_pack_v2.json      失败决策包（每条：候选/选择/oracle/regret_m）
c47_attrib_frames_v2.tar.gz  决策帧（256×256 PNG）
```

配置在 `run_round.sh` 顶部「配置区」，**每轮只改 `ROUND` / `PACK` / `FRAMES_TAR` 三行**。

### 输出（传给 A100）

```
arm_D/CG-DATA-HD-D-train/   D 臂训练数据
arm_D/CG-DATA-HD-D-val/
arm_R/CG-DATA-HD-R-train/   R 臂训练数据
arm_R/CG-DATA-HD-R-val/
clusters_D.json             D 臂配方（归因驱动）
clusters_R.json             R 臂配方（随机对照）
arm_check.json              双臂可比性核对
```

### 用法

```bash
./run_round.sh preflight    # 开跑前自检，不改任何东西
./run_round.sh bg           # 后台跑完整一轮（生成那段要几小时）
./run_round.sh status       # 看进度
./run_round.sh tail         # 跟日志
./run_round.sh cluster      # 也可以只跑某一段
```

> **★ 为什么必须有 R 臂**：只造 D 臂，三轮后 SR 涨了也说不清是「诊断有用」
> 还是「合成数据本身有用 / 数据变多 / 多训了几步」——`GOALS` 的 ③ 拿不到，
> 而那是论文的立论。R 臂由**同一个模型、同样格式**生成，只是不给它看失败，
> 变量收敛到唯一一个：配方是否由观测到的失败驱动。

---

## A100

**环境**：`sagenav`（py3.9, habitat, 评测）/ `szxnzero`（py3.10, verl + vLLM, 训练）
**入口**：`navforge-pipeline/bin/`

### 任务：用 mac 的场景训策略，再评测出新的失败

| 脚本 | 干什么 |
|---|---|
| `bin/doctor.sh` | 开跑前自检（残留进程、GPU、路径、工具自测） |
| `bin/train.sh <D\|R>` | GRPO 训一个臂 |
| `bin/eval.sh <policy> <group>` | 评测一个策略（单进程、单卡） |
| `bin/report.sh` | 出数（配对比较） |
| `bin/attrib.sh` | 导出失败包给 mac |

### 输入（来自 mac）

```
arm_D/ arm_R/ 的 CG-DATA        训练数据
```

外部依赖（不在仓库内）：HM3D 场景、Qwen3-VL-2B 权重。

### 输出（传给 mac）

```
records/decisions.jsonl    每个决策点：候选/选择/oracle/regret_m/VLM 原始响应
records/episodes.jsonl     每个 subtask：成败/outcome/步数
records/frames/            决策帧 256×256
attrib_pack.json           归因包（失败决策，按 regret_m 降序）
```

### 用法

```bash
cp setup.env.example setup.env && vi setup.env   # 只填 5 个仓库外的路径
bash bin/doctor.sh                                # 不过就别往下走

bash bin/eval.sh pi0 discovery                    # ~3–4 h
bash bin/eval.sh piD discovery
bash bin/eval.sh piR discovery
bash bin/report.sh discovery
bash bin/attrib.sh                                # 出回传包
```

**所有产物落在 `runs/<RUN>/` 下，不写 SAGE、不写外部工作目录。**

---

## 机器间只传三样

| 方向 | 传什么 | 体积 |
|---|---|---|
| mac → A100 | CG-DATA（图 + 标签） | 每 1000 样本 ≈ 1–2 GB |
| A100 → mac | 失败包 + 决策帧 + jsonl | **200 MB 量级**（不要传 SAGE 的可视化图，那是几 GB） |
| A100 → mac | checkpoint（只传权重） | ≈ 4 GB |

⚠ **回传只打核心产物**：`records/` + `attrib/` + `logs/`。
`eval/*/results/` 是 SAGE 自己的 1280×1280 可视化图，几 GB，**不进回传包**。

---

## 一轮完整闭环

```
① A100  评测 π → 失败包 + 决策帧              bin/eval.sh + bin/attrib.sh
② 回传 mac（~200 MB）
③ mac   归因 → D/R 双臂配方 → 造场景 → 渲染    ./run_round.sh bg
④ 传 A100（CG-DATA）
⑤ A100  训 π_D 与 π_R                        bin/train.sh D / R
⑥ A100  三臂各评一次 → 回到 ①                 bin/eval.sh
```

**当前进度**：第 1 轮的 ①–⑥ 已走完一遍（discovery，139 题）。

---

## 当前状态与已知问题

### 三方结果（discovery，139 题，未配对）

| | SR_dist | SPL_dist |
|---|---|---|
| π_0 | 41.01% | 29.59% |
| π_D | 51.80% | **22.30%** |
| π_R | **59.71%** | **31.52%** |

**`GOALS` 第③个数（诊断 > 随机）当前不成立，且方向相反。**

### 三条必须记住的

1. **补丁 0007（贪心解码）未应用** ⇒ 评测仍是 `temperature=1.0` 随机采样，
   噪声地板约 2.2pp。要出论文主表必须先打上并做确定性验收。
2. **held-out 一题未跑。** 36 场景对半切成 discovery 139 / held-out 139（合计 278 = SAGE 原论文口径）。
   ③ 那个数**只能在 held-out 上出**，因为 D 臂配方是照 discovery 的失败拟合的。
3. **`save_visualization` 必须保持 `true`。** 设 false 会让 SAGE 每个 subtask
   `rm -r` 掉自己要用的文件（决策帧、`image_goal.png`）。

### 补丁分两套，不要混用

```
patches/mac/     mac 侧
patches/a100/    A100 侧（当前实际部署）
```

同一个号在两边指不同东西（`0006`/`0007`/`0008` 三处冲突），
说「打了 0008」必须带目录名。详见 `patches/README.md`。
