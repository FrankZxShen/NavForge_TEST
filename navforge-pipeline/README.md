# navforge-pipeline

**SAGE 的训练 + 评测流程，自包含。** 所有产物落在本仓库 `runs/` 下,
不写 `SAGE/`、不写任何外部工作目录。

---

## 为什么重写

上一版散在 `navforge_work/` + `NavForge_TEST/` 两个外部目录里,踩了四类坑,
**全部出在「我们叠加在 SAGE 上的东西」,不在 SAGE 里**:

| SAGE 原生 | 上一版改成 | 后果 |
|---|---|---|
| 1 个进程 | 3 个并发 worker | EGL 上下文冲突、共享输出目录竞争、3 路挤 1 个 vLLM |
| `save_visualization: true` | `false` | SAGE 每个 subtask `rm -r` 自己的目录 —— 先删决策帧,又删 `image_goal.png` |
| 手工起 vLLM | 脚本 `trap ... EXIT` + `pkill -f` | 一个 worker 崩 → 服务被杀 → 其余 worker 无限重试 |
| 产物在一处 | `navforge_work` / `NavForge_TEST` / `SAGE/results` 三处 | 谁也说不清哪份是哪轮的 |

**本版一律回到 SAGE 的跑法**,只加两个环境变量做决策落盘。

---

## 目录

```
setup.env.example   ← 只填仓库外的 5 个路径（SAGE 源码 / HM3D / 模型 / 两个 python）
bin/
  doctor.sh         开跑前自检
  train.sh          GRPO 训一个臂
  eval.sh           按 SAGE 原生方式评一个策略
  report.sh         出数
  attrib.sh         归因包 + 打回传包
lib/common.sh       日志 / 配置加载 / vLLM 起停
tools/stage_a/      带 --selftest 的工具
patches/            SAGE 补丁（具名、可撤）
eval_split.json     discovery 18 / heldout 18
docs/               EVAL_PROTOCOL / EXCLUSION_RULES / R1_ANALYSIS
data/               ★ 训练数据放这（不进 git）
runs/<RUN>/         ★ 全部产物（不进 git）
```

**`runs/` 之外不产生任何文件。** SAGE 自己的输出也被 cfg 的
`output_parent_dir` 指进了 `runs/`,不再往 `SAGE/results` 里堆。

---

## 用法

```bash
cp setup.env.example setup.env && vi setup.env    # 填 5 个路径
bin/doctor.sh                                     # 自检，不过就别往下走

# 评测（单进程、单卡、SAGE 原生口径）
bin/eval.sh pi0 discovery       # ~3–4 h
bin/eval.sh piD discovery
bin/eval.sh piR discovery

bin/report.sh discovery         # 出数
bin/attrib.sh                   # 归因包 + runs/<RUN>_deliver.tar.gz
```

训练(需要先把数据放 `data/arm_D1/`、`data/arm_R1/`):

```bash
bin/train.sh D
bin/train.sh R
# 训完把要评的 checkpoint 软链到 runs/<RUN>/ckpt/piD（eval.sh 按这个路径找）
```

换一轮:`RUN=r2 bin/eval.sh pi0 discovery` —— 产物落 `runs/r2/`,互不覆盖。

---

## 三条不许动的

1. **`save_visualization` 保持 `true`。** 设 false 会让 SAGE 删掉自己要用的文件
   (`run_goatbench_evaluation.py:511-519` 每个 subtask / episode 结束 `rm -r`)。
   我们在这上面栽过两次:决策帧,和 `image_goal.png`。
2. **单进程。** 并发 worker 共享 `output_dir`、抢 EGL 上下文、挤同一个 vLLM。
   139 题单进程 3–4 小时,够用。
3. **闸门不过就如实报**,不许改判据/阈值凑过关。

---

## 本轮口径

- 只跑 **discovery**(3 策略 × 139 题)。held-out 是第 2 轮出「诊断课程 > 随机课程」
  那个数的唯一干净场地,这轮做归因就永久污染。
- π_0 只跑一次 ⇒ **噪声地板未知** ⇒ 所有比较按 `UNDERPOWERED` 解读。
- 主表状态写 **`DEFERRED`**(没测),**不是 `INCONCLUSIVE`**(测了没结论)。
- 核心交付物是 `attrib_pack.json`,它的源是 **π_0** 的失败,与训练质量无关。
