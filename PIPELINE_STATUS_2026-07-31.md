# NavForge Stage A 管线推进状态报告

> **日期**：2026-07-31
> **仓库**：`NavForge_TEST`（commit `fca0c1f`，分支 `stage-a/v7-frontier-semantic-search`）
> **机器**：Ubuntu 128 核 + 2×H100
> **终点**：8 关全部通过，停在批量生成和训练之前

---

## 一、总体进度

```
导航环境自检 (W0)        ✅ PASS
├── W4 语义诊断           ✅ PASS（工程闸门 PASS，效果无改善，诊断完成）
├── ProcTHOR 图纸导出      ✅ PASS（500 张 JSON + manifest）
├── W3-a 图纸→地图验收     ✅ PASS（300 栋 × 10 episode，三健康闸门 PASS）
├── Holodeck 完整下载      ✅ PASS（四箱数据齐全）
├── DeepSeek 插头替换      ✅ PASS（API smoke 通过，日志无 key 泄漏）
├── Holodeck 单场景生成    ✅ PASS（1 间 living room，JSON 含 rooms/doors/objects）
└── 单场景 W3-b 验收       ✅ PASS（export + rollout，100% find rate）

⛔ 停在：批量生成 / 训练 之前
下一步：semantic v3 策略设计 + paired-intervention harness
```

---

## 二、各关详细流程与产物

### 第 0 关：环境贴标签

设置四张"地址卡"——仓库、工作目录、HM3D 数据、输出目录。确认 conda 环境 `sagenav` 存在、仓库可访问。

**关键环境变量：**
```bash
NAVFORGE_REPO=/workdir/szx/NavForge_TEST
NAVFORGE_WORK=/workdir/szx/navforge_work
HM3D_ROOT=/mnt/data/.../scene_datasets/hm3d
NAVFORGE_OUT=$NAVFORGE_WORK/out_stage_a
STAGE_A_ENV=sagenav
```

**Conda 环境（已相互隔离）：**
| 环境名 | Python | 关键依赖 | 用途 |
|---|---|---|---|
| `sagenav` | 3.9 | numpy=1.23.5, habitat-sim=0.2.5 | 导航运行时 |
| `holodeck` | 3.10 | torch=1.13.1, openai=0.27.6, ai2thor | Holodeck 场景生成 |

---

### 第 1 关（W0）：导航环境自检

**命令**：`bash code/tools/stage_a/workflow.sh w0`

| 检查项 | 结果 |
|---|---|
| NumPy 版本 | 1.23.5 ✅ |
| 冻结执行体自测 | 29/29 通过 ✅ |
| DSL 自测 | 20/20 通过 ✅ |
| HM3D 带标注建筑 | ≥100 ✅ |

**产物**：终端输出（无持久化文件，纯闸门检查）

---

### 第 2 关（W4）：语义小车 vs 几何小车

**命令**：`bash code/tools/stage_a/workflow.sh w4`

**内容**：在 121 栋留出建筑上跑三臂实验（FBE / semantic α=1 / semantic α=0），每臂 6753 paired episodes。

**实验结果**：

| 指标 | FBE | Semantic |
|---|---|---|
| SR (成功率) | 83.41% | 83.13% |
| SPL | — | +0.00135（不显著） |
| 平均 stuck | 0.07/ep | 0.10/ep |
| max stuck | 16 | **108** |

**W4 诊断报告核心发现**（详见 `out_stage_a/stage_a/w4_diagnosis.md`）：

1. **max stuck=108 根因**：单 episode 中语义在仅观察到 1 个物体后即以 1.63× 乘数否决了最优路径（+60% 代价），导致 133 次重规划 → 108 次卡停 → 失败
2. **语义改变率**：决策级 1.78%，episode 级 28.2%——71.8% 的 episode 从未观察到语义物体
3. **剂量-反应**：改变次数越多效果越差（>10 次桶 Δreached = −0.20）
4. **结论**：语义通道接通但策略太弱，需按六项修复设计 v3

**产物**：
```
NavForge_TEST/out_stage_a/stage_a/
├── w4_diagnosis.md         （8 KB，诊断报告）
├── w4_diagnosis.json        （209 KB，逐 episode 数据）
├── census_semantic_regret_d8v2_fbe_s*.json   （32 分片，FBE 臂）
├── census_semantic_regret_d8v2_sem_s*.json   （32 分片，semantic 臂）
├── census_semantic_regret_d8v2_sem_a0_s*.json（32 分片，null 臂）
└── log_census_d8v2_*.txt                      （32 个分片日志）
```

**科学结论**：工程闸门 PASS，语义策略当前版本对导航无改善，v3 需加入几何门控、最小观察数门控、退化检测和尾部闸门。

---

### 第 3 关：ProcTHOR-10K 图纸导出

**命令**：
```bash
conda create -n holodeck python=3.10 -y
conda run -n holodeck python -m pip install prior

python code/tools/stage_a/prepare_procthor_houses.py \
  --out-dir $PROCTHOR_HOUSES --split train --count 500
```

**参数说明**：
- 500 张（非 300）：实测只有 71.7% 全连通，500 张确保能筛出 ≥300 张可用
- 使用固定 revision（与 Holodeck 的旧 AI2-THOR build 对齐）

**产物**：
```
navforge_work/procthor_houses/
├── manifest.json                （dataset/procount/split/revision 记录）
└── house_*.json × 500           （每栋房的 JSON 图纸）
```

**Manifest 内容**：
```json
{
  "dataset": "procthor-10k",
  "revision": "ab3cacd0fc17754d4c080a3fd50b18395fae8647",
  "split": "train",
  "requested_count": 500,
  "available_in_split": 10000
}
```

**磁盘占用**：16 MB

---

### 第 4 关（W3-a）：ProcTHOR 图纸→地图+导航验收

**命令**：`bash code/tools/stage_a/workflow.sh w3`（300 栋 × 10 episode/栋）

**管线**：
```
房屋 JSON → 房间/门 → 可走栅格 → 家具 bbox 障碍 → ObjectNav 目标
→ 冻结 FrontierBody 执行 → 健康闸门检查
```

| 检查项 | 结果 |
|---|---|
| 300 栋导出器交叉检查 | ✅ 无失败 |
| 全连通房屋筛选 | ✅ 通过 |
| 卡停 p99 闸门 | ✅ PASS |
| 每决策净推进闸门 | ✅ PASS |
| 找到率闸门 | ✅ PASS |

**产物**：
```
NavForge_TEST/out_stage_a/stage_a/
├── w3a_procthor_furniture.json  （192 MB，300 栋 × 10 episode 完整 rollout）
└── w3a_procthor_smoke.json      （3.5 MB，smoke test 子集）
```

**磁盘占用**：~195 MB（在原 repo 内）

---

### 第 5 关：Holodeck 完整环境下载

**内容**：

| 步骤 | 操作 |
|---|---|
| 5.1 | 安装 xvfb + OpenGL 图形运行库 |
| 5.2 | `git clone https://github.com/allenai/Holodeck.git` |
| 5.3 | `pip install -r requirements.txt` + 固定 AI2-THOR build |
| 5.4 | 下载四箱数据（base data / assets / annotations / features） |

**Holodeck 版本**：
- Commit：`362b8ed948b867b69a72f1f9491f4caa88419bfc`
- AI2-THOR：`0+8524eadda94df0ab2dbb2ef5a577e4d37c712897`
- 依赖：torch=1.13.1, openai=0.27.6, langchain=0.0.171

**四箱数据检查**：
```
objathor-assets/
├── 2023_09_23/assets/          ✅ PASS
├── 2023_09_23/features/        ✅ PASS
├── 2023_09_23/annotations.json.gz ✅ PASS
└── holodeck/2023_09_23/        ✅ PASS
```

**磁盘占用**：
```
Holodeck 代码：  1.1 MB
objathor-assets：45 GB
```

---

### 第 6 关：DeepSeek 插头替换

**策略**：不升级 Holodeck 的旧依赖栈（openai==0.27.6, langchain==0.0.171），而是用补丁在保留 `llm(prompt) → text` 契约的前提下替换后端。

**关键补丁文件**：`code/tools/stage_a/holodeck_deepseek.patch`（5 KB）

**补丁变更的文件**：
```
ai2holodeck/constants.py        （修改）
ai2holodeck/generation/holodeck.py （修改）
ai2holodeck/main.py             （修改）
ai2holodeck/deepseek_llm.py     （新增）
```

**环境变量配置**：
```bash
HOLODECK_LLM_BACKEND=deepseek
HOLODECK_LLM_MODEL=deepseek-chat       # 实际运行时使用
HOLODECK_LLM_TEMPERATURE=0
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_API_KEY=<read -rsp 输入，不写盘>
```

**API Smoke Test**：
```bash
python code/tools/stage_a/deepseek_api_smoke.py
```
输出 `PASS: DeepSeek key, endpoint, model, and exact-format response all work.` ✅

---

### 第 7 关：Holodeck + DeepSeek 单场景生成

**命令**（见 `navforge_work/run_gate7.sh`）：
```bash
xvfb-run -a conda run -n holodeck python -m ai2holodeck.main \
  --query "a simple accessible living room with wide walking space" \
  --single_room True --generate_image False --generate_video False \
  --use_milp False --add_time False --save_dir $HOLODECK_SMOKE
```

**配置摘要**：
- 模型：`deepseek-chat`
- 场景：单房间 living room，不走 MILP（走 DFS）
- 不生成图片/视频（减少开销）
- 使用 `xvfb-run` 提供虚拟显示器

**通过条件全部满足**：
- ✅ 只做了一次单场景测试，不是 query file / variants
- ✅ 日志无 LLM 格式解析错误
- ✅ House JSON 含 `rooms`、`doors`、`objects`
- ✅ DeepSeek key 未出现在日志中

**产物**：
```
navforge_work/holodeck_smoke/
└── a_simple_accessible_living_roo/
    └── a_simple_accessible_living_roo.json  （93 KB）

navforge_work/holodeck_one_scene.log          （31 KB，完整生成日志）
```

**磁盘占用**：100 KB（JSON）+ 31 KB（log）

---

### 第 8 关：单场景重新进入 NavForge（W3-b）

**命令（两步）**：
```bash
# Step 1: Holodeck JSON → NavForge 内部格式
python -m tools.stage_a.holodeck_export --selftest \
  --sample-dir $HOLODECK_ONE_DIR --limit 1

# Step 2: 冻结执行体在导出场景中跑 30 个 episode
python -m tools.stage_a.holodeck_rollout \
  --houses-dir $HOLODECK_ONE_DIR --n-houses 1 \
  --n-per-house 30 --seed 0 \
  --out $NAVFORGE_OUT/stage_a/w3b_holodeck_one_scene.json
```

**通过条件全部满足**：
- ✅ exporter 自检通过
- ✅ rollout 三健康闸门通过
- ✅ 全连通房屋
- ✅ **Find rate: 100%（30/30 episodes）**

**产物**：
```
navforge_work/out_stage_a/stage_a/
└── w3b_holodeck_one_scene.json （530 KB，30 个 episode 完整 rollout）
```

**磁盘占用**：530 KB

---

## 三、版本清单（可复现性锚点）

| 项目 | 版本 |
|---|---|
| NavForge 仓库 commit | `fca0c1f` |
| Holodeck 仓库 commit | `362b8ed948b867b69a72f1f9491f4caa88419bfc` |
| ProcTHOR-10K revision | `ab3cacd0fc17754d4c080a3fd50b18395fae8647` |
| DeepSeek 模型（生成时） | `deepseek-chat` |
| Conda 环境 `sagenav` | Python 3.9, numpy=1.23.5, habitat-sim=0.2.5 |
| Conda 环境 `holodeck` | Python 3.10, torch=1.13.1, openai=0.27.6 |
| AI2-THOR build | `0+8524eadda94df0ab2dbb2ef5a577e4d37c712897` |
| Objathor assets | version `2023_09_23` |

---

## 四、安全红线确认

| 检查 | 状态 |
|---|---|
| DeepSeek key 已轮换（旧 key 撤销） | ✅ |
| 新 key 未写入仓库、Markdown、`.env`、日志 | ✅ |
| 日志中无 `sk-` 前缀泄漏 | ✅ |
| `holodeck` 和 `sagenav` 环境完全隔离 | ✅ |

---

## 五、当前禁止执行的事项

- ❌ 不批量调用 DeepSeek（`generate_multi_scenes` / `generate_variants`）
- ❌ v3 闸门通过前，不进行更多 DeepSeek 场景生成
- ❌ 不训练
- ❌ 不在 121 栋测试建筑上反复调参
- ❌ 不关闭全连通、alpha=0 或健康闸门来强行过关
- ❌ 不提交、不推送

---

## 六、下一步工作（科学前置）

按优先级：

1. **semantic v3 策略设计**（基于 W4 诊断的六项修复）：
   - 几何门控（差距 < 2m 才介入）
   - 最小观察数门控（≥2 objects 才启用语义乘数）
   - 退化检测（重规划率过高 → 退回 FBE）
   - 累计轨迹记忆（用 episode 全程物体集合，非当前 sensor reading）
   - 尾部闸门（stuck>10、p99.9、per-building worst-20）
   - 类别特异化（`fridge`/`bathtub` 受益 vs `dishwasher`/`side table` 受害）

2. **划分 policy-dev / final-test 建筑集**（按建筑划、固定 seed/hash、final-test 锁住）

3. **实现 paired-intervention harness**（同一场景只改一个 knob → 量化逐格差异）

---

## 七、可直接备份的关键代码和产物

### A. 代码（优先备份，不可复现的是设计决策）

```bash
# NavForge 仓库完整备份（含 34 个 Stage A 模块 + 补丁 + workflow）
rsync -av --exclude='out_stage_a' --exclude='results' --exclude='logs' \
  /workdir/szx/NavForge_TEST/ /你的备份路径/NavForge_TEST_repo/

# 如果你只需要精髓文件（最小的设计决策保留）：
# 30K workdir/szx/NavForge_TEST/code/tools/stage_a/w4_diagnose.py
# 5K  workdir/szx/NavForge_TEST/code/tools/stage_a/holodeck_deepseek.patch
# 10K workdir/szx/NavForge_TEST/code/tools/stage_a/workflow.sh
# 21K workdir/szx/NavForge_TEST/code/tools/stage_a/holodeck_export.py
# 9K  workdir/szx/NavForge_TEST/code/tools/stage_a/holodeck_rollout.py
# 4K  workdir/szx/NavForge_TEST/code/tools/stage_a/prepare_procthor_houses.py
# 31K workdir/szx/NavForge_TEST/code/tools/stage_a/world_dsl.py
# 58K workdir/szx/NavForge_TEST/code/tools/stage_a/reference_body.py
# 16K workdir/szx/NavForge_TEST/code/tools/stage_a/navgrid.py
# 32K workdir/szx/NavForge_TEST/code/tools/stage_a/calibrate.py
# 13K workdir/szx/NavForge_TEST/code/tools/stage_a/selftest_body.py
# 2K  workdir/szx/NavForge_TEST/code/tools/stage_a/deepseek_api_smoke.py
# 9K  workdir/szx/NavForge_TEST/code/tools/stage_a/semantic_policy.py
#
# + 团队手写文档：
#    UBUNTU_AGENT_W4_NEXT.md
#    UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md
#    WORKFLOW_STAGE_A_v9.md
#    HANDOFF_2026-07-29.md
#    MIGRATION_UBUNTU_2026-07-29.md
#    env.ubuntu.sh
#    env.mymachine.sh
```

### B. 核心产物（大文件，建议选择性备份）

| 产物 | 路径 | 大小 | 备份理由 |
|---|---|---|---|
| W4 诊断报告 | `NavForge_TEST/out_stage_a/stage_a/w4_diagnosis.md` | 8 KB | 语义策略改进依据 |
| W4 诊断数据 | `NavForge_TEST/out_stage_a/stage_a/w4_diagnosis.json` | 209 KB | 可复算但周期较长 |
| W3-a ProcTHOR rollout | `NavForge_TEST/out_stage_a/stage_a/w3a_procthor_furniture.json` | 192 MB | **可选**；可从图纸复算 |
| W3-b Holodeck rollout | `navforge_work/out_stage_a/stage_a/w3b_holodeck_one_scene.json` | 530 KB | 单场景全管线 anchor |
| Holodeck 一键生成脚本 | `navforge_work/run_gate7.sh` | 2 KB | 直接复用 |
| Holodeck 生成日志 | `navforge_work/holodeck_one_scene.log` | 31 KB | 调试参考 |
| Holodeck 生成场景 | `navforge_work/holodeck_smoke/` | ~100 KB | 单场景 JSON anchor |
| ProcTHOR 500 张图纸 | `navforge_work/procthor_houses/` | 16 MB | **可选**；可用 manifest + revision 复现 |

### C. 环境记录（用于异地重建）

```bash
# 导出 conda 环境清单
conda list -n sagenav   > sagenav_packages.txt
conda list -n holodeck  > holodeck_packages.txt

# 记录版本锚点
echo "fca0c1f"                                              >  navforge_commit.txt
echo "362b8ed948b867b69a72f1f9491f4caa88419bfc"             >  holodeck_commit.txt
echo "ab3cacd0fc17754d4c080a3fd50b18395fae8647"             >  procthor_revision.txt
echo "deepseek-chat"                                         >  deepseek_model.txt
echo "0+8524eadda94df0ab2dbb2ef5a577e4d37c712897"           >  ai2thor_build.txt
```

### D. 不推荐备份的

| 路径 | 大小 | 理由 |
|---|---|---|
| `navforge_work/objathor-assets/` | 45 GB | 可从官方重下载，走 `download_*` 四条命令 |
| `NavForge_TEST/out_stage_a/stage_a/census_*.json` | ~5.6 GB | W4 原始分片产物，可从代码 + HM3D 复算 |
| `NavForge_TEST/results/` | — | 历史实验记录，需要时再取 |

### E. 最小备份命令（打包核心文件）

```bash
# 只备份"不可复现"的东西：代码 + 文档 + 小产物 + 环境清单
BACKUP_DIR="/你的备份路径/navforge_2026-07-31"
mkdir -p "$BACKUP_DIR"

# 1. 代码仓库（不含大产物）
rsync -av --exclude='out_stage_a' --exclude='results' --exclude='logs' \
  /workdir/szx/NavForge_TEST/ "$BACKUP_DIR/NavForge_TEST/"

# 2. 工作目录小产物（不含 45 GB 资产）
rsync -av --exclude='objathor-assets' --exclude='Holodeck' \
  /workdir/szx/navforge_work/ "$BACKUP_DIR/navforge_work/"

# 3. 环境清单
conda list -n sagenav   > "$BACKUP_DIR/sagenav_packages.txt"
conda list -n holodeck  > "$BACKUP_DIR/holodeck_packages.txt"

echo "备份完成，总大小约：$(du -sh "$BACKUP_DIR" | cut -f1)"
```
