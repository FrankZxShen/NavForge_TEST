# NavForge

> **诊断 → 编译 → 自扩展**：让工具增强的 LLM Agent 从导航策略 π 的真实执行里
> 诊断 frontier 选择的失败机制，编译成可被仿真器拒绝的世界干预规格，组成自适应训练课程。

本仓库建于 **2026-08-10**，起因是 Ubuntu 计算机掉线后发现**全部工作既无版本控制也无备份**。
它把散在 `NavForge_TEST_0731/` 里的代码、50 张执行卡、18 份回执产物一次性归拢并纳入 git。

---

## 从哪读起

| 文件 | 内容 | 谁该读 |
|---|---|---|
| **`GOALS.md`** | **最终目标、要拿出的四个数、三机分工、红线** | **所有人，先读这个** |
| `logs/idea.md` | 研究构想 v7（349 行，含 C1–C5、两次转向、D1–D9 决策记录） | 想理解「为什么这么做」 |
| `WORKFLOW_MAC.md` | mac 上的可执行流程：离线采数 / 导航验证 / 旋钮自扩展 | mac 上干活的 Agent |
| **`WORKFLOW_A100_2026-08-13.md`** | **★ A100 从这里开始** —— SAGE 评测（GOAT/A-EQA on HM3D）+ 结构化失败采集 → 失败包送 mac | **A100 上干活的 Agent** |
| **`UBUNTU_START_HERE_2026-08-13.md`** | **★ 渲染/训练机从这里开始** —— 11 步自包含：拉分支 → 渲 CG-DATA → 训 π → 训后诊断 → 回传 recipe | **H100 上干活的 Agent** |
| **`HANDOFF_UBUNTU_2026-08-12.md`** | **上传包怎么用 + 8 张卡踩过的坑**（与下面那份冲突时**以本份为准**） | **Ubuntu 上干活的 Agent** |
| **`SETUP_EXTERNAL.md`** | **仓库外部依赖的全部版本与装法**：Holodeck / objathor 23 GB / CLIP+SBERT / THOR commit / API key | **换任何一台新机器，先读这个** |
| `WORKFLOW_UBUNTU.md` | Ubuntu 工作流 + B0 从零 bootstrap（⚠ 卷首有 2026-08-13 补注：三条已被卡 41/43 推翻） | Ubuntu 上干活的 Agent |
| `cards/` | 50 张执行卡，按时间顺序就是完整的工作史 | 溯源某个决定 |
| `receipts/` | 18 份回执解包后的产物（**Ubuntu 上所有实验的唯一存世快照**） | 复核任何数字 |
| `envs/*.freeze.txt` | 三个 conda env 的完整 `pip freeze`（实测跑通的快照） | 版本对不上时来查 |

### ⚠ 仓库之外还有一个包

```
navforge_upload_2026-08-13.tar.gz   462 MB   走 scp，不在 git 里
sha256  271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555
77 栋 Holodeck 场景 + 1073 个 Objaverse 资产 + 失败聚类 + 生成账本
```

**没有这个包，仓库里的代码跑不出场景。** 场景 JSON 的补档（农场 55 栋 + 卡 44 定向 14 栋）
在 `receipts/_tarballs/navforge_card45_farm_receipt.tar.gz`，**但只有 JSON、没有资产**。

---

## 目录

```
GOALS.md              最终目标 · 四个数 · 三机分工 · 红线
SETUP_EXTERNAL.md     ★ 外部依赖全部版本与装法（Holodeck/objathor/CLIP/THOR commit/key）
HANDOFF_UBUNTU_*.md   ★ 上传包怎么用 + 8 张卡的坑（与 WORKFLOW_UBUNTU 冲突时以它为准）
WORKFLOW_MAC.md       mac 工作流（A 采数 / C 验证与自扩展 / 栅格线）
WORKFLOW_UBUNTU.md    Ubuntu 工作流（B 训练）+ B0 从零 bootstrap
requirements-thor-env.txt    加载场景 / 渲图（ai2thor 5.0.0，另附 commit build 装法）
requirements-holodeck.txt    生成场景（只有要再生成才需要）
envs/*.freeze.txt            三个 conda env 的完整快照（holodeck-mac / thor-mac / sagenav-mac）
code/                 72 个 stage_a 工具 + sim/ue_bridge.py + pipeline/
  tools/stage_a/      32 个带 --selftest
  sim/ue_bridge.py    UE5/SPEAR 12 方法 SimEnv 契约（W29 验收 8/8）
cards/                50 张执行卡 + manifests/（清单与合并声明）
receipts/             18 份回执产物；_tarballs/ 是原始包
logs/                 idea.md(v7) + v5/v6 存档 + 周研究日志 + Discussion
docs/                 早期 handoff / 复现指南 / 决策文档
data_local/           w3b_holodeck_one_scene.json（mac 上唯一一份实验数据）
SAGE/                 训练器（含 nav_v1.py 与 data_loader.py，本地完整）
configs/              Infinigen 等配置
```

---

## 当前状态（2026-08-10）

### 闭环六环

| 环节 | 状态 |
|---|---|
| ① π rollout 出 grounded 执行 | ✅ 训过（20 步 / rollout.n=4 / format 1.0） |
| ② **Agent 诊断失败机制** | ✅ **卡 37 首次进回路**，2 条 semantic 机制过引用闸门 |
| ③ 编译成干预规格 | 🟡 spec 有了，**还没编译成场景** |
| ④ 判据反标定 | ⚠ 基座是合成的（RoboTHOR），非真实扫描 |
| ⑤ 生成→验收→可训样本 | ✅ 910/442，`disjoint=1`，12 条数据闸门全过 |
| ⑥ 课程控制器→训 π→回① | ❌ **未建 —— 这是剩下三个数的所在** |

### 已确定的场景基座

内环是**配对干预**（同一底座房子开/关旋钮），**两个对等后端，谁先通谁当主力**：

| 基座 | 结论 |
|---|---|
| **RoboTHOR + THOR 干预** | ✅ 已跑通一整轮（910/442、12 闸门全过）。起步一条 pip。**但造不出"两卧一卫"** |
| **Infinigen + SPEAR 干预** | 🟡 平台层已建成（navmesh 1500/1500、契约 8/8）。**参数化房型是它独有的能力**（S2 spec 要的） |
| ProcTHOR-10k | ❌ **verdict D** —— 3 个 THOR build + `prior.load_dataset` 全部加载失败 |
| Holodeck | ❌ 物体放置崩了（卡 35 实测 0 栋可用），已有的 5 栋不可再生 |
| 栅格世界 | ✅ 低成本对照臂。**已证实：栅格里长不出语义旋钮**（无物体类别/房间类型） |

上层不许直接 import 任何仿真器，一律走 `code/tools/stage_a/intervene_api.py`
的 9 方法契约 —— **换后端 = 换一个 `--backend` 参数**：

```bash
python3 -m tools.stage_a.intervene_api --backend stub  --conformance   # 离线，10/10
python3 -m tools.stage_a.intervene_api --backend thor  --scene FloorPlan_Train1_1 --conformance
python3 -m tools.stage_a.intervene_api --backend spear --scene <infinigen_tag>   --conformance
```

十条里两条带 ★ 是决定性的：**`spawned_in_semantics`**（spawn 的物体下游看不看得见）、
**`intervention_changes_geodesic`**（干预改不改变可达性）。
**先到 10/10 的当主力，另一个当增量实验臂**（顺带支撑 C3 跨基座外部效度 + C5 agnostic）。

---

## 五分钟自检

```bash
export NAVFORGE=$(pwd) SAGE_ROOT=$(pwd)/SAGE
cd code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python3 -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
```

**mac 基线（2026-08-10 实测）**：`base` 下 21 PASS；换 `sagenav-mac` +3；
配 `SAGE_ROOT` 再 +3。两个大自测 `selftest_body` **43/43**、`selftest_dsl` **20/20**。
唯一真错误：`knob_semantic_decoy` 的 `make_generated_world_sensor` import 不到。

---

## 纪律工具（每一个都对应一次真实事故）

| 工具 | 挡住什么 | 事故 |
|---|---|---|
| `corpus.py` | 内容寻址 / 只追加 / 清单 —— **别再丢现场** | 卡 30 那 16 栋房子永久丢失 |
| `merge_guard.py` | 我把你们的修改悄悄回退掉 | 卡 30 发生过一次 |
| `pack_receipt.py` | **闸门读旧产物** | 卡 34/35/36 **连中三次** |
| `derive_facts.py` | **手写汇总绕过闸门** | 卡 37 一轮里中两次 |
| `check_receipt.py` | "有产物"当"有能力"（三态 PASS/PARTIAL/FAIL） | 卡 33/34 |
| `agent_gate_cite.py` | **引用是事后补的** | 卡 19 的 8/8 全过 |
| `ue_scene_health.py` | 机器人在家具台面上走路 | W26-005d |
| `procthor_ingest.py` | 0 objects 的房子被计成 success | 卡 35 |

**这些不是论文内容，是"防止自己骗自己"的成本。** 但每一个都拦下过会写进结论的错误。

---

## 复现路径

- **只有 mac** → `WORKFLOW_MAC.md`。栅格线完全可跑；A 段需先验 ai2thor 能否在 arm64 起来。
- **有 Linux + CUDA** → `WORKFLOW_UBUNTU.md` §B0 从零 bootstrap，约一天可追平卡 37。
- **两台都有** → 按 `GOALS.md` 的三机分工，mac 采数 + 验证，Ubuntu 只训练。

---

## 已知丢失

| | 能否重建 |
|---|---|
| CG-DATA-RT 910/442 + 2497 张图 | ✅ 重渲约 2.5 h |
| checkpoint `global_step_20`（50 GB） | ✅ 重训 |
| corpus 172 栋 ProcTHOR JSON | ✅ 重下 |
| **corpus 5 栋 Holodeck 房子** | ❌ **生成器已崩** |
| `c30_houses` 16 栋 | ❌ 卡 34 已确认永久丢失 |

**回执 tarball 保住了全部分析产物**（rollouts / evidence / mechanisms / specs / probe 结果 /
corpus 清单）。丢的只有可再生的图像与权重。
