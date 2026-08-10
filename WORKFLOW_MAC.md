# WORKFLOW · mac（本地）· Agent 可执行

> **读者是一个在 mac 上干活的 Agent。** 照本文从上往下做，每一步都有验收。
> mac 负责三件事：**A 离线采数 / C 导航验证 / C 旋钮自扩展**（见 `GOALS.md` 三机分工）。
> **训练不在这台机器上**（无 CUDA，verl+vLLM 不支持 MPS）。
> 实测基线：Apple M4 Pro / arm64 / 24 GB / 543 GB 可用 / Metal 3。

---

# 0 · 环境（一次性）

## 0.1 已有的（**别重建**）

| env | Python | 干什么 | 备注 |
|---|---|---|---|
| `base` | 3.12 | 跑 21 个纯 Python 工具 | 缺 scipy / networkx |
| **`sagenav-mac`** | 3.9.23 | **栅格世界全套 + Stage A** | **x86_64 / Rosetta**，habitat-sim 0.2.5、scipy、networkx 齐 |
| `spear-env` | 3.11 | 只有 spear python 包 | **没有 UE 二进制，本机用不了** |

**`SAGE` 完整在仓库里**（`SAGE/`，含 `Evolution/examples/reward_function/nav_v1.py`
与 `Evolution/verl/trainer/data_loader.py`）。所以：

```bash
export NAVFORGE=$(pwd)                       # 仓库根
export SAGE_ROOT=$NAVFORGE/SAGE
export WORK=$HOME/navforge_work              # 产物目录，不进 git
export CORPUS=$WORK/corpus
mkdir -p $WORK
```

## 0.2 验收：跑全部自测

```bash
cd $NAVFORGE/code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python3 -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
```

**基线（2026-08-10 实测）**：

```
base 下 PASS                21 个
+ sagenav-mac              +3（infinigen_export / verify_infinigen_spec / run_stage_a）
+ SAGE_ROOT                +3（probe_nav_reward / check_navdataset / nav_label_noise）
唯一真错误                   knob_semantic_decoy: 'make_generated_world_sensor' import 不到
```

两个大自测必须满分：

```bash
$(conda info --base)/envs/sagenav-mac/bin/python -m tools.stage_a.selftest_body   # 期望 43 PASS / 0 FAIL
$(conda info --base)/envs/sagenav-mac/bin/python -m tools.stage_a.selftest_dsl    # 期望 20 项 / 0 失败
```

**低于这个基线就先修，别往下走。**

## 0.3 两个干预后端，装哪个都行（**A 段需要**）

按 `GOALS.md` D10-a，内环是**配对干预**，有**两个对等后端**：

| | **THOR** | **SPEAR + Infinigen** |
|---|---|---|
| 底座 | RoboTHOR 60+15 栋内置场景 | Infinigen 参数化生成的场景池 |
| mac 上装得起来吗 | ⚠ 未验（Rosetta + Metal） | ⚠ 未验（Blender 有 arm64 版；UE 未知） |
| **房型可控** | ❌ 造不出"两卧一卫" | ✅ **原生能力**（S2 spec 需要） |
| 起步成本 | 一条 pip | 全栈 |

**谁先通谁当主力，另一个当增量实验臂。** 上层代码走
`intervene_api.py` 的 9 方法契约，**换后端 = 换一个 `--backend` 参数**。

先在 stub 上确认上层链路是通的（**不需要任何仿真器**）：

```bash
python3 -m tools.stage_a.intervene_api --selftest                    # 期望 10/10
python3 -m tools.stage_a.intervene_api --backend stub --conformance  # 期望 10/10
```

### 0.3a THOR 后端（**30 分钟见分晓**）

```bash
conda create -n thor-mac python=3.10 -y && conda activate thor-mac
pip install ai2thor
python - <<'PY'
from ai2thor.controller import Controller
c = Controller(scene="FloorPlan_Train1_1", width=512, height=512, fieldOfView=120)
ev = c.step(action="GetReachablePositions")
print("reachable :", len(ev.metadata["actionReturn"]))
print("fov       :", ev.metadata.get("fov"))
print("objects   :", len(ev.metadata["objects"]))
print("objectType:", sorted({o["objectType"] for o in ev.metadata["objects"]})[:8])
c.stop()
PY
```

- **三个数都出来了** ⇒ 接着跑干预验收（下面 A0）
- **起不来** ⇒ 转 0.3b。**别花超过 1 小时修**，记进 blocked

⚠ AI2-THOR 在 arm64 mac 上走 **Rosetta 2 + Metal**，官方只发 `OSXIntel64` 构建。**没验过，如实报。**

### 0.3b SPEAR + Infinigen 后端（**半天见分晓**）

```bash
conda activate navforge-infinigen-mac
# ① Infinigen 能不能生成一栋（Blender 有 arm64 原生版；coarse 单场景 14–28 min）
#    产物要落成下游认识的两个文件：
#       $WORK/inf_out/geom_<tag>.csv          cls,cx,cy,cz,dx,dy,dz,name
#       $WORK/inf_out/nav_points_<tag>_dense.csv
# ② 健康闸门（专挡 W26-005d：可导航点落在家具台面上、不是主地板）
python3 -m tools.stage_a.ue_scene_health --out-dir "$WORK/inf_out" --selftest   # 9/9
python3 -m tools.stage_a.ue_scene_health --out-dir "$WORK/inf_out" \
  --out "$WORK/inf_health.json"

conda activate navforge-spear-mac
# ③ SpearSim 能不能在 mac 上起（**最大未知数**，UE 的 mac 构建未验过）
python3 code/sim/ue_bridge.py --tag <tag>       # 期望 SELF-TEST ALL PASS 8/8
```

**三件已知的事，开工前先看**（我从 W26/W29 日志和源码里查出来的，不用重找）：

1. `ue_bridge.py:75` 的 `self._hfov` **赋了值但全文件没用过** —— 这是 EXP-022
   实测 FOV=**73.7°**≠90° 的根因。要在 `align_camera_with_viewport()` **之后**
   显式设三个 capture 组件的 `FOVAngle=120`，**并读回来验证**。
2. `_spawn_blockers()`（`:104`）**已经能 spawn 带碰撞、影响导航的 actor**，
   而 `__init__` 是**先 spawn 再 build navmesh**（`:83-84`）
   ⇒ **不需要动态重建 navmesh**，干预天然被 Recast 碾进去。
3. `get_semantic_objects()`（`:480`）读的是磁盘上的静态 `geom_<scene>.csv`，
   **不是活场景** ⇒ spawn 的物体一定不在里面，得自己往 registry 追加
   （我们 spawn 时本来就知道类别和位置，比反查更可靠）。

- **UE 起不来** ⇒ SPEAR 后端在 mac 上不可用，**但 Infinigen 生成仍然有用**
  （场景池可以在 mac 生成、传给 Ubuntu 用）。如实分开报这两件事。

## 0.4 · A0 定主力后端（**两个后端共用的验收**）

```bash
python3 -m tools.stage_a.intervene_api --backend thor  --scene FloorPlan_Train1_1 \
  --conformance --out "$WORK/conformance_thor.json"
python3 -m tools.stage_a.intervene_api --backend spear --scene <infinigen_tag> \
  --conformance --out "$WORK/conformance_spear.json"
```

十条里**两条带 ★，是决定性的**：

| 检查 | 不过意味着 |
|---|---|
| ★ `spawned_in_semantics` | **spawn 的物体下游看不见** —— 放了个马桶等于没放（卡 37 的坑） |
| ★ `intervention_changes_geodesic` | **干预不改变可达性** —— 那"干预"只是装饰 |

**先到 10/10 的当主力，另一个记进 `GOALS.md` 的增量实验臂。两个都不过就只剩栅格线。**

---

# A 段 · 离线采数（mac → 产出 CG-DATA 给 Ubuntu 训）

> 前置：0.4 的 A0 定下了主力后端。**下面 A1–A5 两个后端通用**，
> 只在"底座从哪来"和"渲染谁来做"两处分叉。

| 步骤 | THOR 主力 | SPEAR 主力 |
|---|---|---|
| A1 底座入库 | 75 个场景**存根** | Infinigen 生成的 `geom_*.csv` + `nav_points_*.csv` |
| A2 渲染 | `thor_render_poses.py` | `ue_render_poses.py`（**待写**，把前者换个 SimEnv 后端，估 1–2 张卡） |
| A3–A5 | **完全一样** | **完全一样** |

## A1 · 建语料库

RoboTHOR 是内置场景没有 JSON，为了让 `house_id` 能反查，**给每个场景存一份存根**：

```bash
python - <<'PY'
import json, os
W = os.environ["WORK"]
d = os.path.join(W, "rt_stubs"); os.makedirs(d, exist_ok=True)
tr = [f"FloorPlan_Train{i}_{j}" for i in range(1,13) for j in range(1,6)]   # 60
va = [f"FloorPlan_Val{i}_{j}"   for i in range(1,4)  for j in range(1,6)]   # 15
for s in tr+va:
    json.dump({"scene": s, "split": "train" if "Train" in s else "val",
               "source": "robothor-builtin"},
              open(os.path.join(d, s + ".json"), "w"), indent=1)
print("stubs:", len(tr+va))
PY
python3 -m tools.stage_a.corpus --root "$CORPUS" add --tag rt_scenes "$WORK/rt_stubs/*.json"
python3 -m tools.stage_a.corpus --root "$CORPUS" verify        # 必须 PASS
```

**SPEAR 主力时**改为把 Infinigen 的两个 CSV 入库（`ue_scene_health` 带 `--corpus` 会顺手做）：

```bash
python3 -m tools.stage_a.ue_scene_health --out-dir "$WORK/inf_out" \
  --corpus "$CORPUS" --tag-prefix inf_scenes --out "$WORK/inf_health.json"
```

**`house_id` 从此 = 该场景在 `manifest.jsonl` 里的哈希。取不到就报错，不许 hash 空串**
（卡 37 踩过：360 条 `house_id` 是 `MD5("")` = `d41d8cd98f00`）。

## A2 · 渲染 CG-DATA

```bash
python3 -m tools.stage_a.thor_render_poses --house FloorPlan_Train1_1 \
  --out "$WORK/CG-DATA-RT/eps_rt_Train1_1/seed_0" --seed 0 --health-only
```

**五条不许妥协的约定**（每一条都对应一次真实事故）：

| 约定 | 值 | 出处 |
|---|---|---|
| FOV | **120**（读回来验证） | 三视角要平铺 360°；90 会留 90° 盲区（卡 21） |
| 分辨率 | 512×512 | 对齐 SAGE |
| 三视角命名 | `[(0,""), (-120,"_120"), (120,"_-120")]` **逐字照抄** | `process_HM3D_data.py:729-731`，反直觉但必须 |
| sensor 高度 | **1.5 m** | SAGE 口径 |
| 目录名 | 必须含 **`CG-DATA`** | `data_loader.py:64` 靠这个字符串分流到 NavDataset |

**★ 两个卡 37 留下的必修项：**

1. **答案位置要真随机置换**。现在 GT 索引是 `{0:231, 1:151, 2:51, 3:9}`，均匀应各 ~110。
   验收：`probe_nav_reward` 的 `gt_index_hist` 四个索引接近均匀。
2. **目标类别要打散**。现在 `top_goal_share = 0.859`（全是 AlarmClock）。
   RoboTHOR 12 类目标里每 episode 从**场景里实际存在的**类别随机取，
   **要求 `top_goal_share ≤ 0.35`**。

## A3 · 写样本索引（`derive_facts` 要读）

每条 episode 一行：

```json
{"seed_path": "...", "house_id": "<语料库哈希>", "split": "train|val",
 "scene_id": "rt_Train1_1", "objectgoal": "Mug", "n_samples": 13}
```

## A4 · 验收（**不过就不要传给 Ubuntu**）

```bash
python3 -m tools.stage_a.check_navdataset --sage-root "$SAGE_ROOT" --data "$WORK/CG-DATA-RT"
python3 -m tools.stage_a.derive_facts split --index "$WORK/split_index.jsonl" \
  --out "$WORK/split_facts.json"
```

| 键 | 要求 |
|---|---|
| `disjoint` | **1**（且 `n_train_houses` 与 `n_val_houses` 都 > 0，空真不算过） |
| `goal_balance_ok` | **1**（`top_goal_share ≤ 0.35`） |
| `contradictions` | **`[]`** |
| `check_navdataset` | 11 条闸门全过 |

## A5 · 打包传 Ubuntu

```bash
tar czf $WORK/cgdata_$(date +%m%d).tar.gz -C $WORK CG-DATA-RT split_index.jsonl split_facts.json
shasum -a 256 $WORK/cgdata_*.tar.gz          # 记下来，Ubuntu 那边核对
```

**同时把 `split_facts.json` / `split_index.jsonl` / `corpus/manifest.jsonl` 复制进仓库 `receipts/`
并提交** —— 图可以只留在两台机器上，**清单必须进 git**。

---

# C 段 · 导航验证 + 旋钮自扩展（mac，**不需要 Ubuntu**）

> 前置：Ubuntu 传回 checkpoint（约 4 GB，只要权重）。
> **C 段是产出一级指标（SPL / path_ratio）的唯一地方 —— 这个数项目至今没有过。**

## C1 · π 在环境里真跑 episode

**这不是四选一评测，是让策略在场景里走路。** 结构：

```
π（Qwen3-VL-2B, MPS 推理）
  ↓ 每个决策点：给它三视角图 + 问题 → 它选一个 frontier
FrontierBody 的骨架（reference_body.py，冻结，只读）
  ↓ A*/FMM 在**部分图**上走过去
  ↓ 循环到发现目标或耗尽预算
```

**必须守的执行体契约**（`idea.md` §1.5，E1/E2/E3）：

- **E1 会规划**（不是盲目直线体 —— 那是 v6 的错误，EXP-023 判死）
- **E2 只看已观测部分**（碰完整 navmesh 就退回全知 oracle）
- **E3 决策显式落在 frontier 上**

**⚠ `reference_body.py` 是冻结的（v6），只读。要改的是"谁来选 frontier"那一格，不是执行体本身。**

## C2 · 产出一级指标

```
SPL / SoftSPL / path_ratio(实走 ÷ oracle 测地) / backtrack_rate / wasted_steps / SR
```

**`碰撞率` 和 `stall_rate` 不是指标**（`idea.md` §4.1 已退场）—— 它们只是执行体健康度的
sanity check：**会规划的执行体出现非零卡停，那是 bug，不是发现。**

## C3 · 失败 → 决策级证据包

```bash
python3 -m tools.stage_a.evidence_pack --rollouts ... --out "$WORK/evidence.jsonl"
```

每条**决策**（不是每条 episode）一行，必须有：

```
decision_id ｜ house_id ｜ scene_id ｜ step ｜ n_candidates
chosen_frontier ｜ optimal_frontier ｜ **regret_m** ｜ all_2d_labels ｜ scene_graph_text
```

**★ `regret_m` 必须是几何后悔**：
`cost(选中 frontier → 目标) − min over 所有候选`，由**全图 oracle 事后算**。

⚠ 卡 37 那版是**从答对答错推的**（`regret_m from probe accuracy`），
虽然连续了但语义不对。**这一轮必须真算。** 验收：`derive_facts grid` 的
`regret_positive > 0` 且取值数 > 20。

## C4 · Agent 诊断

```bash
python3 -m tools.stage_a.agent_diagnose --evidence "$WORK/evidence.jsonl" \
  --out "$WORK/mechanisms.json"                       # DeepSeek API 或本地模型
python3 -m tools.stage_a.agent_gate_cite --mechanisms "$WORK/mechanisms.json" \
  --decisions "$WORK/evidence.jsonl" --out "$WORK/gate.json"
python3 -m tools.stage_a.derive_facts grid --evidence "$WORK/evidence.jsonl" \
  --mechanisms "$WORK/mechanisms.json" --out "$WORK/grid_facts.json"
```

机制文件的字段名**必须**是（卡 37 在这上面浪费了两轮）：

```
mechanism_id ｜ evidence_decisions（**decision_id 列表**，不是计数、不是下标）｜ observable_signature
```

`observable_signature` 要写成闸门认得的**可判定谓词**（regret 类），例如
`"regret_m > 0.5 at frontier choice"`。**写不成可判定形式 = 不可核 = 判不过。**

**四条红线**：
- 引用必须**跨 ≥2 个场景**（卡 37 出现过"引用文件开头连着 5 行"）
- **不许调 `--min-cites` / `--min-houses`**
- **不许人工注入失败**（卡 35 的 6 个失败里 2 个是注的）
- `n_pass` **报真数，0 也照发**

## C5 · 编译成干预 spec

```bash
python3 -m tools.stage_a.knob_dsl_semantic --spec "$WORK/spec.json" --validate
```

**闭合词表**，出词表就报错，**不许改词表**。每条 spec 必须带：

```
type（semantic / geometric / reward）｜ generation_params
prediction（可证伪，如 "confusion rate 57% → <30%"）｜ trained_on（数据前提）
```

## C6 · 物体级配对干预（**下一轮场景的来源**）

**不造房子，改物体。** 同一栋底座房子，三臂：

```python
from tools.stage_a.intervene_api import get_backend
env = get_backend("thor")          # 或 "spear" —— 换后端只改这一个字符串
env.load(scene_id)
rec = env.apply_spec(spec)         # 按闭合词表落成实际干预；出词表的键记进 ignored_keys
env.rebuild_nav()
```

```
处理臂：按 spec 干预（放干扰物 / 移目标 / 换房间家具特征）
对照臂：同一底座，不干预
安慰剂臂：knob_dsl_semantic.derive_placebo —— 同等强度但与机制无关的干预
```

⚠ **配对是硬纪律**。EXP-042 实测：从零生成两栋房子做对比，效应量 **0.54**；
配对干预才有 0.71 那个量级。**从零生成是最脏的干预。**

⚠ **但"不从零生成"≠"不用生成器"** —— Infinigen 照样是内环一等公民，
只是角色变成"**一次性造出底座场景池**，之后在其上做配对干预"。
它有 THOR 没有的能力：**参数化房型**（S2 spec 要的 `distinct_room_types`，
RoboTHOR 的固定公寓造不出来）。

## C7 · 增量实验臂（**非主力那个后端**）

主力后端跑完一轮拿到 ②③ 两个数之后，**在另一个后端上重跑同一套 spec**：

- 主力 THOR ⇒ 增量臂做 **SPEAR+Infinigen**：验"同一机制在参数化生成的房子上还成不成立"
- 主力 SPEAR ⇒ 增量臂做 **THOR**：验"同一机制在完全不同的资产/纹理下还成不成立"

**这一臂顺带支撑两个贡献点**：`C3` 的跨基座外部效度（标定基座 ≠ 部署基座）、
`C5` 的 agnostic（换平台复现 C1）。**成本低、回报高，别跳过。**

---

# 栅格线（**完全离线，无需 ai2thor、无需 checkpoint**）

> **Ubuntu 掉线、ai2thor 装不上时，这是唯一能全速前进的一条线。**
> 2026-08-10 实测：`selftest_body` 43/43、`selftest_dsl` 20/20 全部本机通过。

```bash
S=$(conda info --base)/envs/sagenav-mac/bin/python
$S -m tools.stage_a.world_dsl --selftest          # 闭合词表 + 生成即拒绝
$S -m tools.stage_a.selftest_body                 # FrontierBody 契约
# 造世界 → 冻结 π rollout → evidence_pack → agent_gate_cite → derive_facts
```

**它能回答一个不需要 GPU 的关键问题**：*诊断课程真的比随机课程好吗？*
栅格里"重训"可用冻结策略的参数扫描代替 GRPO。

**已知边界（卡 37 已证实，别重复踩）**：
**栅格里没有物体类别和房间类型 ⇒ Agent 只能长出 `geometric` / `reward` 旋钮，长不出语义旋钮。**
所以栅格线**只能做对照臂**，语义机制必须在 RoboTHOR / UE 上做。

---

# 交付纪律（每一轮）

```bash
python3 -m tools.stage_a.merge_guard --mine code/tools/stage_a --theirs <对方副本>
python3 -m tools.stage_a.pack_receipt --manifest <清单> --root "$WORK" \
  --blocked "$WORK/blocked.txt" --extra "$WORK/receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir code/tools/stage_a \
  --out "$WORK/receipt_$(date +%m%d).tar.gz"
```

**`pack_receipt` 是唯一的打包方式**（闸门在打包那一刻跑，杜绝"闸门读旧产物" —— 卡 34/35/36 连中三次）。
打完把 tar **复制进 `receipts/_tarballs/` 并 git commit**。

**顺序不能变**：`agent_gate_cite` → `derive_facts` → `pack_receipt`。
（卡 37 出现过闸门比机制文件早 33 分钟。）
