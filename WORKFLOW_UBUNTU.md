# WORKFLOW · Ubuntu（训练服务）· Agent 可执行

> ## ⚠ 先读这一段（2026-08-13 补注）
>
> **本文写于 2026-08-10 Ubuntu 掉线当天，其后卡 41 / 43 / 44 推翻了其中三条。**
> 遇到冲突时，**以 `HANDOFF_UBUNTU_2026-08-12.md` 为准**，不以本文为准：
>
> | 本文哪里 | 写的 | 已被推翻为 |
> |---|---|---|
> | B0.5 表 | ProcTHOR-10k「已判 verdict D，默认不要」 | **卡 41 证伪** —— stock `ai2thor 5.0.0` + `prior.load_dataset` 直接可用 |
> | B0.6 表 | Holodeck「生成器已崩，造不出来了」 | **卡 43/44 + 农场造出 77 栋**，全在上传包里 |
> | 卷首 | 「Ubuntu **只做一件事**：GRPO 训 π」 | HANDOFF 另派了**渲 CG-DATA + 失败归因 + 回传 recipe** |
>
> 外部依赖（Holodeck / objathor / CLIP / SBERT / THOR commit）的确切版本与装法，
> **一律看 `SETUP_EXTERNAL.md`**，本文 B0 只讲仓库自身。
>
> 三机分工见 `GOALS.md`。**Ubuntu 掉线挡的是训练那一格，采数与诊断在 mac。**
>
> 本文同时包含 **B0 从零 bootstrap**（换新机器时用）。

---

# B0 · 从零 bootstrap（新机器 / Ubuntu 重装）

## B0.1 硬件下限

```
Linux x86_64 ｜ NVIDIA **≥40 GB 显存**（卡 36 在 40 GB A100 上勉强，卡 37 用 2 卡）
磁盘 ≥200 GB ｜ 内存 ≥64 GB
```

## B0.2 环境（**照 SAGE README 的 pin，别自己挑更新的版本**）

```bash
# ① 训练环境（SAGE / verl / GRPO）
conda create -n szxnzero python=3.9 -y && conda activate szxnzero
# habitat-sim 0.2.5 + py3.9 是 SAGE 的 pin，不要升
pip install -r $NAVFORGE/SAGE/Evolution/requirements.txt     # ★ 注意是 Evolution/ 下面
                                                             #   $NAVFORGE/SAGE/requirements.txt 不存在

# ② 渲染环境（只有需要在本机渲 CG-DATA 时才建；和 ① 分开，别混）
conda create -n thor-render python=3.10 -y && conda activate thor-render
pip install -r $NAVFORGE/requirements-thor-env.txt
```

**要加载上传包里那 77 栋 Holodeck 房子，`ai2thor` 必须是特定 commit，不是 5.0.0。**
装法与三条加载约定见 `SETUP_EXTERNAL.md` §2；实测跑通的完整版本快照在 `envs/*.freeze.txt`。

## B0.3 拷什么过来

**① 整个仓库**（约 150 MB，含 code / cards / receipts / SAGE / envs / patches）。

**② `navforge_upload_2026-08-13.tar.gz`（462 MB）—— 单独 scp，不在 git 里。**

```
77 栋 Holodeck 场景 + 1073 个 Objaverse 资产 + 失败聚类 + 生成账本
sha256  271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555
```

**这个包不可重建** —— 重生成要 23 GB objathor + LLM 调用 + 一整晚，且结果不同。
收到先 `python -m tools.scene_pack check --pack .`（几秒，期望 77 scenes / 0 missing）。

RoboTHOR 场景随 ai2thor 自动下载，Qwen 权重从 HF/ModelScope 拉，都不用拷。

```bash
export NAVFORGE=/path/to/navforge
export SAGE_ROOT=$NAVFORGE/SAGE
export WORK=/path/to/navforge_work
export CORPUS=$WORK/corpus
mkdir -p $WORK
```

## B0.4 冒烟（**不过就别往下走**）

```bash
cd $NAVFORGE/code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
```

**基线：≥30 个 PASS。** 低于这个说明环境不对。

## B0.5 自动下载的体积

| 资产 | 体积 | 何时拉 |
|---|---|---|
| ai2thor Unity 构建 | ~3–5 GB | 首次 `Controller()`（**每个 commit 各一份**） |
| Qwen3-VL-2B-Instruct | ~4 GB | 首次训练 |
| ProcTHOR-10k | ~500 MB | `prior.load_dataset("procthor-10k")` —— **可用**，见下 |

> ⚠ **本表原写「ProcTHOR-10k 已判 verdict D，默认不要」，那是错的。**
> 卡 41 在 mac 上实测：stock `ai2thor 5.0.0` + `prior.load_dataset` 直接通，
> schema 已是 1.0.0、2541 个可达点、`objectType == Undefined` 计数为 **0**。
> ProcTHOR 现在是**几何底座对照组**（对比 Holodeck 的语义房型），不是废弃项。

## B0.6 已知丢失、不可重下的

| 资产 | 能否重建 |
|---|---|
| CG-DATA-RT 910/442 + 2497 张图 | ✅ mac 重渲，约 2.5 h |
| checkpoint `global_step_20` | ✅ 重训 |
| corpus 里 172 栋 ProcTHOR JSON | ✅ `prior.load_dataset` 重下 |
| ~~corpus 里 5 栋 Holodeck 房子~~ | ✅ **已作废** —— 见下 |
| `c30_houses` 16 栋 | ❌ 卡 34 已确认永久丢失 |
| **上传包那 77 栋 + 1073 资产** | ⚠ 技术上可重生成，但**要 23 GB objathor + LLM + 一整晚，且结果不同** ⇒ 当作不可重建，务必留档 |

> ⚠ **本表原写 Holodeck「生成器已崩，造不出来了」，那是错的** ——
> 那是 Ubuntu 上的环境问题，不是 Holodeck 的问题。
> **卡 43 造了 22 栋，卡 44 造了 14 栋，农场又造了 55 栋，合计 77 栋，全在上传包里。**
> mac 上 Holodeck 完全可用，装法见 `SETUP_EXTERNAL.md` §1。

---

# B1 · 收数据（mac → Ubuntu）

```bash
tar xzf cgdata_MMDD.tar.gz -C $WORK
shasum -a 256 cgdata_MMDD.tar.gz          # 和 mac 报的对上
```

**收下之后先自己验一遍，不许信 mac 的结论**（`derive_facts` 的产物也一起传过来了）：

```bash
python -m tools.stage_a.derive_facts split --index "$WORK/split_index.jsonl" \
  --out "$WORK/split_facts_ubuntu.json"
diff <(jq -S . $WORK/split_facts.json) <(jq -S . $WORK/split_facts_ubuntu.json)
```

**四条不满足就退回 mac，不要开训**：

| 键 | 要求 | 为什么 |
|---|---|---|
| `disjoint` | **1** | train/val 共用房子 ⇒ val 只测记忆 |
| `n_val_houses` | **> 0** | 空真不算过（卡 37 出现过 `n_val_houses:0` 却判 `disjoint:1`） |
| `goal_balance_ok` | **1** | 目标恒定 ⇒ 模型不必读问题，任务退化 |
| `contradictions` | **`[]`** | — |

⚠ 目录名**必须含 `CG-DATA`** —— `data_loader.py:64` 靠这个字符串分流到 `NavDataset`，
不含就走错读取器，**照样吐样本、一条不少**，但全是错的。

---

# B2 · 训练（**Ubuntu 唯一的活**）

## B2.1 已知能跑的配置

```
模型      Qwen3-VL-2B-Instruct
算法      GRPO（verl）
reward    SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n **≥ 4**        temperature 1.0        n_gpus 2
```

**卡 37 实测**：20 步、`format = 1.0`（每一步）、checkpoint 每 5 步存一次。

## B2.2 `rollout.n ≥ 4` 是红线，不许为了省显存降

GRPO 的优势是**组内**算的。`n=2` 时一组只有两条轨迹，优势非 +1 即 −1，
梯度基本是噪声 —— **那不叫训练**。真跑不动就减 batch、减步数，**别减 n**。

## B2.3 显存不够时的顺序（卡 37 验证过的方向）

**VL 模型的显存大头是图像 token，不是 rollout 条数。** 一条样本 4 张 512×512
≈ 几千 visual token，2B 的权重反而是小头。所以：

| # | 动作 |
|---|---|
| 1 | **压 `max_pixels` 到 `256*28*28`**（大头在这，通常一步到位） |
| 2 | `actor_rollout_ref.rollout.gpu_memory_utilization=0.3`（vLLM 默认预占 0.6） |
| 3 | `actor.fsdp_config.param_offload=True optimizer_offload=True` |
| 4 | `dtype=bfloat16` |
| 5 | LoRA（最后一招） |

**优先照 SAGE 自己的 `run_*.sh` 抄参数** —— 那套是已知能跑的。

## B2.4 训练日志纪律

`train_log.json` 的 **`steps_completed` 必须从 verl 的真实输出取，不许手写**。

> 卡 36 手写了 `steps_completed: 0`，而实际 checkpoint 是 `global_step_68`
> —— 两边对着一个假数字讨论了整整一轮。

顶层给出（不要埋在 `observations` 里，闸门读不到）：

```json
{"steps_completed": 20, "status": "COMPLETED",
 "config": {"rollout_n": 4, "global_batch_size": 32, "n_gpus": 2},
 "results": {"step_20": {"format": 1.0, "accuracy": 0.0}},
 "checkpoint_dir": "..."}
```

---

# B3 · 回传（Ubuntu → mac）

```bash
# 只传权重，不传优化器状态（4 GB vs 50 GB）
tar czf ckpt_$(date +%m%d).tar.gz -C $CKPT_DIR/global_step_N <权重文件>
shasum -a 256 ckpt_*.tar.gz
```

**同时回传并进 git 的（小文件，必须）**：

```
train_log.json ｜ verl stdout 日志尾部 ｜ 用的配置文件
```

⚠ **2026-08-10 事故的直接教训**：Ubuntu 上只放**可再生**的中间物（图、优化器状态）。
**任何"结论性产物"当天回传 mac 并 commit。** 那次掉线前，corpus / CG-DATA / checkpoint
一份都没回传过。

---

# B4 · 可选：Ubuntu 也做采数（THOR 后端）

mac 上后端都装不起来时，A 段挪过来。**照 `WORKFLOW_MAC.md` 的 A 段做，一字不改**，
特别是那五条渲染约定（FOV=120 / 512 / 三视角命名逐字 / sensor 1.5 m / 目录含 `CG-DATA`）。

**THOR 在 Ubuntu 上不稳定（每 1–2 个 scene 挂）的应对**：

- **一个场景一个进程，跑完 `controller.stop()` 后退出**，外面 shell 循环调度、失败重试
  —— 别用长驻 Controller 反复 `reset`，那有已知内存泄漏
- **渲染和训练不要同时占 GPU**（vLLM 默认预占一大半 VRAM，很可能是主因）
- 崩了就看 **stderr + 退出码 + `dmesg | tail`**（OOM killer 有痕迹）
- 顺手查 `/dev/shm` 大小和残留的 `thor-Linux64-*` 僵尸进程

---

# B5 · SPEAR + Infinigen 干预后端（**内环的第二条腿，不是外环备胎**）

按 `GOALS.md` D10-a 修订版：内环是**配对干预**，有**两个对等后端**，
**谁先通谁当主力，另一个当增量实验臂**。

| | THOR | **SPEAR + Infinigen** |
|---|---|---|
| 底座 | RoboTHOR 60+15 栋内置场景 | **Infinigen 参数化生成**的场景池 |
| **房型可控** | ❌ 造不出"两卧一卫" | ✅ **S2 spec 要的就是这个** |
| Ubuntu 上已验证 | 卡 36/37 跑通一整轮 | W26/W29 平台层 8/8、navmesh 1500/1500 |

**⚠ "不从零生成"≠"不用生成器"。** Infinigen 的角色是
**一次性造出底座场景池**（50–80 栋，4 路并行跑一晚），之后所有干预都在其上做，秒级。
生成是**一次性成本**，不在循环里 —— 这一点我在卡 38B 之前算错过一次。

## B5.1 三件已查明的事（开工前先看，别重找）

1. `ue_bridge.py:75` 的 `self._hfov` **赋了值但全文件没用过** —— 这是 EXP-022 实测
   FOV=**73.7°**≠90° 的根因。要在 `align_camera_with_viewport()` **之后**显式设三个
   capture 组件的 `FOVAngle=120` 并**读回验证**（写进去 ≠ 生效）。
2. `_spawn_blockers()`（`:104`）**已经能 spawn 带碰撞、影响导航的 actor**，
   且 `__init__` 是**先 spawn 再 build navmesh**（`:83-84`）
   ⇒ **不需要动态重建 navmesh**。这是 SPEAR 后端相对 THOR 的一个便利。
3. `get_semantic_objects()`（`:480`）读的是磁盘上的静态 `geom_<scene>.csv`，
   **不是活场景** ⇒ spawn 的物体一定不在里面，得自己追加 registry。

## B5.2 执行顺序

```bash
# ① 冒烟八条（含上面三件）
#    详见 cards/UBUNTU_RUN_CARD_38A_2026-08-10.md
# ② Infinigen 底座场景池，后台跑一晚
#    详见 cards/UBUNTU_RUN_CARD_38B_2026-08-10.md
python -m tools.stage_a.ue_scene_health --out-dir "$WORK/inf_out" --selftest      # 9/9
python -m tools.stage_a.ue_scene_health --out-dir "$WORK/inf_out" \
  --corpus "$CORPUS" --tag-prefix inf_scenes --out "$WORK/inf_health.json"
# ③ ★ 干预契约验收 —— 和 THOR 后端共用同一套十条
python -m tools.stage_a.intervene_api --backend spear --scene <tag> \
  --conformance --out "$WORK/conformance_spear.json"
```

**十条里两条带 ★ 是决定性的**：`spawned_in_semantics`（spawn 的物体下游看不看得见）
与 `intervention_changes_geodesic`（干预改不改变可达性）。**这两条不过，
干预是装饰，该后端不可用作内环。**

⚠ **Infinigen 场景入库前必过 `ue_scene_health`**（9/9 自测）。它专挡 W26-005d 那个病：
*可导航点落在 z=0.67–3.07 m 的家具台面上、不是 z≈0 主地板* ——
那种场景**什么都不报错、图也渲得出来，只是机器人在台面上走路**。

# B6 · 外环（真·从零生成）

OOD layout / OOD asset / **跨仿真迁移**（在 A 基座训、到 B 基座测）。
**这里"脏"恰恰是优点** —— 你要的就是世界在一千个维度上都不同。
支撑 `C3` 跨基座外部效度 与 `C4` 的一臂。**排在 ②③ 两个数之后做。**

---

# 交付纪律（和 mac 完全一致）

```bash
python -m tools.stage_a.merge_guard --mine code/tools/stage_a --theirs <对方副本>
python -m tools.stage_a.pack_receipt --manifest <清单> --root "$WORK" \
  --blocked "$WORK/blocked.txt" --extra "$WORK/receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir code/tools/stage_a \
  --out "$WORK/receipt_$(date +%m%d).tar.gz"
```

**顺序**：`agent_gate_cite` → `derive_facts` → `pack_receipt`，**不能变**。
`pack_receipt` 会在打包那一刻跑闸门并核对文件指纹 —— 这是为了根治
"闸门读旧产物"（卡 34/35/36 连中三次）。

**回执 tar 一律回传 mac，放进 `receipts/_tarballs/` 并 commit。**
