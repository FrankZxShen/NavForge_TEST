# Ubuntu 执行卡 · 第二十一张 · 2026-08-05

> **卡 20 把生成器打通了（Holodeck 8 min/场景，比 Infinigen 快 22 倍）。
> 现在整条闭环只剩一个路障：AI2-THOR 起不来。这张卡就是去撬它。**
>
> **新的全项目规矩（PI 2026-08-05）**：**任何进入模型上下文的文本一律英文。**
> 代码注释、执行卡、周志仍用中文；**prompt 不行**。已在 `evidence_pack_stale.py` 改完，
> 并且**自测里加了机器检查**（prompt 里出现任何中日韩字符就 FAIL）。
>
> **禁止**：key 进任何文件；放量生成；放量训练；动 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export HOLODECK_ROOT=<Holodeck 仓库路径>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 卡 20 的账（三条结论，都已定案）

## ① Holodeck 通了，而且够快

```
5/5 成功 ｜ 首场景 16 min（含一次性资产缓存）｜ 之后 7–9 min/场景
面积 94 ± 14 m²（CV 0.15）｜ 类别并集 153 ｜ 每场景 44–65 类 ⇒ **不是雷同**
```

**房间数恒为 6 不是缺陷，是"query 真的控制了拓扑"的证据**——那条 query 就写了
两卧 + 厨房 + 卫生间 + 走廊。**Agent 要指挥的东西，Holodeck 听得懂。**

**8 分钟 vs 论文 3 分钟的差，日志里能直接看出来，四条：**

| 原因 | 证据 | 该不该省 |
|---|---|---|
| **6 个房间**（论文那个数是单房间量级） | 日志里 6 次 `AI: Selecting objects for ...`，≥13 次 LLM 调用 | ❌ 多房间拓扑正是我们要的 |
| **DFS 兜底求解器在超时** | `Time limit reached. / Time taken: 5.0066…` | ✅ **Gurobi 有免费学术授权** → 换回 `--use_milp True` |
| 每场景 67–212 件物体，逐个 `CreateRuntimeAsset` | 满屏 `Last Action: CreateRuntimeAsset` | ✅ 砍 `objects_on_top` 的小摆件 |
| 适配器裸 urllib、无连接复用、`retries=3` | `holodeck_deepseek.patch` | ✅ 加连接复用 |

> **但这三条"可省"现在一分钟都别花。** 8 min/场景 × 16 路并发 ⇒ 1000 场景约 8 小时，
> **够用了**。等闭环通了再优化。

## ② Infinigen 的降本问题**结案：修不好**

```
solve_large   44.4%  ← 必须留（落地大家具＝障碍＋地标）
solve_medium  22.8%  ← 必须留
populate_assets 18.4% ← 有风险
solve_small   12.4%  ← 唯一能安全砍的
其余 15 个阶段合计 < 2%
```

**最优配置就一行**（`solve_small_enabled=False`，193.5 → 169.6 min），**仍是 Holodeck 的 21 倍。**
我那份 gin 里关的相机/光照/装饰**加起来省不到 2 分钟**——我猜"相机贵"，猜错了，
`pose_cameras` 耗时是 0。

**安全档失败是好事**：`ValueError: violations={'lighting': 1}` ——
是我把 `solve_steps_large` 从 100 砍到 40，求解器 40 步内满足不了硬约束，
**于是 `abort_unsatisfied_large=True` 让它当场崩了，而不是悄悄返回一个没灯的房子。**
**闸门第一次在事故发生前拦住了。**

## ③ 训练数据的契约查清了，而且有个好消息

```
data_loader.py:64   if "CG-DATA" in data_path: return NavDataset(...)
                    ⇒ prompt_key/image_key 那套**根本没用上**
nav_dataset.py      eps_<scene>/seed_<n>/seed_<n>.json
                                        /point_<i>/point_<i>.png / _120.png / _-120.png
```

**训练任务不是"预测下一步动作"，是四选一**（`nav_dataset.py:196-243`）：

| 图 | 是什么 |
|---|---|
| **正确答案** | `point_Y.png`（第 Y 个采样点的正前视图） |
| 干扰 1 / 2 | 同一点转 ±120° |
| **干扰 3** | **同一条轨迹上更早的点 `point_Z`（Z < Y）** |

> ★ **干扰 3 就是"看着像但其实还没到"的地方——而那正是我们的语义 decoy 造出来的东西。**
> 旋钮制造的失败轨迹，**天生就是这个训练任务要的强难例**。不需要另造一套数据格式。

---

# T0 · Agent prompt 全部改英文（零算力）

随卡附带改好的 `evidence_pack_stale.py`：`HARD_RULES` / `target_question` /
`background` / `to_markdown()` 全部英文，并加了一条硬规则
`"Answer in English. Output a single JSON object and nothing else."`

**而且自测里加了机器检查**——prompt 载荷里出现任何中日韩字符直接 FAIL：

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.evidence_pack_stale --selftest      # 应 10/10 PASS
```

- [ ] 10/10，其中 `★ prompt 全英文` 那条 PASS
- [ ] 在 `tools/stage_a/a3_protocol.md` §1 加一条红线：
      **G4 · 任何进入模型上下文的文本一律英文**（卡 18/19 那两段内联 system prompt 同步改）

---

# T1 · 撬开 AI2-THOR（**唯一路障，最高优先级**）

线索是对齐的：

```
Holodeck constants.py :  THOR_COMMIT_ID = "3213d486cd09bcbafce33561997355983bdf8d1a"
本机已有的构建        :  thor-Linux64-3213d486...            ← 完全匹配
卡 20 试的            :  commit_id=8524eadda...              ← ai2thor 自带默认，无 Linux 构建
```

**我的判断是起法不对，不是版本不对。** 对 ProcTHOR 式程序化房子，规范流程是**两步**：

```python
c = Controller(commit_id=THOR_COMMIT_ID, scene="Procedural", ...)  # 先起空的程序化场景
c.step(action="CreateHouse", house=house_json)                      # 再把房子塞进去
```

而不是 `Controller(scene=house_json)` 一步到位。

随卡附带 `thor_render_poses.py`，`--probe` 会**按顺序试四种起法并报告哪种成功**：

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.thor_render_poses --selftest          # 应 6/6 PASS（不依赖 ai2thor）

export THOR_COMMIT_ID="3213d486cd09bcbafce33561997355983bdf8d1a"
export THOR_LOCAL_BUILD=<thor-Linux64-3213d486… 的可执行文件路径>
HOUSE=$(ls "$NAVFORGE_WORK"/holodeck_5/scene_1/**/*.json | head -1)

xvfb-run -a conda run --no-capture-output -n holodeck \
  python -m tools.stage_a.thor_render_poses --probe --house "$HOUSE" \
  2>&1 | tee "$NAVFORGE_WORK/thor_probe.txt"
```

四种起法：`procedural+CreateHouse(commit_id)` → `scene=dict(commit_id)` →
`procedural+CreateHouse(local_executable_path)` → `procedural+CreateHouse(默认版本)`。

- [ ] **哪一种成功** —— 这一行写进回执
- [ ] 四种全失败 ⇒ **别改 SAGE、别改 Holodeck**，去仓库里
      `grep -rn "Controller(" ai2holodeck/`，**把它自己那行原样抄过来**
      （它在生成过程中天天用这个相机，一定能起），把那几行贴回来

## 起得来之后：直接渲成 SAGE 目录

```bash
xvfb-run -a conda run --no-capture-output -n holodeck \
  python -m tools.stage_a.thor_render_poses --render \
  --house "$HOUSE" --scene-id holo_1 --seed 0 --n-points 8 \
  --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  2>&1 | tee "$NAVFORGE_WORK/thor_render.txt"
```

> ⚠ **目录名必须含 `CG-DATA`** —— `data_loader.py:64` 靠这个字符串决定走
> `NavDataset` 还是走通用的 `RLHFDataset`。脚本会替你挡这个错。

文件命名**逐字对齐** `process_HM3D_data.py:729-731` 那个反直觉的映射：
转 **−120°** 存成 `_120.png`，转 **+120°** 存成 `_-120.png`。自测里钉死了这一条。

- [ ] **`ms/帧`**（配上 8 min/场景，放量预算就是算出来的）
- [ ] `eps_holo_1/seed_0/` 目录树与 `nav_dataset.py` 期望的一致

---

# T2 · 训练脚本冒烟（与 T1 并行，只要 GPU 窗口）

不追求训出好策略，**只追求脚本能起来、吃得下数据、走几十步**。

```bash
cd "$NAVFORGE_REPO/SAGE/Evolution"
conda create -n sage python=3.10 -y && conda activate sage && pip install -e .
python -c "import verl, torch; print('verl ok', torch.__version__, torch.cuda.device_count(), 'GPU')"

CUDA_VISIBLE_DEVICES=0,1 python3 -m verl.trainer.main \
  config=examples/config_low_mem_mixed.yaml \
  data.train_files=<一份现成的 CG-DATA 目录> \
  data.usage_ratio=0.01 trainer.n_gpus_per_node=2 trainer.total_epochs=1 \
  2>&1 | tee "$NAVFORGE_WORK/sage_train_smoke.log"
```

- [ ] `verl` 能 import、看得到 2 张 H100
- [ ] **Qwen3-VL-2B 权重从哪来、下了没有**（没有的话这是第 0 步）
- [ ] 能走过若干 step（**贴回前 50 行**）／每 step 耗时／显存
- [ ] 起不来把报错原样回传，**别自己改 SAGE**

> ⚠ 本卡唯一动 GPU 的地方，**只跑几十步**。放量训练须 PI 明确拍板（红线）。

---

# T3 · Holodeck 放量预演（决定预算，不放量）

```bash
# ① 并发上限：2 / 4 / 8 路同时跑，看内存、GPU、有没有互相拖垮
# ② token 账：适配器现在不记 usage，加 3 行把 response 里的 usage 落盘
```

- [ ] **并发上限**（几路同时跑不炸）＋ 每路的 wall time 变化
- [ ] **每场景的 DeepSeek 调用次数与 token**（我从日志数出来至少 13 次，回执之前估的 3–5 次偏低）
- [ ] 由此算出：**1000 个场景要多久、多少钱**
- [ ] ⚠ 这一步只量不跑量；**最多同时开 8 路、总共不超过 16 个场景**

---

# T4 · Infinigen 可控性（副线，后台低优先）

降本已结案，但**"Agent 能不能指挥 Infinigen"还没答**。用**默认配置**（不降本）
+ 自定义 decoy 约束 + `abort_unsatisfied_large=True`，跑 **1** 个场景。

约束写在 `infinigen_examples/constraints/home.py` 的 `home_furniture_constraints()` 里，
词表见 `infinigen/core/constraints/constraint_language/__init__.py`：
decoy = **两房贴着（`shared_length > 0`）但不连通（`Traverse().count() == 0`）**。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.verify_infinigen_spec --selftest      # 应 6/6 PASS
# 生成 1 个场景（默认配置 + 自定义约束）后抽 CSV，再：
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.verify_infinigen_spec --spec decoy \
  --geom "$NAVFORGE_OUT/geom_inf52.csv" --walls "$NAVFORGE_OUT/wall_boxes_inf52.csv" \
  --furn "$NAVFORGE_OUT/furniture_obst_inf52.csv" --min-ratio 1.5
```

- [ ] 求解器**接不接受**自定义约束（有没有 abort）
- [ ] **生成的房子真的满足吗**（`n_decoy_pairs ≥ 1`）——这一步与求解器零共享代码
- [ ] 加硬约束后多花多少时间
- [ ] ⇒ 一句话：**Infinigen 可不可控**

---

# T5 · 周志

```markdown
### 33.45 · Holodeck 通了；8 min 不是异常，是配置该有的数
5/5 成功、7–9 min/场景、CV 0.15、类别并集 153 ⇒ 多样性真实。
与论文 ~3 min 的差有四个来源，日志直接可查：6 房间（≥13 次 LLM 调用）／
DFS 兜底求解器超时（`Time limit reached / 5.0066s`）／每场景 67–212 件物体逐个
`CreateRuntimeAsset`／适配器裸 urllib 无连接复用。
**前一条不该省（多房间正是我们要的），后三条能省但现在别花时间**——
8 min × 16 路并发 ⇒ 1000 场景约 8 h，够用。

### 33.46 · Infinigen 降本结案：87% 的成本在"必须留"的阶段上
solve_large 44.4% + solve_medium 22.8% 是导航障碍与语义地标的来源，动不得；
可安全砍的只有 solve_small（12.4%）。最优配置一行，193.5 → 169.6 min，仍是 Holodeck 的 21 倍。
⚠ 我在卡 20 猜"相机很贵"，**猜错了**：`pose_cameras` 实测耗时 0。
⚠ 安全档失败（`violations={'lighting':1}`）是 `abort_unsatisfied_large=True` 起了作用——
**闸门第一次在事故发生前拦住**，而不是事后才发现拿到了不满足约束的场景。

### 33.47 · SAGE 的训练任务是"四选一"，而我们的 decoy 正好造它要的难例
`data_loader.py:64` 用 `"CG-DATA" in data_path` 分流到 `NavDataset`；
`nav_dataset.py:196-243` 把样本拼成四选一：正确答案 = point_Y 正前视图，
干扰 = 同点 ±120° **＋ 同轨迹上更早的 point_Z（Z<Y）**。
⇒ **"看着像但其实还没到"的点就是强干扰项，而那正是语义 decoy 造出来的东西。**
旋钮产出的失败轨迹天生是训练素材，不需要另造格式。
```

**idea.md 回写**：`§9.1 ⑥` 补"训练数据契约已查清（NavDataset，四选一）"；
`§9.3` 语义 decoy 行补一句"与 SAGE 训练任务的难例结构同构"。

---

# 回执格式

```markdown
## 执行卡 21 · 回执

### T0 · 英文 prompt
- evidence_pack_stale --selftest = （应 10/10，含"prompt 全英文"）
- a3_protocol.md 已加 G4 红线 = ／ 卡 18/19 的内联 prompt 已改英文 =

### T1 · AI2-THOR（关键路径）
- thor_render_poses --selftest = （应 6/6）
- **哪一种起法成功 =** ／ 可达点数 = ／ 起动耗时 =
- 四种全失败 ⇒ Holodeck 自己的 `Controller(...)` 那几行原样贴回
- 渲染：**ms/帧 =** ／ 目录树是否与 nav_dataset 期望一致 =

### T2 · 训练冒烟
- verl import = ／ GPU 数 = ／ **Qwen3-VL-2B 权重有没有** =
- 能否起训 = ／ 每 step 耗时 = ／ 显存 = ／ 前 50 行日志

### T3 · Holodeck 预演
- 并发上限 = ／ 每场景调用次数与 token = ／ **1000 场景的时间与钱** =

### T4 · Infinigen 可控性
- verify --selftest = ／ 求解器是否接受 = ／ **n_decoy_pairs =** ／ 多花多少时间
- **一句话：可不可控** =

### T5 · 周志 §33.45–33.47 / idea diff

### 打包：grep 'sk-' / 大小 / sha256
```

---

# 本卡不做的事

- ❌ 不写完整的 SAGE 导出器（T1 只产一个场景的目录；补 `eqa`/`answer`/`*_experience` 是卡 22）
- ❌ 不放量生成（Holodeck ≤16 个场景、Infinigen 1 个）
- ❌ 不放量训练（只冒烟几十步）
- ❌ **不改 SAGE / 不改 Holodeck 的源码**（起不来就把它自己的调用贴回来）
- ❌ 不碰 a3''（Agent 那条线仍挂起，T0 只是把 prompt 语言改对）
- ❌ 不动 `group_of` / 冻结先验表 / 任何统计口径
- ⚠ 四种起法全失败 ／ `ms/帧` 高到离谱 ／ 任一 `--selftest` 不全 PASS
  —— 任一出现就**停下报告**

---

*关联：`SAGE/Evolution/verl/utils/nav_dataset.py`（训练样本构造）、
`SAGE/Evolution/verl/trainer/data_loader.py:64`（CG-DATA 分流）、
`SAGE/process_HM3D_data.py:729-731`（文件命名映射）、
`UBUNTU_RUN_CARD_20_2026-08-05.md`、`logs/idea.md` §9.1⑥ / §9.3。*
