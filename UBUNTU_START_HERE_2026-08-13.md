# NavForge · Ubuntu 执行指令 · 2026-08-13

> **读者是在 Ubuntu 上干活的 Agent。本文自包含，从上往下做即可。**
>
> 你接的是 mac 侧刚完成的工作。mac 已经造好 **77 栋 Holodeck 场景**并提炼出失败原因。
> **你要做的是：渲训练数据 → 训 π → 训后诊断 → 回传新的 scene_recipe。**
>
> **不要从卡 37 重做。** 卡 37 那四轮训练是在坏数据上跑的、已作废；
> 下面第 5、8 步就是堵那些缺陷的，照做即可，不用回溯。

## 目录

```
0   环境变量
1   更新仓库
2   冒烟（≥30 PASS）
3   解包验包
4   两个 conda 环境
5   ★ 打 SAGE 补丁          ← 不做后面全白干
6   房子入库
7.0 ★★ 先让 Vulkan 起来      ← A100 机器必读；两小时修不好走 mac 兜底
7   渲 CG-DATA               ← 主要工作量 3–5 h
8   ★ 闸门                   ← 不过不许开训
9   训练
10  训后诊断 + 闭环          ← 这才是要的东西
11  回执
    红线
    附：三条最常踩的坑
```

---

## 0 · 环境变量（先设，后面全用）

```bash
export NAVFORGE=/path/to/navforge
export WORK=$NAVFORGE/../navforge_work
export CORPUS=$WORK/corpus
export SAGE_ROOT=$NAVFORGE/SAGE
export PACK_TAR=/path/to/nav_data/data/navforge_upload_2026-08-13.tar.gz
mkdir -p $WORK
```

---

## 1 · 更新仓库

```bash
cd $NAVFORGE
git fetch origin
git checkout navforge/full-snapshot-2026-08-13
git pull --ff-only origin navforge/full-snapshot-2026-08-13
git log --oneline -3        # 顶上应有 "补齐异机复现所缺"
```

**先读这三份，不要跳：**

| 文件 | 为什么 |
|---|---|
| `SETUP_EXTERNAL.md` | 外部依赖全部版本与装法（Holodeck / objathor / CLIP / THOR commit / key） |
| `HANDOFF_UBUNTU_2026-08-12.md` | 8 张卡踩过的坑 |
| `WORKFLOW_UBUNTU.md` | ⚠ 卷首有补注。**与 HANDOFF 冲突时以 HANDOFF 为准** |

---

## 2 · 冒烟（不装依赖就该过）

```bash
cd $NAVFORGE/code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python3 -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
```

**基线 ≥30 PASS**（mac 裸 python3 实测 31/44）。
低于 30 说明仓库不完整，**停下来报告**。
失败的十来个是依赖门槛（scipy / ai2thor / prior），装完环境会变绿。

---

## 3 · 解包验包

```bash
sha256sum $PACK_TAR
#   期望 271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555

tar xzf $PACK_TAR -C $WORK
cd $WORK/navforge_upload && python -m tools.scene_pack check --pack .
#   期望 PASS · 77 scenes · 1073 assets · 0 missing · 0 tampered
```

**不过就停，不要自己补资产。**

### 包里有什么

```
scenes/     77 个场景 JSON        ← 房子的全部信息，纯文本
assets/     1073 个 Objaverse 资产（491.7 MB）
manifest.json                     ← 场景↔资产映射 + 每栋 sha256
c43/c44_failure_clusters.json     ← ★ 失败原因 + scene_recipe 原文（科学产物）
farm_ledger.jsonl                 ← 每栋是为哪条 recipe 造的、成功还是失败
HANDOFF_UBUNTU_2026-08-12.md
tools/scene_pack.py               ← check 用
```

**每栋房子都带着"它是为哪条失败原因造的"这个标签**（`query` 字段）。
这是和现成 ProcTHOR 的唯一区别，也是这批数据的价值所在。

---

## 4 · 两个 conda 环境（别混装）

```bash
# ① 渲染
conda create -n thor-render python=3.10 -y && conda activate thor-render
pip install -r $NAVFORGE/requirements-thor-env.txt
pip uninstall -y ai2thor
pip install --extra-index-url https://ai2thor-pypi.allenai.org \
    ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897

# ② 训练
conda create -n szxnzero python=3.9 -y && conda activate szxnzero
pip install -r $NAVFORGE/SAGE/Evolution/requirements.txt      # ★ 是 Evolution/ 下面
```

**`ai2thor 5.0.0` 加载不了这 77 栋**，必须是上面那个 commit build。
两者装同一个 env 会互相覆盖。完整版本表见 `SETUP_EXTERNAL.md`。

```bash
apt install -y libvulkan1 vulkan-tools        # CloudRendering 要 Vulkan
```

**`8524eadd` 在 Linux 上只有 CloudRendering（Vulkan）构建，没有 GL 构建** ——
所以 Vulkan 不是可选项。**接着做 §7.0，不要等到开渲才发现起不来。**

---

## 5 · ★ 打 SAGE 补丁（不做后面全白干）

```bash
cd $NAVFORGE
git apply patches/0001-sage-navdataset-global-choice-index.patch
grep -n "choice_index" SAGE/Evolution/verl/utils/nav_dataset.py | head
```

原代码先 `random.shuffle(candidates)`，**随后按 Frontier/Memory 分组并各自
`enumerate` 重新从 0 编号** —— 答案若是该组唯一成员就**恒为 Image 0**，
shuffle 被完全抹掉。

卡 37 实据：`ground_truth` 只有两种取值，两个 `lift_given_category` 都是 **0.0**
⇒ **"选哪个 frontier"这件事等于没在训**，四轮训练结论因此全部作废。

PI 2026-08-11 已批准该补丁。

---

## 6 · 房子入库

```bash
python -m tools.stage_a.corpus --root $CORPUS add \
    $WORK/navforge_upload/scenes/*.json --tag hd77
python -m tools.stage_a.corpus --root $CORPUS verify
python -m tools.stage_a.corpus --root $CORPUS list --tag hd77 | wc -l    # 期望 77
```

**房子只从 `corpus list` 取，不许直接 glob 目录。**

`house_id` 必须是语料库真哈希 —— 卡 37 有 360 条 rollout 的 `house_id` 是
`MD5("")` = `d41d8cd98f00`，**语料库反查整个断掉**。
取不到就报错，**不许 hash 空串或路径**。

---

## 7 · 渲 CG-DATA（主要工作量，估 3–5 h）

### 7.0 · ★★ 先让 Vulkan 起来（A100 机器必读，**别跳**）

> **背景**：有人报"A100（GA100）是纯计算卡，硬件层面不支持 Vulkan/OpenGL 图形，
> 所以渲不了"。**这个判断是错的，而且被本项目自己的回执直接否掉。**
> 下面按顺序做，**最多花两小时**，超时走 §7.0.5 的 mac 兜底。

#### ① 事实一：`8524eadd` 只有 CloudRendering 构建，没有 GL 构建

2026-08-13 实测 S3（S3 对未发布的 key 返 403 而非 404，所以 **403 = 没发布过**）：

```
                          CloudRendering        Linux64
8524eadd  (有导航网格)      HTTP 200  0.80 GB     HTTP 403   ← 不存在
3213d486  (★ 已证无导航网格)  HTTP 200  0.80 GB     HTTP 200  0.78 GB
```

⇒ **"把渲染后端改成 EGL offscreen OpenGL / xvfb+GL"这条路不存在** ——
`8524eadd` 压根没有走 OpenGL/X 的构建可换。**CloudRendering 是它唯一的 Linux 后端。**

⇒ 而 `3213d486` 虽然两种都有，但**已证无导航网格**，出局。**所以没有选择题。**

自查 URL（10 秒）：

```bash
C=8524eadda94df0ab2dbb2ef5a577e4d37c712897
for p in CloudRendering Linux64; do
  printf "%-16s " $p
  curl -sI "http://s3-us-west-2.amazonaws.com/ai2-thor-public/builds/thor-$p-$C.zip" | head -1
done
```

#### ② 事实二：这个后端在这台机器上出过 156 ms/帧

卡 24 记的账（用 `3213d486` 的 CloudRendering 构建，**同一个 Vulkan 后端、同一台 4×A100**）：

```
cloudrendering  156   ms/帧
xvfb            767.5 ms/帧        → 5×
cloud 下开 seg 只贵 1.3×（xvfb 是 5×）⇒ seg 白拿
```

卡 24 / 26 / 29 / 31 / 33 一路在用，状态行写着 `THOR 渲染器 ✅ cloudrendering 156 ms/帧`。

**所以现在起不来是环境退化，不是硬件不支持。**

#### ③ A100 到底缺什么（别再把这两件事混为一谈）

| 缺 | 属实 |
|---|---|
| 显示引擎 / 视频输出 | ✅ 真的没有 |
| RT core | ✅ 没有 |
| NVENC 编码器 | ✅ 没有（只有 NVDEC） |
| **Vulkan 离屏渲染** | ❌ **支持** —— 驱动正常暴露 |

**"没有显示输出" ≠ "不能渲染"。**

另外两条，省得再绕：

- **"CUDA 软渲染"不存在** —— NVIDIA 没有 CUDA 后端的 OpenGL/Vulkan 实现。
  软渲染只有 Mesa `llvmpipe`，就是 xvfb 那条路，本项目实测 **767.5 ms/帧**。
- **VirtualGL / EGL offscreen** 对 `8524eadd` 无意义，见事实一，没有 GL 构建可挂。

#### ④ 四步排查

```bash
# ① ICD 在不在（compute-only 驱动会没有这个文件）
ls -l /usr/share/vulkan/icd.d/nvidia_icd.json

# ② 图形库在不在（用 --no-opengl-files 装的驱动会缺）
ls /usr/lib/x86_64-linux-gnu/libnvidia-gl* /usr/lib/x86_64-linux-gnu/libGLX_nvidia*

# ③ loader 能不能枚举到 A100
vulkaninfo --summary 2>&1 | head -30          # 需要 apt install vulkan-tools libvulkan1

# ④ 直接问 THOR
python - <<'PY'
import ai2thor.controller, ai2thor.platform
c = ai2thor.controller.Controller(
    platform=ai2thor.platform.CloudRendering, gpu_device=0,
    commit_id="8524eadda94df0ab2dbb2ef5a577e4d37c712897",
    width=512, height=512, scene="FloorPlan1")
print("frame:", c.last_event.frame.shape); c.stop()
PY
```

**对症：**

| 症状 | 修法 |
|---|---|
| ① 缺 `nvidia_icd.json` | 重装**完整**驱动（**不要**加 `--no-opengl-files`），或补 `libnvidia-gl-<驱动大版本>` |
| ② 缺 `libnvidia-gl*` | `apt install --reinstall libnvidia-gl-<驱动大版本>` |
| ③ `vulkaninfo` 枚举不到设备 | `apt install libvulkan1 vulkan-tools`；**容器里见下** |
| ④ 起来了但报找不到 device | 换 `--gpu-device 0/1/2/3`（卡 33 当初就是这么试出来的） |

> ### ★ 容器场景是头号嫌疑
>
> `nvidia-container-toolkit` 默认 `NVIDIA_DRIVER_CAPABILITIES=compute,utility`，
> **不含 `graphics`**。宿主机驱动再完整，容器里也没有 Vulkan ——
> **症状和"硬件不支持"一模一样。**
>
> ```bash
> echo $NVIDIA_DRIVER_CAPABILITIES        # 要含 graphics
> # docker run 时加：
> #   -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
> # 或 docker run --gpus 'all,"capabilities=compute,utility,graphics"'
> ```

#### ⑤ 预热构建（避免渲染循环里第一栋卡在下载 0.80 GB）

```bash
python -c "
import ai2thor.controller, ai2thor.platform
c=ai2thor.controller.Controller(platform=ai2thor.platform.CloudRendering,
  commit_id='8524eadda94df0ab2dbb2ef5a577e4d37c712897', scene='FloorPlan1'); c.stop()"
ls -d ~/.ai2thor/releases/thor-CloudRendering-8524eadd*
```

#### 7.0.5 · 两小时修不好就走 mac 兜底，别再耗

回执写清 ①②③④ 各自的输出原文，**然后停手**，通知 mac 侧接管渲染：

```
mac 实测       9450 张 512×512 / 8 分钟（卡 44）
预计产出       约 1.0–1.3 GB CG-DATA，渲 1.5–3 h
你这边要做的   收 tar → 自己重算一遍 derive_facts → 直接跳到 §9 训练，§7 整节跳过
```

**两条路的产物格式完全一致，切换零成本。** 分工回到 `WORKFLOW_UBUNTU.md` 卷首
原本的设定 —— 「Ubuntu 只做一件事：GRPO 训 π」。

---

### 7.1 五条约定，一条都不能改

| 约定 | 值 | 改了会怎样 |
|---|---|---|
| FOV | **120** | 三视角要平铺 360°；90 会留 90° 盲区（卡 21） |
| 分辨率 | **512×512** | 对齐 SAGE |
| 三视角命名 | `[(0, ""), (-120, "_120"), (120, "_-120")]` **逐字照抄** | `process_HM3D_data.py:729-731`，反直觉但必须 |
| sensor 高度 | **1.5 m** | SAGE 口径 |
| 目录名 | 必须含 **`CG-DATA`** | `data_loader.py:64` 靠这个字符串分流到 `NavDataset`；不含就走错读取器，**照样吐样本一条不少，但全是错的** |

### 7.2 ★ 目标必须打散

**每个 episode 从该场景实际存在的物体里随机取目标。**

物体身份**读场景 JSON**，不读 THOR metadata
（Holodeck 物体的 `objectType` 在 metadata 里**全是 `Undefined`**，实测 14/14）：

```python
{"object_name": "king_size_bed-0", "roomId": "master bedroom"}   →  类别 king_size_bed
```

- 大件在 `objects[]`
- 台面小件在 `small_objects[]` / `receptacle2small_objects`（如梳妆台上的香水瓶）

**两者都能当目标**，小件更能逼出"进屋后还要找"。

**硬要求 `top_goal_share ≤ 0.35`。**
卡 37 是 **0.859**（AlarmClock 占 86%）⇒ 模型不必读问题就能答，任务退化。

### 7.3 切分 62 / 15，且两族按比例抽

```
CG-DATA-HD-train/   62 栋  →  NavDataset(..., split='train', val_ratio=0.0)
CG-DATA-HD-val/     15 栋  →  NavDataset(..., split='val',   val_ratio=1.0)
```

**SAGE 会忽略你的切分自己按 md5 重切**（`nav_dataset.py:58-66`，默认 `val_ratio=0.2`）：

```python
hash_val = int(hashlib.md5(eps_dir.encode()).hexdigest(), 16)
is_val = (hash_val % 10000)/10000.0 < self.val_ratio
```

卡 39 实测：我们标 Val 的 15 栋里有 **10 栋**被它拿去 train。
**拆两个目录分别实例化就绕开了，不用改 SAGE。**

⚠ **别按场景族整族划。** `initial_*`（22 栋）房间中位 4，`farm_*`（55 栋）房间中位 6
（物体数接近，73 vs 78）。整族划到一边，val 就变成分布外测试而不是泛化测试。

**按 `initial_` 18/4、`farm_` 44/11 抽。**

### 7.4 跑

```bash
conda activate thor-render
python -m tools.stage_a.thor_render_poses \
  --corpus "$CORPUS" --house <house_id> \
  --commit-id 8524eadda94df0ab2dbb2ef5a577e4d37c712897 \
  --objaverse-dir "$WORK/navforge_upload/assets" \
  --platform cloudrendering --gpu-device 0 \
  --fov 120 --width 512 --height 512 --label-mode seg \
  --out-root "$WORK/CG-DATA-HD-train" --render --seed <seed>
```

- **★ `--platform cloudrendering` 是必需的，不是可选**（见 §7.0：`8524eadd` 没有别的
  Linux 构建）。**用了它就不要再套 `xvfb-run`** —— 那正是要绕开的东西
- **★ 一栋房子一个进程，跑完 `controller.stop()` 就退出**，外面 shell 循环调度、失败重试。
  **别用长驻 Controller 反复 `reset`** —— 有已知内存泄漏，卡 36/37 实测每 1–2 栋就挂
- `--label-mode seg`：cloud 下开 seg 只贵 1.3×（xvfb 是 5×）⇒ **seg 白拿**（卡 24 实测）
- **渲染时别同时训练**（vLLM 默认预占 0.6 显存，很可能是崩的主因）
- 崩了看 **stderr + 退出码 + `dmesg | tail`**（OOM killer 有痕迹），
  顺手查 `/dev/shm` 大小和残留的 `thor-CloudRendering-*` 僵尸进程

**产量预期 1000–1500 条**（卡 37 是 60 栋 910 条）。
**不足 800 条停下来报告**，别硬凑。

---

## 8 · ★ 闸门（不过不许开训）

```bash
python -m tools.stage_a.derive_facts split \
  --index "$WORK/split_index.jsonl" --out "$WORK/split_facts.json"
```

| 键 | 要求 | 卡 37 实际 | 为什么 |
|---|---|---|---|
| `disjoint` | **1** | 1 ✅ | train/val 共用房子 ⇒ val 只测记忆 |
| `n_val_houses` | **> 0** | 14 ✅ | 空真不算过（卡 37 出现过 `0` 却判 `disjoint:1`） |
| **`goal_balance_ok`** | **1** | **0 ❌** | 目标恒定 ⇒ 模型不必读问题 |
| **`top_goal_share`** | **≤ 0.35** | **0.859 ❌** | 同上 |
| `contradictions` | **`[]`** | 非空 ❌ | — |

**闸门数必须是 `derive_facts` 算出来的，不许读手写汇总。**
（读手写汇总被绕过两次，"闸门读旧产物"卡 34/35/36 连中三次。）

### 再验补丁生效

```bash
python -m tools.stage_a.probe_nav_reward --sage-root $SAGE_ROOT \
  --responses <一批训练前样本> --out "$WORK/probe_before.json"
```

**`gt_index_hist` 四个索引要接近均匀。** 仍集中在 0 ⇒ 补丁没生效，回第 5 步。

> **任何一条不过：停。回执写清哪条、实际值多少，不要开训。**

---

## 9 · 训练

```
模型      Qwen3-VL-2B-Instruct
算法      GRPO（verl）
reward    SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n **≥ 4**（红线）      temperature 1.0      n_gpus 2
```

**`rollout.n ≥ 4` 不许为省显存降。** GRPO 的优势是**组内**算的，
`n=2` 时一组只有两条轨迹，优势非 +1 即 −1，梯度基本是噪声 —— 那不叫训练。
真跑不动就减 batch、减步数，**别减 n**。

### 显存不够按这个顺序（卡 37 验证过）

**VL 模型的显存大头是图像 token，不是 rollout 条数。**
一条样本 4 张 512×512 ≈ 几千 visual token，2B 的权重反而是小头。

| # | 动作 |
|---|---|
| 1 | **压 `max_pixels` 到 `256*28*28`**（大头在这，通常一步到位） |
| 2 | `actor_rollout_ref.rollout.gpu_memory_utilization=0.3`（vLLM 默认预占 0.6） |
| 3 | `actor.fsdp_config.param_offload=True optimizer_offload=True` |
| 4 | `dtype=bfloat16` |
| 5 | LoRA（最后一招） |

**优先照 SAGE 自己的 `run_*.sh` 抄参数** —— 那套是已知能跑的。

### 日志纪律

`train_log.json` 的 **`steps_completed` 必须从 verl 真实输出取、顶层给出，不许手写。**

> 卡 36 手写了 `steps_completed: 0`，实际 checkpoint 是 `global_step_68`
> —— 两边对着一个假数字讨论了整整一轮。

```json
{"steps_completed": 20, "status": "COMPLETED",
 "config": {"rollout_n": 4, "global_batch_size": 32, "n_gpus": 2},
 "results": {"step_20": {"format": 1.0, "accuracy": 0.0}},
 "checkpoint_dir": "..."}
```

---

## 10 · 训后诊断 + 闭环（★ 这才是要的东西）

### 10.1 导出 rollouts

每行带：`response / ground_truth / group_id / house_id / objectgoal /
all_2d_labels / scene_graph_text`。

### 10.2 探针 —— ★ 必报死组率

```bash
python -m tools.stage_a.probe_nav_reward --sage-root $SAGE_ROOT \
  --responses "$WORK/rollouts_after.jsonl" --out "$WORK/probe_after.json"
```

**顶层给出这四个数，和卡 37 并排：**

| 键 | 卡 37 | 你的 |
|---|---|---|
| `effective_group_rate` | **0.0403** | ? |
| `n_dead_solved` / `n_dead_stuck` | 141 / 97 | ? |
| `mean_group_spread` | 0.0617 | ? |
| `gt_index_hist` | 塌在 0 | ? |

卡 37 是 **248 个组里 238 组奖励全同 ⇒ 优势恒 0 ⇒ 不产生任何梯度**。

> **绊线：`effective_group_rate` 仍 < 0.10 就停下报告，不要继续加训。**
> 那说明组内没有区分度，再训多少步都是在 0 梯度上空转。
> **这不是判据，是"别再烧 GPU 了"的信号。**

### 10.3 提炼失败原因

VLM 看**失败轨迹的图**（不是坐标 —— 卡 44 证明坐标只出几何症状，图才出语义）
→ `failure_reason` + `scene_recipe`。

调用配置照抄 mac 实测：`qwen3.7-flash` + **`enable_thinking: false`**

```
默认开思考   image 774 + reasoning 5045 = 5846 token   36 s
关闭思考     image 774 + reasoning    0 =  800 token    8 s
```

mac 上开/关各抽检 3 条对比过：**归因质量无可见损失，成本差 7 倍。**

**★ 不要沿用 mac 那三类**（`c43/c44_failure_clusters.json` 在包里）：

```
1. Agent enters incorrect adjacent rooms (dead-ends, side rooms, or wrong functional
   areas) and fails to return to the correct path or target location.
2. Agent misorients by facing blank walls, windows, or interior furniture instead of
   navigating through visible doorways or toward the target object.
3. Agent remains trapped within a single room or suite, failing to exit or orient
   correctly despite the target being visible or nearby.
```

那是**冻结执行体 `semantic_v3`** 的失败，**不是训练后 π 的失败**。
你训完的 π 失败模式不一样，**必须重新提炼**。
给你看是为了对比"训练前后机制变没变"，**不是预设类别**。

### 10.4 ★ 回传新的 scene_recipe —— 闭环合上

新的 `failure_reason` + `scene_recipe` 回传 mac，mac 用 Holodeck 生成下一批场景。

**这是整个 idea 的闭环。前面所有步骤都是为了走到这一步。**

---

## 11 · 回执

```bash
python -m tools.stage_a.merge_guard --mine code/tools/stage_a --theirs <对方副本>
python -m tools.stage_a.agent_gate_cite ...
python -m tools.stage_a.derive_facts split --index ... --out ...
python -m tools.stage_a.pack_receipt --manifest <清单> --root "$WORK" \
  --blocked "$WORK/blocked.txt" --extra "$WORK/receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir code/tools/stage_a \
  --out "$WORK/navforge_ubuntu_receipt_0813.tar.gz"
```

**顺序 `agent_gate_cite` → `derive_facts` → `pack_receipt` 不能变。**
`pack_receipt` 会在打包那一刻跑闸门并核对文件指纹 —— 这是为了根治"闸门读旧产物"。

### 回执必须回答五个问题

1. 闸门四个键各是多少？`top_goal_share` 压到多少？
2. 渲了多少条样本？77 栋里几栋渲失败、为什么？
3. `steps_completed` 多少（从 verl 真实输出取）？三个 reward 数？
4. **`effective_group_rate` 多少？比卡 37 的 0.0403 好了没有？**
5. **训后提炼出几类失败原因？原文是什么？和 mac 那三类比，变了什么？**

### ★ 回传纪律（2026-08-10 掉线的直接教训）

**Ubuntu 上只放可再生的中间物（图、优化器状态）。
任何结论性产物当天回传 mac 并 git commit。**

上次掉线时 corpus / CG-DATA / checkpoint **一份都没回传过**。

checkpoint 回传**只传权重不传优化器状态**（4 GB vs 50 GB）。

---

## 红线

1. 失败标签永远来自仿真器执行，**Agent 诊断绝不充当真值标签**
2. `regret_m` 只能由模拟器 + oracle 算，**不许从答对答错反推**（卡 37 犯过）
3. **不改 `reference_body.py`**（冻结执行体，sha256 `e514efaf7990ccec…`）
4. **SAGE 的改动必须走 `patches/`、具名、可撤、经 PI 批准**
5. 房子只从 `corpus list` 取，不许直接 glob 目录
6. 进模型上下文的文本一律英文
7. **key 不进任何回传文件**
8. **不自主放量、不自主追加训练轮次** —— 绊线触发就报告，等 PI 决定

---

## 附 A · 三条最常踩的坑（各花掉过一整个来回）

### ① 物体身份读场景 JSON，不读 THOR metadata

Holodeck 物体的 `objectType` 在 metadata 里全是 `Undefined`（实测 14/14）。
ObjectNav 的目标定义、语义标签、房间标签**一律从场景 JSON 取**。

### ② 目录名不含 `CG-DATA` 会静默走错读取器

**照样吐样本、一条不少，但全是错的。** 不报任何错。

### ③ 数物体时别把几个键相加

场景 JSON 有 5 个 object 键，`objects` 已经是大件总表，
**与 `floor_objects` / `wall_objects` 重叠**：

```
抽样某栋：objects 33 ｜ floor 15 + wall 6 ｜ small 12 ｜ selected 3
```

**正确口径 = `objects` + `small_objects`。** 五个键全加会得到虚高值
（77 栋上是 116 vs 正确的 77）。

---

## 附 B · 你手上没有的 21 栋

上传包 77 栋 = **22 `initial_` + 55 `farm_`**。另有 21 栋**没打包**：

```
target_*   7 栋   卡 43 长 recipe 定向
c44_*     14 栋   ★ 卡 44 视觉归因短 recipe 定向
```

JSON 在 `receipts/_tarballs/` 的卡 43 / 卡 45 回执里，**但资产没打包**。
`c44_*` 那 14 栋是唯一一批由"看图归因"驱动生成的场景。

**要不要补传由 PI 定。现有 77 栋足够这一轮开训 —— 不要为此阻塞。**

---

## 附 C · 场景 JSON 里有什么（一栋的例子）

`farm_2704d3d4_00.json`，109 KB：

```
query               "Bedrooms or studios connected to other rooms, containing the
                     target object within the same suite or adjacent area."
                    ← ★ 这栋房子为哪条失败原因而造
rooms          3    master bedroom 5×6m ｜ ensuite bathroom ｜ walk-in closet
doors          3    exterior→主卧 ｜ 主卧→衣帽间 ｜ 主卧→套内卫
                    ← 星形拓扑：主卧是唯一枢纽，两个附属房间都是死胡同
walls         22    带 polygon / material / connected_rooms
windows        4
objects       33    king_size_bed-0 · nightstand-0/1 · wardrobe-0 · dresser-0 …
small_objects 12    香水瓶 ×4、杂志 ×3、杯垫 ×2 …（放在梳妆台/边几上）
receptacle2small_objects   小物件↔承载家具的映射
metadata.agent      智能体起点 pose
wall_height   2.7
```

一件家具：

```json
{"assetId": "427c72ed0f034229bb1795faade5eb5d",
 "object_name": "king_size_bed-0",        // ★ 类别看这个
 "roomId": "master bedroom",              // ★ 房间归属看这个
 "position": {"x": 3.98, "y": 0.70, "z": 2.1},
 "rotation": {"y": 270}, "kinematic": true}
```

⚠ **`metadata.roomSpecId` 不可信** —— 这栋写的是 `"Living Room"`，
但它根本没有客厅。那是 Holodeck 模板的残留字段。**房型看 `rooms[].roomType`。**
