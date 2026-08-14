# 交接给 Ubuntu · 2026-08-12 · 场景包 + 训练指引

> **收到后按本文从上往下做。** 里面每一条都对应过去 8 张卡上真实踩过的坑 ——
> 不照做会重新踩一遍，那几个坑各花掉过一整个来回。
> mac 侧已完成：造场景 → 跑导航 → VLM 归因 → 定向再生成 → 打包。

---

# 一、你收到的东西

> **⚠ 2026-08-13 更新：本节原写"三个包 / 43 栋"，已作废。**
> 场景农场又跑出 55 栋，全部合并成**一个包**上传。以下是现状。

```
navforge_upload_2026-08-13.tar.gz        462 MB
sha256  271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555
```

| 场景族 | 数量 | 来源 |
|---|---|---|
| `initial_*` | **22** | 卡 43 第一批通用场景 |
| `farm_*` | **55** | 场景农场按 6 条 recipe 跑批（成功率 60%） |
| **合计** | **77 栋** | 1073 个资产 / 491.7 MB ｜ `check` 过、缺失 0、篡改 0 |

```
房间数 中位 6（2–11）   实际放置物体 中位 77（37–269）
含 ≥2 卧室 28 栋 ｜ 含 ≥2 卫生间 6 栋 ｜ 含走廊 52 栋
```

> ⚠ **数物体时别把几个键相加。** 场景 JSON 有 5 个 object 键，
> `objects` 已经是大件的总表，与 `floor_objects` / `wall_objects` **重叠**
> （抽样：`objects` 33 ｜ `floor` 15 + `wall` 6 ｜ `small` 12 ｜ `selected` 3）。
> **正确口径 = `objects` + `small_objects`。** 全加起来会得到 116 的虚高值。

**★ 另有 21 栋不在这个包里**（卡 43 长 recipe 7 栋 + **卡 44 视觉归因 14 栋**）——
JSON 在 `receipts/_tarballs/navforge_card43_receipt.tar.gz` 与
`navforge_card45_farm_receipt.tar.gz`，**资产没打包**。
是否补传由 PI 定；**现有 77 栋已足够开训**。

外加：**失败原因 + scene_recipe 原文**（`c43_failure_clusters.json` / `c44_failure_clusters.json`）
—— **那才是科学产物，房子只是载体。**

⚠ 那 55 栋农场场景**没跑过导航 rollout**，是待训练素材，不是已验证结果。
卡 43 的 57 条 episode 只覆盖 22 栋 `initial_`。

**环境与外部依赖（Holodeck / objathor / CLIP / SBERT / THOR commit）的确切版本与装法，
一律看 `SETUP_EXTERNAL.md`。**

## 房型（Holodeck 的优势所在）

```
hallway / corridor / bathroom / ensuite bathroom / guest bathroom / bedroom 1..3 /
master bedroom / living room / kitchen / dining area / study / closet / walk-in closet /
laundry / storage / library …
```

**有走廊、有多卧多卫、有套间** —— ProcTHOR 只有 4 种房型且没有走廊，这是换 Holodeck 的理由。

---

# 二、★ 加载：三条不照做就白干

## ① 必须用这个 ai2thor commit

```
8524eadda94df0ab2dbb2ef5a577e4d37c712897
```

包的 `manifest.json` 里也记了。**换 commit 会加载失败**（卡 37 在三个不同 build 上折腾了整整一轮）。

## ② 必须挂 `ProceduralAssetHookRunner`，指向包内 `assets/`

```python
import json, os
from ai2thor.controller import Controller
from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner

PACK = "<解压后的包目录>"
hook = ProceduralAssetHookRunner(asset_directory=os.path.join(PACK, "assets"),
                                 asset_symlink=True, verbose=True)
house = json.load(open(os.path.join(PACK, "scenes", "<某栋>.json")))
c = Controller(commit_id="8524eadda94df0ab2dbb2ef5a577e4d37c712897",
               scene=house, action_hook_runner=hook,
               width=512, height=512, fieldOfView=120,
               renderDepthImage=True, renderInstanceSegmentation=True)
```

**不需要下 22 GB 的完整 Objaverse 库** —— 包里只带了这些房子用到的那部分。

## ③ ★★ 物体身份读**场景 JSON**，不要读 THOR metadata

```python
# THOR metadata 里 Holodeck 物体的 objectType 全是 "Undefined"（实测 14/14）
# 身份在场景 JSON 里：
{"id": "tv_stand-0 (living room)", "object_name": "tv_stand-0", "roomId": "living room"}
#  object_name → 类别        roomId → 房间归属
```

**ObjectNav 的目标定义、语义标签、房间标签，一律从场景 JSON 取。**
这条不做，后面每一步都会绊。

## 收到先跑一次

```bash
python -m tools.stage_a.scene_pack check --pack <包目录>     # 几秒钟
```

---

# 三、渲 CG-DATA：五条约定，一条都不能改

| 约定 | 值 | 出处 / 代价 |
|---|---|---|
| FOV | **120** | 三视角要平铺 360°；90 会留 90° 盲区（卡 21） |
| 分辨率 | **512×512** | 对齐 SAGE |
| 三视角命名 | `[(0, ""), (-120, "_120"), (120, "_-120")]` **逐字照抄** | `process_HM3D_data.py:729-731`，反直觉但必须 |
| sensor 高度 | **1.5 m** | SAGE 口径 |
| 目录名 | 必须含 **`CG-DATA`** | `data_loader.py:64` 靠这个字符串分流到 `NavDataset`；不含就走错读取器，**照样吐样本一条不少，但全是错的** |

## ★★ 两个数据缺陷，卡 36/37 花了四轮才找出来

### ① 答案位置：**必须先打上 SAGE 补丁**

```bash
# 仓库里已有，PI 2026-08-11 批准
git apply patches/0001-sage-navdataset-global-choice-index.patch   # 若尚未应用
```

`NavDataset` 原代码先 `random.shuffle`，**随后按 Frontier/Memory 分组并各自 `enumerate` 重新从 0 编号**
—— 答案是组内唯一项时**恒为 Image 0**，shuffle 被完全抹掉。

后果（卡 37 实测）：`ground_truth` 只有两种取值、两个 `lift_given_category` 都是 **0.0**
——**"选哪个 frontier"这件事等于没在训**。前四轮训练结论因此全部作废。

**验收**：`probe_nav_reward` 的 `gt_index_hist` 四个索引接近均匀。

### ② 目标类别必须打散

卡 37 是 `top_goal_share = 0.859`（几乎全是同一个目标物）⇒ **模型不必读问题，任务退化**。

**每个 episode 从该场景实际存在的 `object_name` 里随机取目标**，
要求 **`top_goal_share ≤ 0.35`**。

### ③ `house_id` 必须是语料库真哈希

卡 37 有 360 条 rollout 的 `house_id` 是 `MD5("")` = `d41d8cd98f00`，**语料库反查整个断掉**。
取不到就报错，**不许 hash 空串或路径**。

---

# 四、切分：SAGE 会忽略你的切分，自己按 md5 重切

`nav_dataset.py:58-66`：

```python
hash_val = int(hashlib.md5(eps_dir.encode()).hexdigest(), 16)
is_val = (hash_val % 10000)/10000.0 < self.val_ratio      # 默认 0.2
```

**它完全不看你的索引。** 卡 39 实测：我们标 Val 的 15 栋里有 10 栋被它拿去 train。

**解法（不用改 SAGE）**：拆两个目录，分别实例化。

```
CG-DATA-HD-train/   → NavDataset(..., split='train', val_ratio=0.0)    # 全进 train
CG-DATA-HD-val/     → NavDataset(..., split='val',   val_ratio=1.0)    # 全进 val
```

**按房子切，train/val 不许共用房子。**（**77 栋建议 62 train / 15 val**。）

⚠ 切分**别按场景族整族划** —— `initial_*` 和 `farm_*` 的房间数分布不同
（**房间中位 4 vs 6**；物体数接近，73 vs 78），整族划到一边会让 val 偏向分布外测试
而不是泛化测试。**两族各按比例抽。**

---

# 五、训练

```
模型      Qwen3-VL-2B-Instruct
算法      GRPO（verl）
reward    SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n **≥ 4**（红线）    temperature 1.0
```

**`rollout.n ≥ 4` 不许为省显存降。** GRPO 优势是**组内**算的，n=2 时一组只有两条轨迹，
优势非 +1 即 −1，梯度基本是噪声 —— 那不叫训练。真跑不动就减 batch、减步数，**别减 n**。

## 显存不够时按这个顺序（卡 37 验证过）

**VL 模型的显存大头是图像 token，不是 rollout 条数。**

1. **压 `max_pixels` 到 `256*28*28`**（大头在这，通常一步到位）
2. `rollout.gpu_memory_utilization=0.3`（vLLM 默认预占 0.6）
3. `actor.fsdp_config.param_offload=True optimizer_offload=True`
4. `dtype=bfloat16`
5. LoRA（最后一招）

**优先照 SAGE 自己的 `run_*.sh` 抄参数。**

## 日志

`train_log.json` 的 **`steps_completed` 必须从 verl 真实输出取，顶层给出，不许手写**。

> 卡 36 手写了 `steps_completed: 0`，实际 checkpoint 是 `global_step_68`
> —— 两边对着一个假数字讨论了整整一轮。

---

# 六、训完之后

1. **导出 rollouts**，每行带 `response / ground_truth / group_id / house_id / objectgoal /
   all_2d_labels / scene_graph_text`
2. `probe_nav_reward` 出诊断量
3. **继续提炼失败原因**（和 mac 侧同一套：VLM 看失败轨迹 → `failure_reason` + `scene_recipe`）
4. **新的 `scene_recipe` 回传 mac**，mac 用 Holodeck 生成下一批场景 —— **闭环**

## ★ 回传纪律（2026-08-10 掉线的教训）

**Ubuntu 上只放可再生的中间物（图、优化器状态）。任何结论性产物当天回传 mac 并 git commit。**
上次掉线时 corpus / CG-DATA / checkpoint **一份都没回传过**。

checkpoint 回传**只传权重不传优化器状态**（4 GB vs 50 GB）。

---

# 七、红线

1. 失败标签永远来自仿真器执行，**Agent 诊断绝不充当真值标签**
2. `regret_m` 只能由模拟器 + oracle 算，**不许从答对答错反推**（卡 37 犯过）
3. **不改 `reference_body.py`**（冻结执行体）
4. **SAGE 的改动必须走 `patches/`、具名、可撤、经 PI 批准**
5. 房子只从 `corpus list` 取，不许直接 glob 目录
6. 进模型上下文的文本一律英文
7. key 不进任何回传文件

---

# 附 · mac 侧产出的失败原因（**给你做参考，不要当预设类别**）

卡 44（**视觉输入**）聚出的三类：

1. `Agent enters incorrect adjacent rooms (dead-ends, side rooms, or wrong functional areas)
   and fails to return to the correct path or target location.`
2. `Agent misorients by facing blank walls, windows, or interior furniture instead of
   navigating through visible doorways or toward the target object.`
3. `Agent remains trapped within a single room or suite, failing to exit or orient correctly
   despite the target being visible or nearby.`

⚠ 这些是**冻结的 `semantic_v3` 执行体**的失败，不是训练后 π 的失败。
**你那边训完要重新提炼**，不要沿用这三类。
