# SETUP_EXTERNAL · 仓库外部的依赖，全部版本与装法

> **为什么有这份文件。** 仓库里有代码、有卡、有回执，但**四样东西不在 git 里**：
> Holodeck 源码、23 GB Objaverse 资产、CLIP/SBERT 权重、ai2thor 的 Unity 构建。
> 以前这些散在正文里没锁版本，换台机器就得重新试。**这里全部写死。**
>
> 每一条的版本号都是 2026-08-13 从 mac 上**实际跑通的环境里读出来的**，不是抄文档。
>
> 相关文件：`requirements-thor-env.txt`（加载/渲染）、`requirements-holodeck.txt`（生成）、
> `envs/*.freeze.txt`（三个 env 的完整快照）。

---

## 0 · 先分清你要做哪件事

| 你要做 | 需要 §1 Holodeck | 需要 §2 THOR | 需要 §3 权重 | 需要 §4 Key |
|---|---|---|---|---|
| **加载上传包里的 77 栋、渲图、跑 rollout** | ❌ | ✅ | ❌ | ❌ |
| 用 ProcTHOR/RoboTHOR 做对照 | ❌ | ✅ | ❌ | ❌ |
| **VLM 失败归因**（看轨迹图出 failure_reason） | ❌ | ❌ | ❌ | ✅ |
| **再生成新场景**（闭环回到 mac 那一步） | ✅ | ✅ | ✅ | ✅ |
| GRPO 训 π | ❌ | ❌ | ❌ | ❌（§5） |

**Ubuntu 当前的活只落在第 1、2、3、5 行 —— §1 可以整节跳过。**

---

## 1 · Holodeck（生成器）

### 1.1 版本

```
repo     https://github.com/allenai/Holodeck.git
commit   362b8ed948b867b69a72f1f9491f4caa88419bfc   ★ 我们验证过的
日期     2024-08-26  "Readme update."
```

```bash
export HOLODECK_ROOT="$WORK/holodeck_mac/Holodeck"
git clone https://github.com/allenai/Holodeck.git "$HOLODECK_ROOT"
git -C "$HOLODECK_ROOT" checkout 362b8ed948b867b69a72f1f9491f4caa88419bfc
git -C "$HOLODECK_ROOT" rev-parse HEAD | tee "$WORK/holodeck_commit.txt"
```

**工作树保持原版，不打任何 patch。** LLM 的替换是运行时 monkeypatch（见 §1.4）。

> `code/tools/stage_a/holodeck_deepseek.patch` 是更早的方案，**已废弃、盘上没应用**。
> 留着只作历史记录，**不要 `git apply`**。

### 1.2 资产：四箱都要，少一箱上游启动就报错

```
版本目录   2023_09_23      （由环境变量 ASSETS_VERSION 决定，别改）
下载器     objathor==0.0.8
```

```bash
export OBJATHOR_ASSETS_BASE_DIR="$WORK/holodeck_mac/objathor-assets"
df -h "$WORK"                                   # 先确认有 ≥30 GB 余量

for box in download_holodeck_base_data download_assets \
           download_annotations download_features; do
  python -m objathor.dataset.$box --version 2023_09_23 \
         --path "$OBJATHOR_ASSETS_BASE_DIR"
done
```

**下载很久（21 GB 主资产）。中断了就重跑同一条官方命令 —— 不要手工造占位文件。**

实测落盘体积：

```
2023_09_23/assets                 21 G     ← 50,092 个目录，每个约 0.6 MB
2023_09_23/features              370 M
2023_09_23/annotations.json.gz   9.3 M
holodeck/2023_09_23               73 M     ← base data
```

验收：

```bash
test -d "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/assets"            && echo PASS assets
test -d "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/features"          && echo PASS features
test -f "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/annotations.json.gz" && echo PASS annotations
test -d "$OBJATHOR_ASSETS_BASE_DIR/holodeck/2023_09_23"          && echo PASS base
```

### 1.3 两个路径口径不一样，踩过

- **Holodeck 的 `constants.py` 自己会拼上 `2023_09_23`** ⇒ 给它 **base** 目录
- **`scene_pack` / THOR 的 asset hook 要叶子目录** ⇒ 给它 `.../2023_09_23/assets`

`holodeck_generation_pipeline.py:141-145` 就是在两者之间换算的，接受叶子路径然后往上退两级。
自己写脚本时注意别传错，传错的症状是**「资产一个都找不到」而不是报路径错**。

### 1.4 LLM 换成 Qwen：不改源码

```python
# holodeck_generation_pipeline.py:149-154
import ai2holodeck.constants as constants
constants.LLM_MODEL_NAME = cfg["model"]
import ai2holodeck.generation.holodeck as hd_module
hd_module.LLM_MODEL_NAME = cfg["model"]
hd_module.OpenAI = lambda **_kwargs: _PickleableQwenAdapter()   # ★ 关键这行
```

Holodeck 那套 `openai==0.27.6` + `langchain==0.0.171` 的老依赖因此**原样保留、不用升**。

### 1.5 gurobipy 用不到

Holodeck 的 `requirements.txt` 里有 `gurobipy==10.0.3`，但：

- 我们这台的 gurobi license **2024-10-28 就过期了**
- `grep -rn gurobi ai2holodeck/` 在 commit `362b8ed` 上**零命中**
- **77 栋全部生成成功**

⇒ 残留依赖。**不用装，也不用去弄 license。**

---

## 2 · ai2thor（加载 / 渲染）★ Ubuntu 必读

### 2.1 两个版本，用途不同，别混装

| 用途 | 装什么 |
|---|---|
| ProcTHOR-10k / RoboTHOR | `ai2thor==5.0.0`（PyPI release） |
| **加载上传包里的 77 栋 Holodeck 房子** | **commit build `8524eadd…`** |

```bash
pip install --extra-index-url https://ai2thor-pypi.allenai.org \
    ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897
```

装完 `ai2thor.__version__` 应当是 `0+8524eadda94df0ab2dbb2ef5a577e4d37c712897`。

**两者装在同一个 env 里会互相覆盖 —— 要同时用就建两个 env。**
每个 commit 首次 `Controller()` 会各下一份 Unity 构建。

### ★ Linux 上 `8524eadd` 只有 CloudRendering 构建

2026-08-13 实测 S3（对未发布的 key 返 403 而非 404，所以 **403 = 没发布过**）：

```
                          CloudRendering        Linux64
8524eadd  (有导航网格)      HTTP 200  0.80 GB     HTTP 403   ← 不存在
3213d486  (★ 已证无导航网格)  HTTP 200  0.80 GB     HTTP 200  0.78 GB
```

⇒ **Linux 上必须走 `--platform cloudrendering`（Vulkan headless），没有 GL/X 替代品。**
「改成 EGL offscreen OpenGL / VirtualGL / xvfb+GL」这类方案对 `8524eadd` 无从谈起 ——
没有 GL 构建可挂。`3213d486` 虽两种都有，但**已证无导航网格**，出局。

自查：

```bash
C=8524eadda94df0ab2dbb2ef5a577e4d37c712897
for p in CloudRendering Linux64; do printf "%-16s " $p
  curl -sI "http://s3-us-west-2.amazonaws.com/ai2-thor-public/builds/thor-$p-$C.zip" | head -1
done
```

Vulkan 起不来的排查见 `UBUNTU_START_HERE_2026-08-13.md` §7.0
（**容器的 `NVIDIA_DRIVER_CAPABILITIES` 缺 `graphics` 是头号嫌疑**）。
macOS 不受影响 —— 走 OSXIntel64 + Metal，不需要 CloudRendering。

### 2.2 ⚠ Holodeck 的 `constants.py` 会算出【另一个】commit —— 别信它

```python
# ai2holodeck/constants.py:28-31
if ASSETS_VERSION > "2023_09_23":
    THOR_COMMIT_ID = "8524eadda94df0ab2dbb2ef5a577e4d37c712897"
else:
    THOR_COMMIT_ID = "3213d486cd09bcbafce33561997355983bdf8d1a"
```

我们的 `ASSETS_VERSION == "2023_09_23"`，字符串比较**不成立** ⇒ 它算出 `3213d486…`。

**但实际生成并验证这 77 栋用的是 `8524eadd…`**（env 里装的就是它，
上传包 `manifest.json` 的 `thor_commit` 也是它）。

> **以 `8524eadd…` 为准。** 不要照 `constants.py` 去装 `3213d486…`，
> 那会白下一份 4 GB 构建，而且加载行为未经验证。

### 2.3 加载：三条不照做就白干

```python
import json, os
from ai2thor.controller import Controller
from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner

PACK = "<解压后的 navforge_upload 目录>"
hook = ProceduralAssetHookRunner(asset_directory=os.path.join(PACK, "assets"),
                                 asset_symlink=True, verbose=True)
house = json.load(open(os.path.join(PACK, "scenes", "<某栋>.json")))
c = Controller(commit_id="8524eadda94df0ab2dbb2ef5a577e4d37c712897",
               scene=house, action_hook_runner=hook,
               width=512, height=512, fieldOfView=120,
               renderDepthImage=True, renderInstanceSegmentation=True)
```

1. **commit 必须是 `8524eadd…`**
2. **必须挂 `ProceduralAssetHookRunner` 指向包内 `assets/`** —— 包里只带了这 77 栋用到的
   1073 个资产，**不需要那 23 GB 全库**
3. **★ 物体身份读场景 JSON，不要读 THOR metadata** ——
   Holodeck 物体的 `objectType` 在 metadata 里**全是 `Undefined`**（实测 14/14）：

```python
{"id": "tv_stand-0 (living room)", "object_name": "tv_stand-0", "roomId": "living room"}
#  object_name → 类别        roomId → 房间归属
```

**ObjectNav 的目标定义、语义标签、房间标签一律从场景 JSON 取。** 这条不做后面每步都绊。

### 2.4 收到包先验一遍

```bash
tar xzf navforge_upload_2026-08-13.tar.gz && cd navforge_upload
sha256sum ../navforge_upload_2026-08-13.tar.gz
#   期望 271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555
python -m tools.scene_pack check --pack .
#   期望 PASS · 77 scenes · 1073 assets · 0 missing · 0 tampered
```

### 2.5 Ubuntu 上 THOR 不稳的应对（卡 36/37 实测）

- **一个场景一个进程**，跑完 `controller.stop()` 就退出，外面 shell 循环重试。
  **别用长驻 Controller 反复 `reset`** —— 有已知内存泄漏
- **渲染和训练不要同时占 GPU**（vLLM 默认预占 0.6 显存，很可能是崩的主因）
- 无头机器用 `platform=ai2thor.platform.CloudRendering`，比 xvfb 稳
- 崩了看 **stderr + 退出码 + `dmesg | tail`**（OOM killer 有痕迹），
  顺手查 `/dev/shm` 大小和残留的 `thor-Linux64-*` 僵尸进程

---

## 3 · CLIP + SBERT 权重 ★ 这一条曾经废掉一整轮跑批

### 3.1 事故

农场第一次跑批 **27 次失败里 21 次**是同一个错：

```
FileNotFoundError: Failed to download open_clip_pytorch_model.bin
  ... SSLError CERTIFICATE_VERIFY_FAILED
```

**权重本来就在本地**（CLIP 1.6 GB、SBERT 都能离线加载）—— 是 HuggingFace 的
**联网校验**握手失败，把已缓存的权重也一起判死。

**修法就一行：强制离线。** 改完重跑，同类失败 **21 → 0**，成功率 55% → 71%。

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

`recipe_farm.py` 已经在子进程 env 里自动注入这四个（`run_farm.sh` 也会先自检）。
**自己写脚本调 CLIP/SBERT 时记得也加上。**

### 3.2 两个权重、缓存位置、体积

| 权重 | 谁在用 | 缓存路径 | 体积 |
|---|---|---|---|
| `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` | Holodeck 资产检索 | `~/.cache/huggingface/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K` | 1.6 G |
| `sentence-transformers/all-mpnet-base-v2` | Holodeck 文本匹配 | `~/.cache/torch/sentence_transformers/sentence-transformers_all-mpnet-base-v2` | ~0.4 G |

### 3.3 首次获取（**在联网正常时先做一次**，之后永远离线）

```bash
python - <<'PY'
import open_clip
open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')
from sentence_transformers import SentenceTransformer
SentenceTransformer('all-mpnet-base-v2', device='cpu')
print("downloaded")
PY
```

HF 连不上时走 ModelScope：

```bash
pip install modelscope
modelscope download --model AI-ModelScope/CLIP-ViT-L-14-laion2B-s32B-b82K
modelscope download --model AI-ModelScope/all-mpnet-base-v2
```

### 3.4 离线自检（**开跑前必跑，别等 60 栋各挂一次**）

```bash
cd $NAVFORGE/code && python -c "
import sys; sys.path.insert(0,'.')
from tools.stage_a.recipe_farm import check_weights
ok, err = check_weights('.'); print('WEIGHTS', 'OK' if ok else 'FAIL'); print(err)"
```

`run_farm.sh` 的 preflight 已内置这一条，**不过就不让开跑**。

---

## 4 · LLM 凭据（VLM 失败归因 / Holodeck 生成）

```
模型      qwen3.7-flash        （多模态，512px×3 ≈ 774 image token）
base_url  https://dashscope.aliyuncs.com/compatible-mode/v1
```

```bash
mkdir -p ~/.navforge && chmod 700 ~/.navforge
cat > ~/.navforge/credentials <<'EOF'
API: <your-key-here>
MODEL: qwen3.7-flash
EOF
chmod 600 ~/.navforge/credentials
```

也可用环境变量（优先级更高）：`NAVFORGE_API_KEY` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY`。
加载一律走 `tools.stage_a.credentials.load_credentials()` —— 它不会序列化或打印 key。

### ★ `enable_thinking: false`

这个模型默认开思考链，`reasoning_tokens` 能到 **5045**。关掉后：

```
total token   5846 → 800
单次时延        36s → 8s
```

卡 44 的 1058 次决策级调用全部关思考。**开/关各抽检 3 条对比过**：开的更常写全局路线，
关的更短更贴局部候选图 —— **归因质量没有可见损失，成本差 7 倍**。

**红线：key 不进任何回执、日志、回传文件。** `.gitignore` 已挡 `API_KEY.txt` / `*api_key*` / `.env` / `*.key`。

---

## 5 · 训练侧权重（Ubuntu）

```
Qwen3-VL-2B-Instruct     ~4 GB     首次训练自动拉
```

`verl` 检测到装了 `modelscope` 会自动把 hub 换成 ModelScope 加速
（`SAGE/Evolution/verl/__init__.py:20-29`）。国内机器建议 `pip install modelscope`。

reward 用 `SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score`。

**训练前先打补丁**，否则答案恒为 Image 0：

```bash
cd $NAVFORGE && git apply patches/0001-sage-navdataset-global-choice-index.patch
```

> 这条不做，卡 36/37 那四轮训练的结论就是怎么废掉的：`NavDataset` 先 `random.shuffle`，
> 随后按 Frontier/Memory 分组并各自 `enumerate` 重新从 0 编号 —— shuffle 被完全抹掉。
> **验收：`probe_nav_reward` 的 `gt_index_hist` 四个索引接近均匀。**

---

## 6 · 落地顺序（Ubuntu，从零）

```bash
# ① 仓库
git clone <navforge repo> && cd navforge
export NAVFORGE=$PWD WORK=/path/to/navforge_work && mkdir -p $WORK

# ② 冒烟：不装任何依赖就该有 ≥30 PASS（2026-08-13 在裸 python3 上实测 31/44）
cd $NAVFORGE/code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python3 -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
#   剩下 13 个是依赖门槛（scipy / ai2thor / prior），不是代码缺失

# ③ 场景包
tar xzf navforge_upload_2026-08-13.tar.gz -C $WORK
cd $WORK/navforge_upload && python -m tools.scene_pack check --pack .    # 期望 PASS 77/1073/0

# ④ 环境（§2）
conda create -n thor-render python=3.10 -y && conda activate thor-render
pip install -r $NAVFORGE/requirements-thor-env.txt
pip uninstall -y ai2thor && pip install --extra-index-url https://ai2thor-pypi.allenai.org \
    ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897

# ⑤ 加载一栋验通（§2.3 的代码片段），确认能拿到 GetReachablePositions

# ⑥ 训练环境（§5）
conda create -n szxnzero python=3.9 -y && conda activate szxnzero
pip install -r $NAVFORGE/SAGE/Evolution/requirements.txt
cd $NAVFORGE && git apply patches/0001-sage-navdataset-global-choice-index.patch
```

之后接 `HANDOFF_UBUNTU_2026-08-12.md` 的第三节（渲 CG-DATA 的五条约定）。

---

## 附 · 一页版本表

| 组件 | 版本 | 从哪读出来的 |
|---|---|---|
| Holodeck | `362b8ed948b867b69a72f1f9491f4caa88419bfc` | `git -C Holodeck rev-parse HEAD` |
| objathor 资产 | `2023_09_23`（21 G + 370 M + 9.3 M + 73 M） | 盘上目录名 |
| objathor 下载器 | `0.0.8` | `pip list` |
| ai2thor（Holodeck 场景） | `0+8524eadda94df0ab2dbb2ef5a577e4d37c712897` | `ai2thor.__version__` |
| ai2thor（ProcTHOR/RoboTHOR） | `5.0.0` | `pip list` |
| prior | `1.0.3` | `pip list` |
| CLIP | `laion2b_s32b_b82k` / ViT-L-14，`open_clip_torch 2.32.0` | `pip list` + 缓存目录 |
| SBERT | `all-mpnet-base-v2`，`sentence-transformers 2.2.2` | 同上 |
| torch（Holodeck env） | `1.13.1` + torchvision `0.14.1` | `pip list` |
| numpy（Holodeck env） | `1.26.4`（**必须 <2**，trimesh 5.0.0 不兼容 2.x） | `pip list` |
| habitat-sim（SAGE env） | `0.2.5` + python 3.9 | `pip list` |
| LLM | `qwen3.7-flash` @ DashScope compatible-mode | `~/.navforge/credentials` |
| 训练模型 | `Qwen3-VL-2B-Instruct` | 卡 36/37 |

三个 env 的完整 pip freeze：`envs/holodeck-mac.freeze.txt`（138）、
`envs/thor-mac.freeze.txt`（41）、`envs/sagenav-mac.freeze.txt`（95）。
