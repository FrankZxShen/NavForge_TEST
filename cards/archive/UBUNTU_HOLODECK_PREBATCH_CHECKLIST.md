# Ubuntu 从零到“批量造房训练之前”的执行清单

> 适用项目：NavForge_TEST_0730_1  
> 日期：2026-07-30  
> 终点：只做到“小规模链路全部跑通”，**不开始批量生成，不开始训练**。

## 先用一句话讲明白

我们像搭积木一样做四件事：

1. 先检查原来的导航小车还能跑；
2. 下载别人已经造好的 ProcTHOR 房屋图纸，检查“图纸 → 地图 → 小车”；
3. 同时比较“会看语义的小车”和“只看距离的小车”；
4. Holodeck/Objathor 可以同步下载，但只有前面通过后，才用 DeepSeek
   **只造 1 间房**做总彩排。

```text
导航环境自检
    ├── W4：语义小车 vs 几何小车（不需要 Holodeck）
    └── ProcTHOR 图纸 → W3-a 地图与导航验收
                         │
                         └── 两边都通过
                                ↓
                   已同步下载的 Holodeck + DeepSeek
                                ↓
                           只造 1 间房
                                ↓
                       再走一次 W3-a 验收
                                ↓
                     ⛔ 停在批量生成/训练之前
```

为什么这样排：Holodeck 和 3D 资产下载很慢，可以和 W4 诊断同步进行；但 DeepSeek
调用会花钱，场景生成也会影响科学流程。下载只是“积木到货”，W4/W3-a 仍是开箱门卫。

官方依据：

- [Holodeck 官方仓库](https://github.com/allenai/Holodeck)要求独立 Python 3.10
  环境、指定 AI2-THOR build，以及四组 Holodeck/Objathor 数据。
- [ProcTHOR-10K 官方仓库](https://github.com/allenai/procthor-10k)支持通过
  `prior.load_dataset("procthor-10k")`取得房屋 JSON。
- [DeepSeek 官方 API 文档](https://api-docs.deepseek.com/guides/function_calling/)
  说明其接口与 OpenAI 格式兼容，基础地址为 `https://api.deepseek.com`。

---

## 红色安全规则：先换掉已经发出来的 key

- [ ] 到 DeepSeek 控制台撤销刚才发在对话里的旧 key，并新建一个 key。
- [ ] **不要**把新 key 写进仓库、Markdown、`.env`、截图或聊天。
- [ ] 后面用 `read -rsp`输入。屏幕不显示，shell 历史也不会记录 key 本身。

如果这一步没做完，先停。旧 key 已经不再适合继续使用。

---

## 第 0 关：给每个箱子贴标签

下面四个路径要换成第二台 Ubuntu 上的真实路径。只改引号里的内容。

```bash
export NAVFORGE_REPO="/mnt/data/你的用户名/NavForge_TEST_0730_1"
export NAVFORGE_WORK="/mnt/data/你的用户名/navforge_work"
export HM3D_ROOT="/mnt/data/你的用户名/data/scene_datasets/hm3d"
export NAVFORGE_OUT="$NAVFORGE_WORK/out_stage_a"

export REPO="$NAVFORGE_REPO"
export HM3D_SPLIT="train,val"
export STAGE_A_ENV="sagenav"
export STAGE_A_SHARDS="24"
export STAGE_A_CREATE_RENDERER="0"
export OMP_NUM_THREADS="1"
export OPENBLAS_NUM_THREADS="1"
export MKL_NUM_THREADS="1"

mkdir -p "$NAVFORGE_WORK" "$NAVFORGE_OUT"
cd "$NAVFORGE_REPO"
```

给小孩的解释：这些不是程序，而是四张地址卡。程序拿错地址卡，就会去别人家找数据。

检查：

```bash
test -d "$NAVFORGE_REPO/.git" && echo "PASS 仓库在"
test -d "$HM3D_ROOT" && echo "PASS HM3D 在"
conda env list | grep -E '(^|[[:space:]])sagenav([[:space:]]|$)'
df -h "$NAVFORGE_WORK"
git status --short
git log -1 --oneline
```

- [ ] 两个 `test` 都显示 `PASS`。
- [ ] 能看到 `sagenav` 环境。
- [ ] `git status` 里已有的修改先记下来，不要清理、不要 reset。
- [ ] 如果 HM3D 不在：先同步已有 HM3D；不要从不明来源重新下载。
- [ ] 如果 `sagenav` 不在：先按 [MIGRATION_UBUNTU_2026-07-29.md](MIGRATION_UBUNTU_2026-07-29.md)
  恢复导航环境，本清单暂时停止。

---

## 第 1 关：确认导航小车没有坏（W0）

```bash
cd "$NAVFORGE_REPO"
bash code/tools/stage_a/workflow.sh w0
```

通过时应看到：

- [ ] NumPy 是 `1.23.x`；
- [ ] 冻结执行体自测 29 项通过；
- [ ] DSL 自测 20 项通过；
- [ ] HM3D 至少 100 栋有官方语义标注。

有一项失败就停。W0 像检查车轮，车轮松了不能去比赛。

---

## 第 2 关：先比赛，不等 Holodeck（W4）

```bash
cd "$NAVFORGE_REPO"
bash code/tools/stage_a/workflow.sh w4 2>&1 | tee "$NAVFORGE_OUT/w4_ubuntu.log"
```

它会跑三辆“其实是同一辆、只换脑子”的小车：

- `FBE`：只看几何距离；
- `semantic(alpha=1)`：真的使用语义；
- `semantic(alpha=0)`：穿着语义外套、其实应该和 FBE 完全一样的代码对照。

通过条件：

- [ ] 所有分片完整；
- [ ] 三组 episode 一一配对；
- [ ] 语义确实改变过选点，不能是假语义；
- [ ] `alpha=0` 精确复现 FBE；
- [ ] 报告给出建筑级统计，而不是把同一栋楼里的几千步假装成几千栋楼。

结果怎么走：

- 如果工程闸门失败：修数据或语义通道；Holodeck 可以继续下载，但不能生成场景。
- 如果工程闸门通过且语义改善 SR/SPL：继续下面的 ProcTHOR/Holodeck 路线。
- 如果工程闸门通过但语义没有改善：先升级语义策略，再做后续诊断；不要靠多造房掩盖坏策略。

W1/W2 已经在第一台 Ubuntu 完成并形成 EXP-043/044 结论。第二台机器不是为了证明硬件一致，
无需默认重跑；只有产物审计或复现实验另有要求时才重跑。

---

## 第 3 关：只拿 ProcTHOR 图纸，不搬 3D 家具

### 3.1 建一个隔离盒子

绝对不要把 Holodeck/ProcTHOR 的包装进 `sagenav`。Holodeck 固定了老版本 Torch、
OpenAI 和 LangChain，混装可能顶坏 Habitat 的 NumPy。

```bash
conda create -n holodeck python=3.10 -y
conda run -n holodeck python -m pip install --upgrade pip
conda run -n holodeck python -m pip install prior
```

检查：

```bash
conda run -n sagenav python -c "import numpy; print(numpy.__version__)"
conda run -n holodeck python -c "import prior; print('PASS prior')"
```

- [ ] `sagenav` 的 NumPy 仍是 `1.23.x`。
- [ ] `holodeck` 显示 `PASS prior`。

### 3.2 导出 500 张房屋图纸

```bash
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"

conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/prepare_procthor_houses.py" \
  --out-dir "$PROCTHOR_HOUSES" \
  --split train \
  --count 500
```

为什么是 500 而不是 300：ProcTHOR 房屋并非全部连通；项目实测约 71.7% 全连通。
先拿 500 张，通常才能留下至少 300 张适合 ObjectNav 的图纸。

脚本默认使用 ProcTHOR-10K 官方 loader 建议给旧 AI2-THOR 使用的固定 revision，
因为 Holodeck 自己也固定在旧 AI2-THOR build。这样不会今天拿一版、明天悄悄换一版。

检查：

```bash
find "$PROCTHOR_HOUSES" -maxdepth 1 -name '*.json' -type f | wc -l
python -m json.tool "$PROCTHOR_HOUSES/manifest.json"
```

- [ ] 文件数至少 501（500 栋房 + 1 个 manifest）。
- [ ] manifest 记住了 dataset、revision、split 和数量。

---

## 第 4 关：图纸能不能变地图，小车能不能在里面走（W3-a）

```bash
cd "$NAVFORGE_REPO"
export PROCTHOR_HOUSES
export W3_HOUSES="300"
export W3_EPISODES_PER_HOUSE="30"

bash code/tools/stage_a/workflow.sh w3 \
  2>&1 | tee "$NAVFORGE_OUT/w3a_ubuntu.log"
```

这一步做的是：

```text
房屋 JSON
  → 房间和门变成可走栅格
  → 家具 bbox 变成障碍
  → 物体名字和位置变成 ObjectNav 目标
  → 冻结 FrontierBody 真走一遍
```

通过条件：

- [ ] 300 栋导出器交叉检查没有失败；
- [ ] 使用的房屋是全连通房屋；
- [ ] 卡停 p99、每决策净推进和找到率三个健康闸门都为 `PASS`；
- [ ] 产物存在：
  `"$NAVFORGE_OUT/stage_a/w3a_procthor_furniture.json"`。

这里通过，证明“房屋图纸 → NavForge”这根水管是通的；还没有证明 Holodeck 会造好房。

---

## 第 5 关：同步下载完整 Holodeck（暂不生成）

本关可与 W4 诊断并行进行。即使下载完成，也必须等 W4/W3-a 条件满足后才能执行
第 6–8 关的 DeepSeek 和场景生成。

### 5.1 安装 Ubuntu 图形运行库

```bash
sudo apt-get update
sudo apt-get install -y \
  git xvfb libgl1 libglib2.0-0 libsm6 libx11-6 libxext6 \
  libxrender1 libxtst6 libxi6
```

`xvfb` 是一块“假的显示器”。服务器没有真屏幕，AI2-THOR 仍可在假屏幕里做一次冒烟测试。
不需要安装 Unity Editor；Unity Editor 只在人工打开场景时才需要。

### 5.2 克隆并记录 Holodeck 版本

```bash
export HOLODECK_ROOT="$NAVFORGE_WORK/Holodeck"

git clone https://github.com/allenai/Holodeck.git "$HOLODECK_ROOT"
git -C "$HOLODECK_ROOT" rev-parse HEAD \
  | tee "$NAVFORGE_WORK/holodeck_commit.txt"
```

如果目录已经存在，不要再次 clone；改为：

```bash
test -d "$HOLODECK_ROOT/.git"
git -C "$HOLODECK_ROOT" status --short
git -C "$HOLODECK_ROOT" rev-parse HEAD \
  | tee "$NAVFORGE_WORK/holodeck_commit.txt"
```

### 5.3 安装官方固定依赖

```bash
conda run --no-capture-output -n holodeck \
  python -m pip install -r "$HOLODECK_ROOT/requirements.txt"

conda run --no-capture-output -n holodeck \
  python -m pip install \
  --extra-index-url https://ai2thor-pypi.allenai.org \
  "ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897"
```

检查：

```bash
conda run -n holodeck python -c \
  "import torch, ai2thor, langchain, openai; print(torch.__version__, openai.__version__)"
conda run -n sagenav python -c "import numpy; print(numpy.__version__)"
```

- [ ] Holodeck 的 import 全部成功。
- [ ] `sagenav` 的 NumPy 仍是 `1.23.x`。

### 5.4 下载 Holodeck 强制要求的四箱数据

上游代码启动时会检查 base data、3D assets、annotations 和 features，少一箱就主动报错。
所以“真正用 Holodeck 造 1 间房”不能只建一个空目录假装通过。

```bash
export OBJATHOR_ASSETS_BASE_DIR="$NAVFORGE_WORK/objathor-assets"
export OBJAVERSE_ASSETS_DIR="$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/assets"

df -h "$NAVFORGE_WORK"

conda run --no-capture-output -n holodeck \
  python -m objathor.dataset.download_holodeck_base_data \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"

conda run --no-capture-output -n holodeck \
  python -m objathor.dataset.download_assets \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"

conda run --no-capture-output -n holodeck \
  python -m objathor.dataset.download_annotations \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"

conda run --no-capture-output -n holodeck \
  python -m objathor.dataset.download_features \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"
```

下载可能较久；中断后先看目录和下载器输出，再重跑同一个官方命令。不要手工造假文件。

检查：

```bash
test -d "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/assets" && echo "PASS assets"
test -d "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/features" && echo "PASS features"
test -f "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/annotations.json.gz" && echo "PASS annotations"
test -d "$OBJATHOR_ASSETS_BASE_DIR/holodeck/2023_09_23" && echo "PASS holodeck base"
```

四个 `PASS` 缺一个都不能继续。

---

## 第 6 关：把 Holodeck 的 GPT-4 插头换成 DeepSeek 插头

Holodeck 固定 `openai==0.27.6`、`langchain==0.0.171`，而且在代码里固定旧
OpenAI 模型。直接照现代 OpenAI SDK 示例升级依赖，容易把整个旧栈拆散。

仓库附带的补丁只换一块很小的插头：

- 保留 Holodeck 原来的 `llm(prompt) -> text` 契约；
- 用 DeepSeek 的 `/chat/completions`；
- 模型和后端用环境变量选择；
- key 只从内存中的环境变量读取；
- 不升级 Holodeck 的旧 OpenAI/LangChain 包。

应用补丁：

```bash
export HOLODECK_PATCH="$NAVFORGE_REPO/code/tools/stage_a/holodeck_deepseek.patch"

if git -C "$HOLODECK_ROOT" apply --reverse --check "$HOLODECK_PATCH" 2>/dev/null; then
  echo "PASS 补丁已经装过"
else
  git -C "$HOLODECK_ROOT" apply --check "$HOLODECK_PATCH" &&
  git -C "$HOLODECK_ROOT" apply "$HOLODECK_PATCH"
fi

git -C "$HOLODECK_ROOT" diff --check
git -C "$HOLODECK_ROOT" status --short
```

设置插头类型：

```bash
export HOLODECK_LLM_BACKEND="deepseek"
export HOLODECK_LLM_MODEL="deepseek-v4-pro"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export HOLODECK_LLM_TEMPERATURE="0"
```

输入**轮换后的新 key**：

```bash
read -rsp "DeepSeek API key: " DEEPSEEK_API_KEY
echo
export DEEPSEEK_API_KEY
```

先花最少的钱做一次插座测试：

```bash
conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/deepseek_api_smoke.py"
```

- [ ] 输出 `PASS: DeepSeek key, endpoint, model, and exact-format response all work.`
- [ ] 没有任何日志显示 key。
- [ ] 如果模型名报错，先查 DeepSeek 官方模型列表并更新
  `HOLODECK_LLM_MODEL`；不要退回已废弃模型名硬试。

---

## 第 7 关：只让 Holodeck 造 1 间房

先允许这一终端联网下载 Holodeck 首次需要的 CLIP/SentenceTransformer 权重：

```bash
unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE
export HOLODECK_SMOKE="$NAVFORGE_WORK/holodeck_smoke"
mkdir -p "$HOLODECK_SMOKE"
```

只造一个单房间、不开图片、不开视频、使用 DFS：

```bash
cd "$HOLODECK_ROOT"

xvfb-run -a conda run --no-capture-output -n holodeck \
  python -m ai2holodeck.main \
  --query "a simple accessible living room with wide walking space" \
  --single_room True \
  --generate_image False \
  --generate_video False \
  --use_milp False \
  --add_time False \
  --save_dir "$HOLODECK_SMOKE" \
  2>&1 | tee "$NAVFORGE_WORK/holodeck_one_scene.log"
```

注意：虽然关了图片，Holodeck 仍会为小物体启动 AI2-THOR，所以仍需要 3D assets 和 `xvfb`。

找出产物：

```bash
find "$HOLODECK_SMOKE" -type f -name '*.json' -print
```

通过条件：

- [ ] 只有这一次单场景测试，不是 query file，不是 variants；
- [ ] 日志没有 LLM 格式解析错误；
- [ ] 得到的 house JSON 包含 `rooms`、`doors`、`objects`；
- [ ] DeepSeek key 没有出现在日志。

可用下面的只读检查确认 schema：

```bash
export HOLODECK_SCENE_JSON="$(find "$HOLODECK_SMOKE" -type f -name '*.json' | head -1)"

conda run -n sagenav python -c \
  'import json,os; p=os.environ["HOLODECK_SCENE_JSON"]; h=json.load(open(p)); print(p); print({k:len(h.get(k,[])) for k in ("rooms","doors","objects")}); assert h.get("rooms") and h.get("objects")'
```

---

## 第 8 关：把刚造的 1 间房重新交给 NavForge

`workflow.sh w3`默认要 300 栋，所以单场景总彩排直接调用两个底层工具。

```bash
export HOLODECK_ONE_DIR="$(dirname "$HOLODECK_SCENE_JSON")"

cd "$NAVFORGE_REPO/code"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_export \
  --selftest \
  --sample-dir "$HOLODECK_ONE_DIR" \
  --limit 1

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$HOLODECK_ONE_DIR" \
  --n-houses 1 \
  --n-per-house 30 \
  --seed 0 \
  --out "$NAVFORGE_OUT/stage_a/w3b_holodeck_one_scene.json"
```

判断：

- [ ] exporter 检查通过；
- [ ] rollout 三个健康闸门通过；
- [ ] 若房屋被判为“不全连通”或 30 个 episode 不够，记录为 Holodeck 单场景失败，
  不要关闭筛选器硬过关；
- [ ] 失败日志、house JSON、Holodeck commit、模型名和环境版本一起保留。

一间房有随机性，失败不能直接证明 Holodeck 永远失败；但它足以证明现在还没准备好批量。
最多做 3 个明确记账的单场景 smoke，不要在这里偷偷变成批量。

---

## 最后一扇门：现在必须停，不要开始批量生成或训练

把下面表格全部填完：

| 问题 | 必须看到的证据 |
|---|---|
| 原导航环境健康吗？ | W0 全通过 |
| 语义策略真的被使用吗？ | W4 配对、处理强度和 alpha=0 闸门通过 |
| 语义策略值得继续吗？ | 建筑级 SR/SPL 结果及区间 |
| ProcTHOR 图纸接口健康吗？ | W3-a 300 栋交叉检查和 rollout 通过 |
| DeepSeek 插头健康吗？ | 精确格式 API smoke 通过，日志无 key |
| Holodeck 真能造房吗？ | 至少 1 个 scene JSON 成功生成 |
| 新房能进入 NavForge 吗？ | 单场景 export + rollout 通过 |
| 版本能复现吗？ | NavForge commit、Holodeck commit、ProcTHOR revision、模型名齐全 |

即便全部是“是”，还缺一项科学前置：

> **受控配对生成器尚未验收。**  
> “同一个基础场景，只改一个 Agent knob，其他部分尽量不变”必须先实现并量化逐格差异。
> 两条不同自然语言分别从空房生成，不算受控配对。

因此本清单的正确终点是：

```text
单场景链路通过
  → 把证据交回项目
  → 下一任务：实现并验收 paired-intervention harness
  → paired gate 通过后，另开批量生成计划
  → 最后才谈训练
```

以下命令在本清单中**禁止执行**：

- `--mode generate_multi_scenes`
- `--mode generate_variants`
- 大 query file
- 自动循环数百/数千个 prompt
- 任何训练启动命令

---

## 出错时只需要带回这 8 样东西

```bash
git -C "$NAVFORGE_REPO" rev-parse HEAD
git -C "$HOLODECK_ROOT" rev-parse HEAD
conda run -n sagenav python -c "import numpy; print(numpy.__version__)"
conda run -n holodeck python -c "import torch,openai; print(torch.__version__,openai.__version__)"
cat "$PROCTHOR_HOUSES/manifest.json"
tail -100 "$NAVFORGE_OUT/w4_ubuntu.log"
tail -100 "$NAVFORGE_OUT/w3a_ubuntu.log"
tail -100 "$NAVFORGE_WORK/holodeck_one_scene.log"
```

发回日志前先检查：

```bash
grep -R -n --exclude='*.json' 'sk-' \
  "$NAVFORGE_OUT" "$NAVFORGE_WORK/holodeck_one_scene.log" || true
```

如果它找到疑似 key，**不要发送日志**；先撤销该 key并做脱敏。
