# NavForge 渲染+训练 方法与代码汇总（本机快照 2026-08-14）

给要把这条流水线搬到另一台 Ubuntu 上复现的人看。本机当前**训练仍在跑**（GRPO，
`global_step≈745`，`best_val_reward=0.7252`，watchdog 已运行 16.9/20h）——下面记录的是
**这条已经真实跑通、产出过 checkpoint 的流水线**，不是设计稿。

---

## 1. 一句话流程

```
Holodeck 场景包(77栋 JSON + 1073个Objaverse资产)
        │  ai2thor 特定 commit 加载
        ▼
THOR 无头渲染 → CG-DATA（每 episode 4 张图：正面+两侧120°+目标朝向，512×512）
        │  过滤 goal_visible_at_start + 强制 train/val 不重叠
        ▼
SAGE Evolution（verl 框架）GRPO 训练 Qwen3-VL-2B-Instruct
        │  reward = nav_v1.py:compute_score
        ▼
checkpoint（actor 权重，可再喂回 rollout 做训后诊断）
```

**输入数据** = `data/Train_DATA/navforge_upload_2026-08-13.tar.gz`（77 栋房子的场景 JSON + 素材，484MB，sha256 见下）。
**输出模型** = `navforge_work/checkpoints/navforge_ubuntu_2026-08-13/global_step_<N>/actor`（LoRA/全量 FSDP 权重，按 `save_freq=5` 步存一次）。

---

## 2. 代码清单（都在 `NavForge_TEST` 仓库里，分支 `navforge/full-snapshot-2026-08-13`）

| 文件 | 作用 |
|---|---|
| `code/tools/stage_a/corpus.py` | 内容寻址房子语料库（sha256 前12位命名，只追加不覆盖，`verify`/`list --tag` 是唯一取房子的方式） |
| `code/tools/stage_a/thor_render_poses.py` | **渲染主体**：加载 Holodeck house JSON → ai2thor 特定 commit → 找可达 episode → 出图（3视角 RGB + 目标朝向）+ 写 `<seed>.json`（含 house_id/objectgoal/goal_visible_at_start 等元信息） |
| `code/tools/stage_a/derive_facts.py`（`split` 子命令） | **闸门**：算 `disjoint`/`n_val_houses`/`goal_balance_ok`/`top_goal_share`/`contradictions`，训练前必须全过 |
| `code/tools/stage_a/probe_nav_reward.py` | 训前/训后探针：`gt_index_hist`（答案索引是否均匀）、`effective_group_rate`（GRPO 组内是否有区分度，<0.10 是绊线） |
| `code/tools/stage_a/scene_pack.py` | 场景包完整性校验（`check --pack`），解包后第一件事 |
| `code/tools/stage_a/merge_guard.py` / `agent_gate_cite.py` / `pack_receipt.py` | 回执/合并守卫，跟渲染训练本身无关，可忽略 |
| `patches/0001-sage-navdataset-global-choice-index.patch` | **必打**：SAGE 原版 `NavDataset` 先 shuffle 候选图再按 Frontier/Memory **分组重新 enumerate**，答案若是组内唯一成员则展示编号恒为 0——shuffle 被抹掉，"选哪个候选"这个唯一训练目标变成没在训。已发现的四轮历史训练结论因此作废，此补丁修复后重测 1322 样本 GT 索引分布 0.234–0.269（均匀期望 0.25）。**PI 2026-08-11 批准** |
| `patches/0002-sage-ray-trainer-save-step-freq.patch` | **必打**：`RayPPOTrainer` 两处引用了 schema 里根本不存在的字段 `save_step_freq`/`disable_save_limit`（改名没改全的死代码），**训练在 step 0 存档判断处 100% 必崩**，此前这套栈上没人跑过 1 步。**PI 2026-08-13 批准** |

不打这两个补丁 = 要么"选哪个候选"训练结论全部无效（0001），要么训练根本跑不到第一次存档就 AttributeError 崩溃（0002）。**两个都必须打，且只能通过 `patches/` 走 `git apply`，不许手改 SAGE 源码**（项目红线）。

---

## 3. 两个 conda 环境（互不可混装，装的 ai2thor 版本会互相覆盖）

| env | python | 用途 | 关键 pin |
|---|---|---|---|
| `thor-render` | 3.10 | 加载场景+渲染 | `ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897`（**不是** release 5.0.0，release 版加载不了这批 Holodeck 房子）；见 `requirements-thor-env.txt` |
| `szxnzero` | 3.9 | GRPO 训练 | `SAGE/Evolution/requirements.txt` 全量冻结（accelerate/vllm/verl 生态）+ 额外 pin `transformers==4.57.0`（见 `constraints_szxnzero.txt`） |

---

## 4. 渲染的 5 条硬约定（改了数据就是错的，且不会报错）

| 约定 | 值 | 后果 |
|---|---|---|
| FOV | **120°** | 三视角要拼 360°，90° 会留盲区 |
| 分辨率 | **512×512** | 对齐 SAGE 训练侧假设 |
| 三视角命名 | `[(0,""),(-120,"_120"),(120,"_-120")]` 逐字照抄 | 反直觉但是 `process_HM3D_data.py` 的既定格式 |
| sensor 高度 | **1.5m** | SAGE 口径 |
| 输出目录名必须含 `CG-DATA` | — | `data_loader.py` 靠这个字符串分流读取器，不含时**照样吐样本、一条不少、但全部读错**，不报错 |

**目标物体身份读场景 JSON 的 `object_name`/`roomId`，不读 THOR runtime metadata**（Holodeck 物体在 metadata 里 `objectType` 全是 `Undefined`，实测 14/14）。

---

## 5. 数据后处理三步（渲染完 → 能喂训练之前）

1. **`trim_visible_at_start.py`**：把起点就能看到目标的 episode 挪出训练集（不删，移到 `trimmed_visible_at_start/`）——这类样本模型不用探索就能"蒙对"。
2. **`force_split_by_hash.py`**：SAGE 的 `NavDataset` 会**无视你的目录切分**，自己按 `md5(eps_dir) % 10000 / 10000 < val_ratio` 重新分 train/val（`nav_dataset.py:58-66`，默认 `val_ratio=0.2`）。实测：标为 val 的 15 栋里有 10 栋会被它拿去当 train。**做法是给 episode 目录改名（加 `__rN` 后缀）直到它的 md5 落在期望的一侧**，不改 SAGE 代码本身。
3. **`build_split_index.py`** → **`derive_facts split`（闸门）**：五个键必须全过——`disjoint=1`、`n_val_houses>0`、**`goal_balance_ok=1`**、**`top_goal_share≤0.35`**、`contradictions=[]`。历史上有一版数据 `top_goal_share=0.859`（86% 都是闹钟）导致模型不用看问题就能答对，闸门就是为了挡这个。

**按房子的场景族（`initial_*` vs `farm_*`）分层抽样切 train/val**，不要整族划到一边——两族房间数中位数不同（4 vs 6），整族划会让 val 变成分布外测试而非泛化测试。本机实际用的比例 `initial_ 18/4`、`farm_ 44/11`（总 62/15，62 栋渲染成功后经过 trim 剩 55 栋进最终训练集）。

---

## 6. 训练（GRPO / verl）

```
模型        Qwen3-VL-2B-Instruct（本地路径，非在线下载）
算法        GRPO，config 基座 SAGE/Evolution/examples/config_low_mem.yaml
reward      SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n   5（红线：GRPO 优势是组内算的，n 太小等于没训，别为省显存降）
n_gpus      2（本机 2×H100）
save_freq   5 步存一次 checkpoint；val_freq 同
```

本机的真实做法不是"跑固定 N 步"，而是 **`max_steps` 给到 100000 + 外层 watchdog 按 wall-clock（20h 上限）硬停**，因为 verl 长跑偶发卡死，`train_watchdog.sh` 负责监控 `checkpoint_tracker.json` 里的真实进度、判断卡住/崩溃并按上限次数重启。复现时**如果只是想跑通/冒烟，把 `max_steps` 设小（如 20）更省事**；要复现完整规模再套 watchdog 逻辑。

`navforge_pipeline.sh` 把这两种模式都封装成了阶段：`train`（前台跑固定 `$TRAIN_MAX_STEPS` 步，适合冒烟）和 `train_watchdog`（生成看门狗脚本并 `nohup setsid` 后台启动，调用后立刻返回，不阻塞；wall-clock 上限/重启次数/检查间隔通过 `TRAIN_WATCHDOG_*` 环境变量配置）。**`train_watchdog` 不在 `all` 的顺序执行链里**——它是后台长跑的，接进顺序链没有意义，必须单独 `bash navforge_pipeline.sh train_watchdog` 调用；启动后用 `cat $WORK/watchdog_status.txt` 看快照、`tail -f $WORK/watchdog_report.log` 看时间线、`touch $WORK/STOP_TRAINING` 人工叫停。

**日志纪律**：`steps_completed` 必须从 verl 真实输出/`checkpoint_tracker.json` 取，不能手写——历史上出现过手写 `0` 但实际已存到 `global_step_68` 的对不上事故。

---

## 7. 需要从本机拷到新机器的东西

| 内容 | 路径（本机） | 大小 | 备注 |
|---|---|---|---|
| 场景+资产包 | `data/Train_DATA/navforge_upload_2026-08-13.tar.gz` | 484MB | sha256 见下方脚本，`scene_pack check` 必须 `PASS·77 scenes·1073 assets·0 missing·0 tampered` |
| 底模 | `models/Qwen3-VL-2B-Instruct/` | ~4.4GB | 也可在新机器上从 ModelScope/HF 重新下载同名模型替代 |
| 代码仓库 | `NavForge_TEST/`（含 `code/tools/stage_a/`、`patches/`） | — | git clone 即可，**注意当前分支有 2 处未提交改动**（`thor_render_poses.py`、`patches/README.md`）和 1 个未跟踪补丁文件（`0002-...patch`），建议先在本机 `git status` 确认要不要一并提交/带走 |
| SAGE 训练框架 | `SAGE_Pro/SAGE/`（独立仓库，与 NavForge_TEST 平级） | — | `Evolution/` 下是 verl 训练栈 |
| 可选：已渲染的 CG-DATA + 已训 checkpoint | `navforge_work/CG-DATA-HD-{train,val}/`、`navforge_work/checkpoints/` | 数十 GB | 不搬也行，新机器可以重渲/重训；搬过去能跳过渲染直接续训 |

---

## 8. 已知踩坑速查（不复述过程，只记结论）

- **两个 conda env 别混装**：ai2thor release 版和 commit 版互相覆盖。
- **UE/THOR 无头渲染在服务器上用 `--platform cloudrendering`**，比 xvfb 稳；每栋房子起一个新进程渲完就退（`controller.stop()`），**不要长驻 Controller 反复 reset**——已知内存泄漏，每 1–2 栋就可能挂。
- **渲染时别同时训练**：vLLM 默认预占 60% 显存，是崩溃的常见主因。
- **房子只从 `corpus list --tag` 取，不许直接 glob 目录**——语料库是内容寻址+只追加设计，直接 glob 会拿到被污染的现场（历史上真实丢过一次数据）。
- `regret_m`/失败标签必须来自仿真器真实执行，不能从"答对答错"反推。
- `reference_body.py`（冻结执行体）不能改，sha256 校验。

---

## 9. 一键脚本

见随附 `navforge_pipeline.sh`——分阶段 `envs / unpack / patch / corpus / render / postprocess / gate / train / train_watchdog`，可 `bash navforge_pipeline.sh all` 整跑（`all` 用前台 `train`，不含 `train_watchdog`），也可单跑某阶段断点续做。脚本顶部有全部路径变量，改完直接跑。正式规模训练用 `bash navforge_pipeline.sh train_watchdog` 单独起（后台、wall-clock 硬停、崩溃自动重启，见 §6）。
