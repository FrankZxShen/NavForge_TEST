# Ubuntu 执行卡 · 第三十五张 · 2026-08-08

> 🚩 **PI 换档指令（2026-08-08）：加快进度，不要反复做严谨验证。**
> **走乙（把生成器踢出关键路径）＋ 丙（栅格 C1 并行低成本对照）。**
> **5 张卡内必须开始：Agent 诊断 → 课程控制器 → 训 π → 回①。**
> **π 用 Qwen3-VL-2B（已有）；诊断 Agent 优先 DeepSeek，不行就换本地 Qwen3-VL-2B。**

## 工作方式改了，请照新的来

| 之前 | 从本卡起 |
|---|---|
| 每个工具十几条自测、每张卡一个诊断 | **只保留两条硬纪律**（见下），其余能跑就往前推 |
| 发现缺陷 → 变成下一张卡 | **缺陷记进回执，不阻塞主线**，除非它挡住下一步 |
| 一张卡一个问题 | **一张卡推进一整段** |

**只保留的两条**（这两条各自已经害我们损失过一整个来回，成本远低于收益）：

1. **语料不许丢** —— 房子一律进内容寻址语料库，实验只从库里取
2. **打包前跑 `merge_guard`** —— 我这边的纪律，防止覆盖你们的修改

**其余全部下调**：自测够用即可、不追求穷尽、不为一个数字再开一张卡。

---

# 五张卡到闭环（路线图，先看全貌）

| 卡 | 干什么 | 出什么 |
|---|---|---|
| **35（本卡）** | 修生成器接线 → **一次造 ~150 栋** → 冻结进语料库；丙线搭栅格 C1 骨架 | 冻结语料库 + 丙线骨架 |
| **36** | 全语料渲染成 CG-DATA（FOV120/512）→ **训第一轮 π（GRPO, Qwen3-VL-2B）** | 训过的 π + 失败轨迹 |
| **37** | 从训后 π 的失败产出证据包 → **Agent 诊断** → 过引用闸门 → 出旋钮 spec | 机器产出的旋钮 spec |
| **38** | spec → 编译 → 造第二批场景 → 验收 → 进课程 | 课程语料 |
| **39** | 用课程重训 π → 对照（随机课程 vs 诊断课程）→ **回①** | C1 闭环首次成立 |

**本卡的唯一使命：把生成器变成一次性的语料生产者，然后再也不碰它。**

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export CORPUS="$NAVFORGE_WORK/corpus"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 34 的三条结论（不展开，只记账）

1. **`c30_houses` 确认丢失** —— 87% stuck 的现场没了。我上一轮说你们"跑错房子"，
   实情是**目录被复用、glob 照样命中**。这条批评我收回，**根因是没有留存制度**。
2. **G1 诊断正确**。我把你们贴的原始输出录进修复器验算：
   `bathroom × bedroom2 重叠 3 m²`，`1 轮修好、保留 80%` —— **和你们报的完全一致**。
3. **G2 的 0.2 是接线位置问题**：修复器被放在重试环**之后**。挪到**校验之前**即可。

⚠ 顺带两个我的修复（已在包里，不用你们做）：
`floorplan_repair` 现在会报 **`lost_adjacencies`**（裁边会拆掉共边，**门只能开在共边上**，
在你们那份真实数据上实测拆掉了 `bedroom2 ↔ living room`）；
`check_receipt` 改三态（卡 34「完成3/阻塞2」被打成 `[PASS]`，那是我的 bug，现在是 `PARTIAL`）。

---

# PART 1 · 乙线：一次造够，冻结，然后不碰

## 1.1 修接线（预期 0.2 → ~1.0）

把 `floorplan_repair.repair_rooms` 挪到 **解析出矩形之后、合法性校验之前**：

```
LLM 响应 → 解析矩形 → 【★ 修复器】→ Holodeck 校验 → 通过则继续 / 不过才重试
                       ↑ 现在它在重试环之后，所以 4/5 根本没走到
```

**跑 5 条 query 确认成功率 ≥ 0.8 就往下走，不达标再说。** 别为这个开新卡。

## 1.2 顺手解 300s 超时

物体放置阶段超时。**先试最省事的两条**：调大超时；`objects_on_top` 减量。
两条都不行就**记进回执、跳过那些超时的房子**——反正我们要的是数量，不是每一栋。

## 1.3 ★ 一次造 ~150 栋，全部进语料库

用卡 33 那 13 条 query（已有 `c33_queries.json`），每条造 ~12 栋。

```bash
python -m tools.stage_a.corpus --root "$CORPUS" add --tag c35_batch1 \
  "$NAVFORGE_WORK/c35_gen/*/*.json"
python -m tools.stage_a.corpus --root "$CORPUS" verify
```

**语料库的三条制度**（`corpus.py`，6/6 自测）：内容寻址（sha256 前 12 位命名，**覆盖不可能发生**）、
**只追加**（没有 delete）、清单 `manifest.jsonl` 带标签。

**从今往后：实验只许 `corpus list --tag ...` 取房子，不许直接 glob 目录。**
这就是卡 33 那个事故的根治 —— 目录被填了别的东西，glob 会中招，**语料库不会**。

**并发**：卡 33 建议 4 路。**直接上 4 路，不用再测。** 150 栋 × 18 min ÷ 4 ≈ **11 小时**，
挂后台跑，别等。

⚠ **过程中每造完一批就 `corpus add` 一次**，别攒到最后 —— **中途挂了也不丢**。

## 1.4 房子健康 + 相机（合并成一步，别单独开实验）

造完之后一次性过 `--health-only`，不健康的**留在库里但打标签** `unhealthy`，
渲染时按标签排除。相机固定 **FOV=120 / 512×512**（对齐 SAGE），**不再做对照实验**。

顺手加一行验证：渲染时打印 `event.metadata["fov"]`，**看它是不是 120**。
是就完事，不是就报一行——**卡 34 那个 1.056 vs 1.33 的疑问，一行结案。**

---

# PART 2 · 丙线：栅格 C1 骨架（低成本并行）

**目的**：在 Holodeck 那条线跑生成的同时，**用毫秒级的栅格世界把 C1 的闭环逻辑先转起来**。
零 LLM 在生成环里、零 THOR、零 18 分钟。

**四样东西卡 1–19 就有了，直接串起来即可**：

```
world_dsl.py          闭合词表 + 配对对照 + 生成即拒绝（649 行，已建）
reference_body.py     冻结 FrontierBody（E1/E2/E3）
semantic_prior.py     冻结先验 48cd8df1
agent_gate_cite.py    引用自洽闸门（卡 30 建，10/10）
```

**本卡只要跑通这一圈，不追求效应量**：

```
① 冻结 π 在 ~200 个栅格世界上跑 → 收集失败决策
② 打包成证据包（evidence_pack_stale.py 现成，prompt 已全英文）
③ 喂给 Agent → 出机制 + 旋钮 spec
④ 过 agent_gate_cite（引用自洽）+ agent_gate_stale（字段完整）
⑤ 报：几条机制过闸、spec 长什么样
```

**判据只有一条：这一圈能不能自动跑完。** 效应量、显著性**本卡一概不看**。

⚠ **Agent 用哪个**：先试 DeepSeek（已接好）。**报错/质量差就换本地 Qwen3-VL-2B**
（`/workdir/szx/LLM_data/Qwen3-VL-2B-Instruct`，vLLM 起个 server，**不用 key、不限速**）。
**换了就在回执里说一句，不用问我。**

---

# PART 3 · 交付

```bash
python -m tools.stage_a.corpus --root "$CORPUS" verify        # 必须 PASS
python -m tools.stage_a.check_receipt --manifest "$NAVFORGE_REPO/c35_manifest.txt" \
  --root "$NAVFORGE_WORK" --blocked "$NAVFORGE_WORK/c35_blocked.txt" \
  --out "$NAVFORGE_WORK/c35_receipt_check.json"
```

`PASS` 或 `PARTIAL` 都可以发（**`PARTIAL` 要有三段式阻塞声明，别写在 `#` 注释里**）。
`FAIL`（有段落既没产物也没声明）不许发。

**tar 回执至少含**：`c35_receipt.md`、`c35_receipt_check.json`、`c35_blocked.txt`、
`corpus/manifest.jsonl`（**不用打包房子本体，太大；清单能证明现场在**）、
`c35_gen_stats.json`、丙线的机制/spec 输出、改动过的代码。

---

# PART 4 · 回执模板（**简版，别写长**）

```markdown
## 执行卡 35 · 回执

### 乙线
- 接线修复后 success_rate = __（5 条 query）
- 300s 超时：解了 / 跳过 __ 栋
- **语料库：入库 __ 栋 ｜ verify = PASS/FAIL ｜ 标签 __**
- 健康闸门：健康 __ / unhealthy __
- **metadata["fov"] 实际值 = __**（要 120）
- 总耗时 __ h ｜ 并发 __ 路

### 丙线（栅格 C1）
- 跑通没有 = 是/否
- 用的 Agent = DeepSeek / Qwen3-VL-2B（换了就说一句为什么）
- 产出机制 __ 条 ｜ 过引用闸门 __ 条 ｜ spec __ 条
- **贴一条 spec 原文**

### 挡住下一步的问题（只写这类，其余不用写）
-

### 闸门
- corpus verify __ ｜ check_receipt = PASS/PARTIAL ｜ merge_guard __
```

---

# PART 5 · 红线（**精简版**）

1. **语料不许丢**：房子一律 `corpus add`；实验只从 `corpus list` 取。
2. **不动 `group_of` / 冻结先验表**（`48cd8df1…`）——只读。
3. **不改 `reference_body.py`**（冻结执行体）、**不改 SAGE 源码**。
4. Holodeck 的改动走幂等补丁脚本。
5. key 不进回传文件。
6. 进入模型上下文的文本一律英文。
7. 不提交、不推送。

> **不在红线里的事，自己判断，往前推。** 遇到岔路选**能最快到下一张卡**的那条，
> 把选择写进回执一句话即可 —— **不用等我拍板**。

---

# 附 · 状态

```
生成器            ⬅ 本卡修接线 + 一次造够 + 冻结（之后不再碰）
语料留存          ✅ corpus.py（内容寻址 / 只追加 / 清单）
C1 闭环逻辑       ⬅ 本卡丙线在栅格上先转起来
训 π              → 卡 36
Agent 诊断        → 卡 37（丙线本卡先跑通形式）
课程控制器        → 卡 38
回①闭环          → 卡 39
```
