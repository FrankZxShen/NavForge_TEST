# 交付卡 · 2026-07-31 · 补齐 W4/W3 的可核对产物

> **收件人**：Ubuntu 侧执行 Agent
> **目的**：`PIPELINE_STATUS_2026-07-31.md` 声称的 8 关全过，但交付回 mac 的只有
> 2 个文件。本卡列出**必须补交的 6 项**，每项写明：为什么要、在哪、怎么导、
> 怎么自检、多大、找不到怎么办。
> **不要求重跑任何实验。** 全部 6 项都是已有产物或从已有产物派生。
> **禁止**：批量生成、训练、改科学口径、为了让数字好看而改判据。

---

## 0. 先做这一步：定位产物目录（30 秒，但不做会全盘错）

`PIPELINE_STATUS` 里出现了**两个不同的输出根**：

| 关 | 文中写的产物位置 |
|---|---|
| 第 0 关 | `NAVFORGE_OUT=$NAVFORGE_WORK/out_stage_a` |
| 第 2 关（W4） | `NavForge_TEST/out_stage_a/stage_a/` |
| 第 4 关（W3-a） | `NavForge_TEST/out_stage_a/stage_a/` |
| 第 8 关（W3-b） | `navforge_work/out_stage_a/stage_a/` |

⇒ W4/W3-a 落在**仓库内**，W3-b 落在**工作目录**。后面所有命令都依赖这个，所以先查清：

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"

for d in "$NAVFORGE_REPO/out_stage_a/stage_a" "$NAVFORGE_WORK/out_stage_a/stage_a"; do
  echo "--- $d"
  ls -la "$d" 2>/dev/null | head -20
  ls "$d"/census_semantic_regret_d8v2_*.json 2>/dev/null | wc -l
done

# 兜底：全盘找一次关键产物
find "$NAVFORGE_REPO" "$NAVFORGE_WORK" -maxdepth 4 \
  \( -name 'w4_policy_compare.json' -o -name 'w4_diagnosis.*' \
     -o -name 'w3a_procthor_*.json' -o -name 'census_semantic_regret_d8v2_*' \) \
  -printf '%10s  %p\n' 2>/dev/null | sort -k2
```

**把这段的完整输出原样贴回来**，然后设：

```bash
# 指向真正存放 census_semantic_regret_d8v2_* 的那个目录
export STAGE_A_DIR="<上面查出来的目录>"
export BUNDLE="$NAVFORGE_WORK/delivery_2026-07-31"
```

---

## 1. 六项清单总览

| # | 产物 | 现状 | 怎么来 | 预计大小 |
|---|---|---|---|---|
| 1 | `w4_policy_compare.json` | 应已自动生成 | 直接拷；没有就用现成命令重算（不重跑实验） | ~50 KB |
| 2 | `w4_diagnosis.md` + `w4_diagnosis.json` | 报告说存在 | 直接拷 | 8 KB + 209 KB |
| 3 | W3-a **家具臂汇总数字** | 只有 192 MB 原文件 | 用本卡附带脚本导 | < 20 KB |
| 4 | `holodeck_one_scene.log` | 报告说存在 | 直接拷（**先脱敏**） | 31 KB |
| 5 | `manifest.json` + `run_gate7.sh` | 报告说存在 | 直接拷 | ~3 KB |
| 6 | **per-episode 表** | 不存在，需派生 | 用本卡附带脚本导 | ~5–15 MB |

第 3、6 项（以及三项附加诊断）由**一条命令**一次产出，见 §3。

---

## 2. 逐项说明

### 第 1 项 · `w4_policy_compare.json` —— 最高优先级

**为什么要**：这是"W4 工程闸门 PASS"的**唯一凭据**。`workflow.sh:176` 在三臂跑完后
自动调用 `policy_compare.py`，后者在 `policy_compare.py:301` 默认落盘到
`$OUT/w4_policy_compare.json`。`PIPELINE_STATUS` 第 2 关的产物清单里**没有这个文件**，
所以我无法判断"PASS"是脚本判的还是人写的。

**里面必须有的字段**（照抄自 `policy_compare.py:257-268`，缺任何一项都说明不是它生成的）：

```
engineering_gates_ok           bool      四道闸门总判定
gate_errors                    [str]     逐条失败原因；PASS 时为空
n_pairs                        int       配对成功的 episode 数
health.baseline / .treatment   dict      含 stuck_p99 / stuck_max /
                                         advance_m_per_decision / found_rate
activation                     dict      nontrivial_candidate_rate /
                                         nontrivial_decision_rate /
                                         changed_vs_fbe_decision_rate /
                                         seen_objects_per_decision_median
null_equivalence               dict      alpha=0 逐字段 mismatch（ok/atol/mismatches）
effects[]                      list      7 个指标，各带
                                         building_mean_improvement /
                                         building_bootstrap_95ci /
                                         building_wilcoxon_p_two_sided /
                                         n_buildings / n_episodes /
                                         episode_win_rate / episode_tie_rate
```

**取法**：

```bash
cp "$STAGE_A_DIR/w4_policy_compare.json" "$BUNDLE/"
```

**如果文件不存在**（说明 w4 跑到一半被打断，或有人单独跑的 census）：
**不要重跑实验**，只重算比较层 —— 它是纯读产物的：

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.policy_compare \
  --out "$STAGE_A_DIR" \
  --baseline _d8v2_fbe --treatment _d8v2_sem --null _d8v2_sem_a0 \
  --json-out "$BUNDLE/w4_policy_compare.json" \
  2>&1 | tee "$BUNDLE/w4_policy_compare.stdout.txt"
```

**同时要 stdout**（`w4_policy_compare.stdout.txt`）：它打印的
`[PASS] / [FAIL]` 行和 7 行效应表是人读的版本，JSON 是机读的版本，两个都要。

**自检**：

```bash
python -c "
import json; d=json.load(open('$BUNDLE/w4_policy_compare.json'))
print('gates_ok =', d['engineering_gates_ok'])
print('errors   =', d['gate_errors'])
print('n_pairs  =', d['n_pairs'])
print('act      =', d['activation'])
for e in d['effects']: print(' ', e['metric'], e['building_mean_improvement'], e['building_bootstrap_95ci'], e['building_wilcoxon_p_two_sided'])
"
```

---

### 第 2 项 · `w4_diagnosis.md` + `w4_diagnosis.json`

**为什么要**：semantic v3 的**六项修复全部由它推出**（`PIPELINE_STATUS` §六）。
包括 "max stuck=108 根因：1 个物体 → 1.63× 乘数否决最优路径（+60% 代价）→ 133 次重规划"、
"episode 级改变率 28.2%"、"剂量-反应：>10 次桶 Δreached = −0.20"。
这些结论目前**没有任何可核对的载体**：`research_log_2026-W31.md` 停在 §32.3，没有 §33。

**取法**：

```bash
cp "$STAGE_A_DIR/w4_diagnosis.md" "$STAGE_A_DIR/w4_diagnosis.json" "$BUNDLE/"
```

**顺带把生成它的代码也算进来**：`code/tools/stage_a/w4_diagnose.py` 已随 0731 交付到 mac ✅，
不用再传。但请回答：**它是否使用了 `census_merge.load_shards` 做 tag 精确匹配**？
如果它自己写了 glob，可能踩到 `census_merge.py:44-49` 记录过的那个坑
（`_d8_sem_s*of*` 会吃进 `_d8_sem_starved_s00of24`，样本量静默翻倍）。

**自检**：

```bash
python -c "
import json; d=json.load(open('$BUNDLE/w4_diagnosis.json'))
print(type(d), list(d)[:20] if isinstance(d,dict) else len(d))
"
wc -c "$BUNDLE/w4_diagnosis.md" "$BUNDLE/w4_diagnosis.json"
```

**如果不存在**：如实说"没有落盘"，不要现编一份。那样的话 §六的六项修复就必须
标注为"未经核对的推断"。

---

### 第 3 项 · W3-a **家具臂**的汇总数字（不要传 192 MB 原文件）

**为什么要**：`research_log_2026-W31.md` §30.6 留下的开放问题是——
无家具的 ProcTHOR 世界**明显比真实扫描容易**：

| | ProcTHOR 无家具 | HM3D 真实 |
|---|---|---|
| 找到率 | 92.9% | 82.8% |
| 决策/条 中位 | 8 | 24 |
| 每决策推进 | 1.58 m | 0.84 m |
| 决策级 regret 中位 | 0.64 m | 0.78 m |

§30.5 的 5 栋冒烟提示"家具能补上大部分"。**家具臂跑完了（192 MB 产物在），
但 `PIPELINE_STATUS` 第 4 关只给了一个 ✅，一个数字都没有。**
这是本批交付里科学价值最高的一次测量。

**要的是这一行**（由 §3 的脚本自动算，无需手工）：

```
found_rate / n_decisions_median / advance_m_per_decision_median /
decision_regret_m_median / decision_frac_suboptimal /
stuck_p99 / stuck_max / n_episodes / n_houses / health_checks
```

⚠ **注意口径**：脚本会同时给 `decision_regret_m_median`（池化所有决策，
**这才是能和 §30.6 那张表对照的量**）和 `episode_mean_regret_m_median`
（先按 episode 求均值再取中位）。两者在 W3-b 单场景上分别是 0.559 和 0.985 ——
**差了 76%，不可互换**。请只用前者去对照 §30.6。

---

### 第 4 项 · `holodeck_one_scene.log`

**为什么要**：`PIPELINE_STATUS` 第 7 关写"日志无 LLM 格式解析错误"。
Holodeck 的各生成阶段带重试，**"最终成功"和"一次过"是两回事**。
DeepSeek 与 GPT-4o 的输出格式差异会体现在重试次数上，这直接影响
"能不能批量生成"的可行性判断。

**取法（先脱敏，再拷）**：

```bash
grep -c -iE 'retry|retrying|failed to parse|invalid|exception|traceback' \
  "$NAVFORGE_WORK/holodeck_one_scene.log"

# 脱敏后再拷（即便你确信没有 key）
sed -E 's/sk-[A-Za-z0-9_-]{8,}/<REDACTED>/g' \
  "$NAVFORGE_WORK/holodeck_one_scene.log" > "$BUNDLE/holodeck_one_scene.log"

grep -n 'sk-' "$BUNDLE/holodeck_one_scene.log" || echo "PASS 无 key"
```

**同时回答**：整个生成过程调用了多少次 DeepSeek、耗时多少、有没有阶段重试。

---

### 第 5 项 · `manifest.json` + `run_gate7.sh`

**为什么要**：
- `manifest.json` 是 ProcTHOR 那 500 张图纸的**唯一复现锚点**（dataset / revision /
  split / requested_count / available_in_split）。没有它，W3-a 的 300 栋无法复算。
- `run_gate7.sh` 是唯一记录 Holodeck 实际调用参数的地方。`PIPELINE_STATUS` §七 自己
  把它列为"直接复用"的关键脚本。

**取法**：

```bash
cp "$PROCTHOR_HOUSES/manifest.json" "$BUNDLE/procthor_manifest.json"
sed -E 's/sk-[A-Za-z0-9_-]{8,}/<REDACTED>/g' \
  "$NAVFORGE_WORK/run_gate7.sh" > "$BUNDLE/run_gate7.sh"
```

**自检**：`manifest.json` 里的 `revision` 必须等于
`ab3cacd0fc17754d4c080a3fd50b18395fae8647`（`prepare_procthor_houses.py:21` 的
`LEGACY_REVISION`）。不等就说明用了别的版本，请如实说明。

---

### 第 6 项 · per-episode 表

**为什么要**：有了它，mac 侧可以**自己重做** §4 要求的全部诊断
（worst-20、分桶、按建筑/类别汇总、剂量-反应），不必反复找 Ubuntu 要中间结果，
也能独立复核 `w4_diagnosis` 的结论。原始分片有 ~5.6 GB，不能搬；这张表是它的
无损摘要（丢掉的只有逐候选明细）。

**表结构**：一行 = 一条 episode × 一个臂，48 列，由 §3 的脚本自动生成。

⚠ **一个必须一起看的坑**：`n_decisions` 是 `len(decision_regrets)`，即
"候选 ≥2 且至少 2 个候选有有限 oracle 代价"的**筛后**决策数
（`reference_body.py:896` 的过滤）；`n_frontier_decisions` 才是真实总数。
`PIPELINE_STATUS` 说"每 episode 少 0.73 次决策"——**那是筛后的数**。
到底是真省了决策，还是语义改变了"哪些决策能进筛子"，只有两个数一起看才知道。
脚本两列都导。

---

## 3. 一条命令产出第 3、6 项 + 三项附加诊断

仓库里已新增 `code/tools/stage_a/export_delivery_bundle.py`（**只读**，
不重跑、不改任何模块、不写回 `$NAVFORGE_OUT`）。它直接 import
`census_merge.load_shards` 和 `policy_compare.PRIMARY_FIELDS`，所以口径与闸门同源。

```bash
cd "$NAVFORGE_REPO/code"
mkdir -p "$BUNDLE"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" \
  --out-dir "$BUNDLE" \
  --baseline _d8v2_fbe --treatment _d8v2_sem --null _d8v2_sem_a0 \
  --extra-rollout \
     "$NAVFORGE_WORK/out_stage_a/stage_a/w3b_holodeck_one_scene.json" \
  2>&1 | tee "$BUNDLE/export_delivery_bundle.stdout.txt"
```

产出 6 个文件：

| 文件 | 内容 | 对应 |
|---|---|---|
| `w4_episodes.csv` | 每 episode × 每臂一行，48 列 | **第 6 项** |
| `w3_rollout_summary.json` | 自动汇总 `w3a_procthor_furniture` / `w3a_procthor_rollout` / `w3a_procthor_smoke` / `w3b_holodeck_one_scene`，含三道健康闸门原文 | **第 3 项** |
| `w4_building_effects.csv` | 建筑 × 9 个指标的配对改善量（正数 = 语义更好，符号约定与 `policy_compare` 一致） | 让 mac 侧能自己重做 cluster bootstrap，查是不是少数几栋楼带起了整个效应 |
| `w4_semantic_heterogeneity.json` | **解释 1.78%**：语义乘数在**同一次决策的候选之间**是否异质 | 见下 |
| `w4_worst20.csv` | 卡停最多的 20 条 episode + 完整身份（scene/category/start/goal） | 供定向重跑 |
| `BUNDLE_MANIFEST.json` | 每臂的 tag / episode 数 / 分片文件名清单 / meta / health | 追溯 |

**`w4_semantic_heterogeneity.json` 要解决的问题**（这是我最想要的一个数）：

> `activation` 量的是"multiplier ≠ 1 的候选占比"（45.3%），但**能否翻转 argmin
> 取决于 multiplier 在同一次决策的候选之间是否不同**。`Affinity.score` 对多个观测
> 取 **max**（`semantic_policy.py:136-139`），半径是绕 frontier 的 5 m 球
> （`semantic_policy.py:161-171`），一条 episode 又只看到 ~7 件物体 ——
> 极可能同一次决策的所有候选拿到**同一个** lift ⇒ **齐次缩放 ⇒ 排序不可能改变**。
> 那样 45.3% 非平凡却只有 1.78% 翻转就完全解释了。
> 脚本给出 `homogeneous_decision_rate` 和
> `crosstab_homogeneity_x_changed`，直接判这个假设。
>
> 这与 EXP-046 的"通道饿死"是同一类错误：**量了 A，决策由 B 决定。**

**脚本已在 mac 上用构造数据跑通**（3 臂 × 24 episode + 真实 W3-b 文件），
输出与手工核算一致（W3-b：221 次决策、决策级 regret 中位 0.5594、
有损占比 66.06%、每决策推进 1.615 m）。若在 Ubuntu 上报错，把完整 traceback 发回，
**不要改脚本让它不报错**。

---

## 4. 打包与回传

```bash
cd "$(dirname "$BUNDLE")"
B="$(basename "$BUNDLE")"

# 最后一次脱敏扫描 —— 找到疑似 key 就停下，先轮换再说
grep -rIn -E 'sk-[A-Za-z0-9_-]{8,}' "$B" && \
  { echo "!! 发现疑似 key，停止打包"; exit 1; } || echo "PASS 无 key"

tar czf "${B}.tar.gz" "$B"
du -h "${B}.tar.gz"
sha256sum "${B}.tar.gz" | tee "${B}.sha256"
```

**大小预算**：正常 5–15 MB。若超过 50 MB，**先查是不是把原始分片或 192 MB 的
`w3a_procthor_furniture.json` 打进去了** —— 那两样不要传。

**明确不要传**：

- ❌ `census_semantic_regret_d8v2_*` 原始分片（~5.6 GB）
- ❌ `w3a_procthor_furniture.json`（192 MB，只要汇总）
- ❌ `objathor-assets/`（45 GB）
- ❌ `procthor_houses/*.json`（16 MB，有 manifest + revision 即可复现）
- ❌ 任何未脱敏日志

---

## 5. 顺带请回答的 5 个问题（不用做实验，只要一句话）

1. **6753 vs 6739**：`research_log` §31.2 记首轮 W4 是 **6739** 条 episode，
   `PIPELINE_STATUS` 第 2 关写 **6753**。同 seed / 同 holdout / 同 `n-per-scene` 下
   episode 集合应当逐条相同（`policy_compare` 的配对闸门就是这么验的）。
   这 14 条差异从哪来？
2. **`w4_policy_compare.json` 到底有没有生成？** 第 2 关的产物清单里完全没提它。
3. **补丁范围**：`PIPELINE_STATUS` 第 6 关说补丁改了 `ai2holodeck/main.py`，但仓库里的
   `holodeck_deepseek.patch` 与 0730 **逐字节相同**，只动 `constants.py` /
   `generation/holodeck.py` + 新增 `deepseek_llm.py`，**没有 main.py**。
   是 Ubuntu 上手改了没回写补丁，还是报告写错了？若是前者，请把实际 diff 回传。
4. **`deepseek_api_smoke.py:21` 的默认模型仍是 `deepseek-v4-pro`**（0731 与 0730 相同），
   而实跑用的是 `deepseek-chat`。默认值要不要改回来？不改的话下一台机器不设
   `HOLODECK_LLM_MODEL` 还会踩。
5. **W4 结论有没有回写周志？** `research_log_2026-W31.md` 仍停在 §32.3
   （"下一条可直接执行：跑 w4"），没有 §33。按项目记账纪律，W4 结果应当有一条 EXP 记录。

---

## 6. 回传时按这个格式汇报

```markdown
## 交付卡 2026-07-31 回执

### 0. 产物目录
- STAGE_A_DIR =
- find 输出（原样粘贴）：

### 1-6 项状态
| # | 产物 | 状态 | 大小 | 备注 |
|---|---|---|---|---|
| 1 | w4_policy_compare.json | 已有 / 重算 / 缺失 | | engineering_gates_ok = |
| 2 | w4_diagnosis.md+json | 已交 / 缺失 | | w4_diagnose.py 是否用 load_shards： |
| 3 | W3-a 家具臂汇总 | 已交 / 失败 | | found_rate= 决策中位= 推进= 决策级regret= |
| 4 | holodeck_one_scene.log | 已交 / 缺失 | | 重试次数= DeepSeek 调用次数= |
| 5 | manifest + run_gate7.sh | 已交 / 缺失 | | revision 是否 = ab3cacd0…： |
| 6 | w4_episodes.csv | 已交 / 失败 | | 行数= |

### 附加诊断
- homogeneous_decision_rate =
- changed_rate_given_heterogeneous =
- worst20 里最高 n_stuck_events =

### 5 个问题的回答
1. 6753 vs 6739：
2. policy_compare 是否生成：
3. 补丁是否含 main.py：
4. smoke 默认模型是否改：
5. 周志是否回写：

### 安全
- grep 'sk-' 扫描结果：
- 包大小 / sha256：
```

---

## 7. 本卡不要求你做的事（防止范围蔓延）

- ❌ 不要重跑 W4 三臂（45 min × 3，没有必要——比较层可以只读重算）
- ❌ 不要重跑 W3-a（只要汇总数字）
- ❌ 不要再生成 Holodeck 场景（第 7 关已完成，一次就够）
- ❌ 不要开始 semantic v3 的实现
- ❌ 不要提交、推送
- ⚠ `ISSUE_HOLODECK_CATEGORY_2026-07-31.md` 是**另一条线**，与本卡独立；
  两者可以并行，但**修 issue 不要顺手改 `group_of`**（会作废 W4，理由见该文件 §4）

---

*相关：`ISSUE_HOLODECK_CATEGORY_2026-07-31.md`、`PIPELINE_STATUS_2026-07-31.md`、
`WORKFLOW_STAGE_A_v9.md` §6、`research_log_2026-W31.md` §30.6 / §31.2 / §32。*
