# Ubuntu 执行卡 · 第十八张 · 2026-08-05

> **PI 三项拍板 + 一项术语修订。本卡有一件事必须最先做：撤销泄露的 API key（T0）。**
>
> 本卡的 T2 是**项目立项以来第一次让 Agent 进入 Stage A 回路** ——
> `idea.md §9.1` 那张表里唯一还标着 ❌ 的环节（② 诊断-编译机器）。
>
> **禁止**：把任何 key 写进仓库 / Markdown / `.env` / 日志；批量调用 DeepSeek；
> 训练；动 `group_of` / 冻结先验表（`48cd8df1…`）；用已烧过的房子做行为读数。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_VAL="$NAVFORGE_WORK/procthor_houses_val"
export PROCTHOR_TEST="$NAVFORGE_WORK/procthor_houses_test"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 拍板与修订

## ⛔ T0 · 先撤 key（本卡第一件事，做完再往下）

上一轮 PI 把 DeepSeek key 直接贴进了聊天。这撞上我们自己的红线
（每张卡逐字抄了 14 遍）：**不要把 key 写进仓库、Markdown、`.env`、截图或聊天**。
**该 key 必须当作已泄露。**

```bash
# 1) DeepSeek 控制台：撤销旧 key，生成新 key
# 2) 这样交给脚本 —— 不回显、不进 shell history、不落盘
read -rsp "DEEPSEEK_API_KEY: " DEEPSEEK_API_KEY && export DEEPSEEK_API_KEY && echo

# 3) 冒烟（这是**唯一**允许的额外调用；不批量）
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav python -m tools.stage_a.deepseek_api_smoke

# 4) 打包前必查
grep -rn 'sk-' "$NAVFORGE_WORK" "$NAVFORGE_REPO" | grep -v "grep 'sk-'" | head
```

`deepseek_api_smoke.py:14` 与 `agent_diagnose.py:154` 本来就从 `DEEPSEEK_API_KEY`
环境变量读，**代码侧一个字都不用改**。

- [ ] 旧 key 已撤销（回执里写"已撤销"，**不要写任何 key 本身**）
- [ ] 冒烟通过
- [ ] `grep -rn 'sk-'` 无命中

## 术语修订（PI 指出，已接受）

我此前一直用含糊的"AI"。按 `idea.md §2·C1` 的原文，准确表述是：

> **工具增强的 LLM Agent** 在**设计期**从 grounded 执行中**诊断失败机制**，
> 把诊断**编译**为两类产物：**(a) 可验证的世界生成规格**（旋钮设定 + 参数化约束）、
> **(b) 候选验证判据代码**。测量期 100% 是确定性冻结代码 + 仿真器执行，
> **Agent 的判断绝不充当失败真值标签**。

不是"让 AI 学"，是 **诊断 → 编译 → 检验 → 冻结**。本卡与后续一律用这个说法，
`idea.md` 相关段落在 T3 一并核对。

## 三项拍板

| # | PI 决定 | 落到哪 |
|---|---|---|
| 1 | 主指标 **SR + SPL** | T1（判据与多重性处理见下） |
| 2 | Infinigen **少放量** | T4（后台低优先，**不在关键路径**） |
| 3 | Agent 用 **DeepSeek** | T0 + T2 |

---

# T1 · 语义 decoy 确证实验

## ⚠ 关于「SR + SPL 共同主指标」，有一个我必须先讲清的功效风险

可行性运行（旧房子、仅操纵检验）里两个指标表现差别很大：

```
spl      B−C  −0.0359 [−0.0537, −0.0185]   CI 不跨 0
reached  B−C  −0.0027 [−0.0393, +0.0371]   跨 0，且**建筑级点估计**远小于混合均值(−0.022)
```

**若判据写成「两个都必须过」（合取），SR 很可能把整个实验拖成假阴性** ——
不是因为 decoy 无效，而是 SR 在建筑级上噪声大得多。

所以我把判据写成**共同主指标 + Bonferroni**，既尊重"SR+SPL"，又不自设陷阱：

> **SR 或 SPL 任一** 的 **97.5% CI**（Bonferroni，α/2）不跨 0 且方向为「更差」，
> **且另一个指标方向不得反向**（方向一致性约束）。

后半条是**加严**不是放松：它要求两个指标讲同一个故事，否则不予采纳。
脚本已加 `--ci-alpha 0.025`。**若 PI 要改成合取，请在开跑前说，我改预注册。**

## 规模：250 栋 × **100 条**（不是 50 条）

SR 比 SPL 需要更多样本。按可行性运行外推（128 栋 / 406 配对时 SR 半宽 0.038）：

```
250 栋 × 50 条  × 31.7% ≈ 3,960 配对  ⇒ SR 半宽 ≈ 0.0122
250 栋 × 100 条 × 31.7% ≈ 7,925 配对  ⇒ SR 半宽 ≈ 0.0086   ← 取这个
SPL 在同规模下半宽 ≈ 0.006，效应 −0.036 ⇒ 余量很大
```

**先跑 100 条/栋的体检**（`build_episodes` 的重试预算是 `n×20`，50 条实测满额，100 条未验）：

```bash
cd "$NAVFORGE_REPO/code"
for D in "$PROCTHOR_VAL" "$PROCTHOR_TEST"; do
  conda run --no-capture-output -n sagenav python -m tools.stage_a.precheck_episodes \
    --houses-dir "$D" --n-houses 30 --n-per-house 100 --min-area-m2 100 \
    --out "$D/precheck100.json" 2>&1 | tee "$D/precheck100.txt"
done
```

- [ ] 两边中位数 **≥ 90**。低于 90 就退回 `--n-per-house 50` 并在回执里说明
      （SR 半宽退到 0.0122，仍可跑，但要写进预注册）

## 预注册（**跑前落盘，跑完不许改**）

```markdown
## 语义 decoy 确证实验 · 预注册 修订 1（2026-08-05，先于数据）

- **假设方向（事先声明）**：B（错误方向放高 lift 提示）**比 C 更差**。
- **共同主指标**：`reached`(SR) 与 `spl` 的 `B − C`，建筑级 cluster bootstrap。
- **判据**：任一指标 **97.5% CI**（Bonferroni α/2=0.025）不跨 0 且方向为「更差」，
  **且另一指标方向不得反向**。
- **次要指标**（报告但不参与判定）：`n_frontier_decisions`、`path_len`。
- **⚠ 主指标改动的时机披露**：原预注册（卡 17）写的是 `n_frontier_decisions`。
  本次改为 SR+SPL 是 **PI 在看过 T2b 可行性运行之后**做的决定。理由有三条与该结果
  无关：① 方向性 decoy 的直接后果是效率损失而非决策条数；② 卡 14B 中语义 π 在
  未扰动世界上的 SPL 恰为 `+0.0000 [−0.0021,+0.0021]`，基线精确为零、不混淆；
  ③ SPL 尺度无关，建筑间方差更小。**但时机问题如实记录在此。**
- **操纵检验（硬前置）**：净剂量 ≥ 0.40 条/episode（T2b 三档实测 0.446/0.448/0.508）；
  不过**不解读结局**。
- **阴性对照**：`fbe_arms_max_abs_diff` 必须精确 0；`(C−A)` 在两个主指标上应 ≈ 0。
- **规模与语料**：ProcTHOR **val + test** 全部 ≥100 m² 房子（预期约 250 栋）× 100 条。
  **两个 split 都是从未用过的**；train 剩余的 ~100 栋**留作储备，本次不用**。
- **参数写死**：`--min-dir-contrast 0.5 --k-cues 3 --cluster-r-m 1.5 --seed 0`。
- **只跑一次**，跑完不许调参重跑。
- **反向结果如何记**：若 B 比 C **更好**，那是对"语义先验只是被动过时"的反证，
  原样记录，不得改判据。
```

## 跑

```bash
cd "$NAVFORGE_REPO/code"
for SPLIT in val test; do
  eval D=\$PROCTHOR_${SPLIT^^}
  OUT="$NAVFORGE_WORK/sem_decoy_confirm_$SPLIT"; mkdir -p "$OUT"
  for i in $(seq 0 63); do
    ( conda run -n sagenav python -u -m tools.stage_a.knob_semantic_decoy \
        --houses-dir "$D" --n-houses 200 --n-per-house 100 \
        --min-area-m2 100 --seed 0 --house-offset 0 \
        --k-cues 3 --cluster-r-m 1.5 --min-dir-contrast 0.5 --ci-alpha 0.025 \
        --shard "$i" --n-shards 64 --out-dir "$OUT" \
        > "$OUT/log_s$i.txt" 2>&1 ) &
  done
  wait
  conda run --no-capture-output -n sagenav python -m tools.stage_a.knob_semantic_decoy \
    --houses-dir "$D" --out-dir "$OUT" --merge --ci-alpha 0.025 \
    2>&1 | tee "$OUT/merged_report.txt"
done
```

> `--n-houses 200` 是每个 split 的上限，实际会被通过率卡在 ~141 / ~109。
> **两个 split 分开跑、分开报，最后合并成一份**（合并方式见回执）。

- [ ] 各 64 分片、失败数 0；`fbe_arms_max_abs_diff` **精确 0**
- [ ] 净剂量 ≥ 0.40；`dir_contrast` p10 ≥ 0.5；`detour_ratio` p50 ≈ 2.7
- [ ] 两个主指标的 97.5% CI 与方向；次要指标一并贴回
- [ ] 预计 wall time：~2 h（250 栋 × 100 条 × 31.7% × 6 臂 ≈ 4.8 万 rollout）

---

# T2 · Agent 诊断 → 编译（**第一次让 Agent 进 Stage A 回路**）

规程照 `tools/stage_a/a3_protocol.md`（不重造）。**三条治理红线一条不许破**：

| # | 红线 | 本轮实现处 |
|---|---|---|
| **G1** | Agent 只在设计期出现，判据冻结后运行期零 agent | 产物是**源码文本 + 规格 JSON**，不进任何测量回路 |
| **G2** | **Agent 判断绝不充当失败真值** | `regret_m` / `true_cost_to_goal_m` 是模拟器实跑 + 全图 oracle 的既成事实，写进包的 `hard_rules_for_the_reader` |
| **G3** | **留出房子绝不进包** | 按 **house** 切分，脚本 `assert` 零泄漏并单独落盘留出名单 |

## T2a · 造证据包（零算力，秒级）

随卡附带 `evidence_pack_stale.py`。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.evidence_pack_stale --selftest        # 应 9/9 PASS

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.evidence_pack_stale \
  --cases "$NAVFORGE_WORK/a3_cases/a3_cases.json" \
  --out-dir "$NAVFORGE_WORK/a3_pack" --holdout-frac 0.5 --seed 0 \
  2>&1 | tee "$NAVFORGE_WORK/a3_pack.txt"
```

我在你们回传的 `a3_cases.json` 上先跑过：

```
calib 房子 37 ｜ 留出房子 37（不进包）
样本：亏损大 24 条 ｜ 没亏 16 条        ← **正负例都给**，否则 Agent 必然编出"语义总是坏的"
markdown 11,255 字符（≈5,600 tokens）  ← 一次调用装得下
pack sha256 eb20e329165a5261
```

- [ ] `--selftest` 9/9；`n_holdout_houses` 与 `a3_holdout_houses.json` 已落盘
- [ ] `pack sha256` 与我的一致（不一致说明 a3_cases 有出入，停下报告）

## T2b · 调 Agent（**一次调用，不批量**）

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav python - <<'PY' 2>&1 | tee "$NAVFORGE_WORK/a3_agent.txt"
import json, os
from tools.stage_a import agent_diagnose as AD
pack = json.load(open(os.environ["NAVFORGE_WORK"] + "/a3_pack/a3_stale_pack.json"))
md   = open(os.environ["NAVFORGE_WORK"] + "/a3_pack/a3_stale_pack.md").read()
msgs = [
    {"role": "system", "content":
     "你是设计期的诊断-编译 Agent。你的输出**不是**失败标签，只是对既成事实的解释与"
     "可被证伪的规格。只输出一个 JSON，含 mechanisms[] 与 generation_specs[]。\n"
     + "\n".join("- " + r for r in pack["hard_rules_for_the_reader"])},
    {"role": "user", "content": md + "\n\n请按契约输出 JSON。"},
]
txt = AD.call_agent(msgs, provider="deepseek", temperature=0.2, max_tokens=4000)
open(os.environ["NAVFORGE_WORK"] + "/a3_pack/agent_raw.json", "w").write(txt)
print(txt[:3000])
PY
```

**⚠ 只调一次。** 输出不合契约就把 `problems` 记下来、**回传原始输出**，
不要反复重试刷答案 —— 那等于用重采样挑一个好看的结果。

## T2c · 机器可读闸门

```bash
conda run --no-capture-output -n sagenav python - <<'PY' 2>&1 | tee "$NAVFORGE_WORK/a3_gate.txt"
import json, os
W = os.environ["NAVFORGE_WORK"]
txt = open(W + "/a3_pack/agent_raw.json").read()
pack = json.load(open(W + "/a3_pack/a3_stale_pack.json"))
ids = {d["decision_id"] for k in ("decisions_semantics_hurt", "decisions_semantics_fine")
       for d in pack[k]}
obs = set(pack["observable_at_decision"]); post = set(pack["posthoc_only"])
s = txt[txt.find("{"): txt.rfind("}") + 1]
r = json.loads(s)
problems = []
for m in r.get("mechanisms", []):
    for ref in m.get("evidence_decisions", []):
        if ref not in ids:
            problems.append("引用了不存在的决策：%s" % ref)
    sig = json.dumps(m.get("observable_signature", ""), ensure_ascii=False)
    for f in post:
        if f in sig:
            problems.append("observable_signature 里用了事后 oracle 量 %s（拿答案定义问题）" % f)
    if not m.get("competing_explanation"):
        problems.append("机制缺 competing_explanation")
for g in r.get("generation_specs", []):
    for k in ("falsifiable_prediction", "prediction_metric",
              "expected_direction", "control_condition", "spec_type"):
        if not g.get(k):
            problems.append("规格缺 %s" % k)
    if g.get("spec_type") not in ("structural", "semantic_prior"):
        problems.append("spec_type 非法：%r" % g.get("spec_type"))
print("机制 %d 条 / 规格 %d 条" % (len(r.get("mechanisms", [])), len(r.get("generation_specs", []))))
print("闸门问题 %d 条：" % len(problems))
for p in problems: print("  -", p)
json.dump({"passed_gate": not problems, "problems": problems, "parsed": r},
          open(W + "/a3_pack/agent_checked.json", "w"), ensure_ascii=False, indent=1)
PY
```

- [ ] `passed_gate` 与 `problems` 原样贴回
- [ ] **没过闸门就到此为止**，不要往下做检验（`a3_protocol §4`）

## T2d · 留出检验（过了闸门才做）

Agent 给的每条 `falsifiable_prediction` 要在**它从未见过的 37 栋留出房子**上验：
按 `control_condition` 取对照、按 `prediction_metric` 比较、方向须与
`expected_direction` 一致，统计**按建筑分组**。

**本卡只要求把「怎么验」写成一页方案**（`A3_HOLDOUT_PLAN.md`），**先不跑** ——
具体验法取决于 Agent 给的是什么规格，我看到再写脚本。

- [ ] `A3_HOLDOUT_PLAN.md` 已写（每条预测 → 用哪个留出子集 / 对照 / 指标 / 统计）

---

# T3 · idea.md 回写（零算力）

- `§9.3` 语义提示行：v1 饱和 → **v3 定向 decoy 已建成**（自测 9/9、可行性剂量 0.448、
  方向对比闸门），确证进行中
- `§7 D9`：补"(a)(b) 双线本轮进展"
- `§9.2 a3''`：从"靶子已选定" → **"证据包已建成（37 calib / 37 holdout），Agent 首次入环"**
- `§9.1` 第 ② 行：❌ → 🟡（**首次有产物，待闸门与留出检验**）
- **全文把"AI"改成"Agent"**，并确认 C1 的表述是"诊断 → 编译为生成规格 + 判据代码"

- [ ] `diff` 只落在上述位置

---

# T4 · Infinigen 少量放量（**后台、低优先、不在关键路径**）

PI 定"少放量"。生成太慢（无竞争约 30 min/场景，有竞争时实测 3 h），所以：

```bash
conda activate infinigen
cd "$INFINIGEN"
for S in 44 45 46 47 48 49; do
  nice -n 19 python -m infinigen_examples.generate_indoors \
    --seed $S --task coarse --output_folder "$NAVFORGE_OUT/gen_$S" \
    -g fast_solve.gin overhead.gin \
    -p compose_indoors.terrain_enabled=False \
       compose_indoors.invisible_room_ceilings_enabled=True \
    > "$NAVFORGE_OUT/gen_$S.log" 2>&1
done
```

**规矩照卡 15**：`nice -n 19`、**一次一个**、T1 跑着的时候先别开；
每 30 分钟看一眼 T1 的分片进度，掉 20% 以上就 `pkill -f generate_indoors`。

目标是凑够 **8 个场景**，用途只有一个：**在第二语料上复现插墙 decoy 的效应**
（存在性验证，不是确证）。**放量到 100+ 场景仍须 PI 再次拍板。**

- [ ] 生成到几个、每个耗时、T1 有没有被拖慢

---

# 回执格式

```markdown
## 执行卡 18 · 回执

### T0 · key
- 旧 key 已撤销 = （**不要写 key 本身**）／ 冒烟 = ／ grep 'sk-' 无命中 =

### T1 · 语义 decoy 确证
- precheck100 中位数 val/test = ／ 实际用的 --n-per-house =
- 各 split：n_houses / n_pairs / 净剂量 / dir_contrast p10 / detour p50 / fbe_arms =
- **两个主指标 97.5% CI**（SR、SPL）= ／ 方向是否一致 =
- 次要指标（决策数、路长）= ／ (C−A) =
- **判决**（按预注册）= ／ wall time =

### T2 · Agent 诊断-编译
- evidence_pack_stale --selftest = （应 9/9）／ pack sha256 = （应 eb20e329165a5261）
- calib/holdout 房子数 = ／ 留出泄漏检查 =
- Agent 调用次数 = （**应为 1**）／ 模型 = ／ 机制 n 条 / 规格 n 条 =
- **passed_gate =** ／ problems 全文 =
- agent_raw.json 与 agent_checked.json 已打包 =
- A3_HOLDOUT_PLAN.md 已写 =

### T3 · idea.md
- diff 落点 = ／ "AI"→"Agent" 已全文替换 =

### T4 · Infinigen
- 生成到几个 = ／ 单场景耗时 = ／ 是否拖慢 T1 =

### 打包
- grep 'sk-' = ／ 包大小 = ／ sha256 =
```

---

# 本卡不做的事

- ❌ **不把任何 key 写进文件/日志/回执**
- ❌ **不批量调用 DeepSeek**（T2b 只调一次；输出不合格就回传，不重试刷答案）
- ❌ 不让 Agent 的判断充当失败真值（G2）
- ❌ 不让留出房子进证据包（G3）；不在留出房子上给 Agent 看任何东西
- ❌ 不在闸门未过时做留出检验
- ❌ 不用 train 剩余的 ~100 栋（留作储备）
- ❌ 不动 `group_of` / 冻结先验表；不训练；不上 GPU
- ❌ Infinigen 不超过 8 个场景
- ⚠ `fbe_arms_max_abs_diff ≠ 0` ／ 任一 `--selftest` 不全 PASS ／ 净剂量 < 0.40
  ／ 检测到留出泄漏 —— 任一出现就**停下报告**

---

*关联：`tools/stage_a/a3_protocol.md`（诊断-编译规程与三条红线）、
`UBUNTU_RUN_CARD_17_2026-08-05.md`（证据来源）、
`logs/idea.md` §2·C1 / §7 D9 / §9.1② / §9.2 a3'' / §9.3。*
