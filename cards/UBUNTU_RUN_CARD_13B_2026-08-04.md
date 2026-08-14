# Ubuntu 执行卡 · 第十三张 B · 2026-08-04

> **不是新任务，是把卡 13 的 T2 从 50 小时压到约 10 分钟。**
>
> T1（传感器抽取）做得干净，T3 已写。T2 正在后台跑，但 **3–6 分/栋 × 500 栋 ≈ 50 小时**——
> 这个不该忍。原因我查清楚了，也改好了，随卡附带。
>
> **请先停掉当前那个后台任务**，用本卡的分片版重跑。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
```

---

# PART 0 · 50 小时是怎么来的

## 热点一：`_components` 是纯 Python BFS，每条 episode 被调 ~60 次

```
try_targeted:  4 half_lens × 5 fracs = 最多 20 个候选
try_placebo:   最多 40 次随机位置
每个候选都要：stamp → _components → GridPathfinder → geodesic
⇒ 每条 episode 最多 60 次；每栋 10 条 → 600 次；500 栋 → 30 万次
```

而 `holodeck_export._components`（`holodeck_export.py:329`）是**纯 Python `deque` BFS**。
100 m² @ cell=0.05 约 **4 万个可走格** ⇒ 单次 BFS 4 万次格访问 ⇒
**500 栋合计约 120 亿次 Python 层格访问**。这就是主因。

**改法**：`scipy.ndimage.label` —— 它在 2D 的默认结构就是 4 邻域，**语义与
`_components` 完全一致**，但走 C。scipy 本来就是依赖（`navgrid.py:23`、`reference_body.py:33`）。

已在 `knob_wall_targeted.py` 里加了 `_ncomp(free)` 并替换全部 5 处调用；
**`holodeck_export._components` 一字未动**（它还在 selftest 的交叉验证里用着，不能碰）。

## 热点二：房子之间完全独立，却单进程跑

有 128 核。已给 `exp_knob_policy_2x3.py` 加了 `--shard / --n-shards`
（按文件序号取模，**不重不漏**，我验过 4000 个文件 × 32 片的划分）
和 `--merge`（把各片的 `houses` 拼起来重跑 `analyse`，**统计口径与单进程完全一致**）。

**32 片 × scipy 加速 ⇒ 50 小时 → 约 10 分钟。**

---

# T1 · 停掉旧任务，用分片版重跑

```bash
# 先停掉后台那个（按你们的启动方式 kill）
cd "$NAVFORGE_REPO/code"
OUT="$NAVFORGE_WORK/g3_g4_2x3"; mkdir -p "$OUT"

pids=()
for i in $(seq 0 31); do
  ( conda run -n sagenav python -u -m tools.stage_a.exp_knob_policy_2x3 \
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 512 --n-per-house 10 \
      --min-area-m2 100 --gap-m 0.9 --min-ratio 1.2 --seed 0 \
      --shard "$i" --n-shards 32 --out-dir "$OUT" \
      > "$OUT/log_s$i.txt" 2>&1 ) &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "失败分片数 = $fail"

# 合并出报告（不重跑实验）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.exp_knob_policy_2x3 \
  --houses-dir "$PROCTHOR_HOUSES" --out-dir "$OUT" --merge \
  2>&1 | tee "$OUT/merged_report.txt"
```

> `--n-houses 512` 是**总目标**，脚本按 `ceil(512/32)=16 栋/片` 分配，合计 512 ≥ 500（功效要求）。

## 三条自查

- [ ] `失败分片数 = 0`；`$OUT` 下有 **32** 个 `g3_g4_2x3_sXXof32.json`
- [ ] 合并时若报 **"分片之间冻结先验 sha256 不一致"**，说明中途有人动过先验表，**停下**
- [ ] 合并后 `n_houses ≥ 500`

## 一致性验证（**必做，10 分钟**）

分片改动碰的是执行路径，必须证明它没改变结果。**用你们已经跑完的那 3 栋做回归**：

```bash
conda run -n sagenav python -m tools.stage_a.exp_knob_policy_2x3 \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 3 --n-per-house 10 \
  --min-area-m2 100 --seed 0 --out-dir "$NAVFORGE_WORK/g3_regress"
```

拿 `train_00013 / train_00015 / train_00022` 的 `n_paired` 与旧日志比：
**应当分别是 9 / 10 / 10**，逐栋相同。不同就停下报告 —— 那说明 `_ncomp` 与
`_components` 在某些形状上不等价，是必须先查清的正确性问题。

---

# T2 · 卡 13 的判读与不变式原样保留

跑完后照卡 13 的回执格式填。硬不变式不变：

- [ ] 真墙 / 安慰剂 **框外 IoU 都 = 1.000000**
- [ ] 安慰剂 `ratio_placebo_max ≤ 1.001`
- [ ] 命中率与卡 12 同量级（~85%+）
- [ ] `semantic_prior_sha256 = 48cd8df1…`
- [ ] 全部对比以**建筑**为独立单位（脚本已强制）

判读仍是三条，**别加第四条**：

| 结果 | 含义 |
|---|---|
| **G3 过**（`A_sem` vs `A_fbe` 至少一项 CI 不跨 0 且方向为正） | 语义 π 在真·未见过的世界上有效 ⇒ **G1–G4 全过** |
| **★ 交互显著为正** | **v7 主张首次得到支持**——这是论文的核心图 |
| ★ 交互 ≈ 0 或为负 | decoy 不是语义 π 能帮上忙的失败类型 ⇒ 换旋钮（hub / shortcut），**旋钮生长机制已验收，不受影响** |

⚠ **G3 只跑一次**，跑完不许调参重跑。

---

# T3 · 周志补一条（工程教训，值得记）

```markdown
### 33.23 · 一次 300 倍的加速，和它暴露的一个设计问题

2×3 实验单进程预计 **50 小时**。两个原因：

1. `holodeck_export._components` 是纯 Python `deque` BFS，而旋钮的候选搜索
   每条 episode 要调它 ~60 次（20 个真墙候选 + 40 次安慰剂尝试）。
   100 m² @ cell=0.05 约 4 万可走格 ⇒ 500 栋合计约 **120 亿次** Python 层格访问。
   换成 `scipy.ndimage.label`（2D 默认结构即 4 邻域，语义一致）后 C 速度。
2. 房子之间完全独立却单进程跑，而本机有 128 核。加 `--shard/--n-shards` 后 32 片并行。

**合计 50 小时 → 约 10 分钟。**

⚠ 设计问题：`_components` 原本只在**每栋房子一次**的验收路径上用（selftest 交叉验证），
它的复杂度在那里无所谓；旋钮搜索把它放进了**每候选一次**的内循环。
**同一个函数换了调用频次，复杂度假设就失效了。**
处理方式：新增 `_ncomp` 用于内循环，`_components` 保持原样不动
（它还在 selftest 的"栅格连通块 == 门图连通块"不变式里，改它等于改验收）。
```

---

# 回执格式

```markdown
## 执行卡 13B · 回执

### T1 · 分片重跑
- 旧后台任务已停：是/否
- 失败分片数 = ／分片文件数 = （应 32）
- 合并后 n_houses = ／n_pairs =
- 实际耗时 =
- **一致性回归**：train_00013/00015/00022 的 n_paired = ___/___/___（应 9/10/10）

### T2 · 2×3 结果（照卡 13 的表填）
- 硬不变式四条 =
- 六格均值 + 六个对比（脚本直接打表，原样贴回）
- **G3 是否通过** =
- **★ 交互方向与显著性** =
- 三条判读里落在哪一条 =

### T3 · 周志
- §33.23 已写：是/否

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ 不动 `holodeck_export._components`（selftest 的验收不变式在用）
- ❌ 不改任何统计口径——分片只改执行方式，`analyse()` 一字未动
- ❌ 不做 LLM 批量生成、不训练
- ❌ 不调策略参数（`_d13_v2safe` 与 τ 均已冻结）
- ⚠ 一致性回归对不上（不是 9/10/10）就**停下报告**，不要接着跑 500 栋

---

*关联：`UBUNTU_RUN_CARD_13_2026-08-03.md`（判读与不变式在那张卡）、
`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准）、`research_log_2026-W31.md` §33。*
