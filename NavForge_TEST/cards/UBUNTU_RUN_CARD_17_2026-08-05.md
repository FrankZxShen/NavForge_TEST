# Ubuntu 执行卡 · 第十七张 · 2026-08-05

> 卡 15 和卡 16 我都核完了。**四件事要改，其中三件是我写错了判据或代码，不是你们的问题。**
> 你们两次都在该停的地方停了（T5 的重放、卡 15 的三条 FAIL），执行是对的。
>
> 本卡：**修好 (a) 线的重放 → 上语义 decoy 旋钮 v3 → 用正确判据复判 Infinigen → 语料兜底。**
> 仍然**不消耗新语料**（v3 只做可行性与剂量，确证放卡 18）。
>
> **禁止**：放量生成、训练、动 `group_of` / 冻结先验表（`48cd8df1…`）、
> 用 offset 4000 那批房子做任何新的**行为**读数。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export NAVFORGE_OUT="$NAVFORGE_WORK/infinigen_probe"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 四条核查结论

## ① 卡 16 T5 的失败方式**证明了重放是对的**（我的两个 bug）

失败全部落在 `total_regret_m`，差值 ~1e-13：

```
A_fbe.total_regret_m  64.08441948000075  vs  64.08441948000117   Δ = 4.2e-13
```

`KEYS` 是**顺序比对、第一个不等就退出**，顺序是
`reached, spl, path_len, n_decisions, n_frontier_decisions, total_regret_m, …`。
80 条全部卡在第 6 个 ⇒ **前 5 个（含 `path_len`、`n_frontier_decisions`）全部逐位相等**。

> **rollout 重放是逐位忠实的；不一致的只有评分器，而且是 1e-13 的浮点噪声。**

两个 bug 都在我这儿，已修：
1. `run_arm` 漏了 `**FAST_GEO` —— 正式跑走 `fast_geodesic=True`，重放走原路径，
   Dijkstra 累加顺序不同（正是卡 14B T2 量到的 1.5e-13）。
2. `verify()` 用 `!=` 精确比浮点 —— 而我自己在卡 14B T2 定的判据是
   "离散量精确相等 + 连续量 ≤1e-9"。现已改成那个判据。

## ② 卡 16 T3 的剂量天花板：不是"加不够"，是**加错了方向**

| k | changed_rate A/C/B | 净剂量 |
|---|---|---|
| 3 | 4.30 / 3.75 / **4.78%** | **+0.376** |
| 6 | 4.32 / 3.45 / **2.97%** | −0.189 |
| 10 | 4.33 / 3.37 / **2.35%** | −0.451 |

k≥6 时高 lift 臂反而**低于**中性臂，且单调。机制清楚：

> **`Affinity.score` 取 max ⇒ 语义是「对比」信号，不是「水平」信号。**
> 我把 k 件高 lift 提示物撒在**目标周围一圈**，k 越大越多 frontier 同时被抬到 2.7
> ⇒ frontier 之间的差异被抹平 ⇒ 语义排序塌回 FBE。中性臂不抬地板，反而保住了差异。

**⇒ 加 k 跨不过去，必须换放法。** 见 T2。

## ③ 卡 15 的三条 FAIL：**两条是我的判据写错了**

我拿你们回传的 CSV 在本地逐条查清：

**① 连通性 —— 真问题，根因与修法都验证过了**

```
只有地板并集       ⇒ 1 块，185.2 m²      ← 地板本身连通
地板 + wall_boxes  ⇒ 12 块 / 15 块        ← 墙把每个门口都封死了
```

门在 geom 里是 `class=furniture`、名字含 `Door`。`extract_walls.is_wall` 因为
"名字含 factory"把它排除了，`extract_furniture` 又按名字把 door 丢了 ——
**门两头都没人管**。而相邻两房各有自己的墙壳、门洞只开在其中一侧，两层叠起来就封死。
修法：把门 prim 的 bbox 外扩后从墙里挖回可走（限制在地板范围内）。

**而且"连通块必须 == 1"这条判据本身就是错的**：HM3D 也不是单连通
（`pathfinder_api.pick_main_component_seed` 就是为此存在），ProcTHOR 是靠
`is_fully_connected` 过滤掉 28.3%。该问的是**"主块够不够大"**。

**② 覆盖率 —— 我把判据写成了比率，而该看的是密度**

先修了归一化（`Factory\b` 的 `\b` 匹配不到下划线；`_spawn_asset_…` 整段没剥）：

```
v1: 'table dining factory spawn asset'   →   v2: 'table dining'
```

**但覆盖率一点没变** —— 卡住的是 `group_of` 的词表里没有
`ceiling light / bottle / bowl / jar / book stack`。而**不许动 `group_of`**（红线）。
换成功能量看，结论完全相反：

```
Infinigen 可映射语义地标密度 12.9 件/25 m²
ProcTHOR 参照（§33.18）      6.34 件/25 m²（而且那是**全部**物体，不是可映射的）
```

**用修好的导出器 + 修好的判据，我在本地把你们回传的两个场景重跑了一遍：**

```
[inf42] 可走 129.0 m²（主块 108.0, 83.7%）｜ 房间主块内 4/5 ｜ 挖门 3 ｜ ✅
        配对 6 条 IoU_min=1.000000 安慰剂max=1.0000 ✅
[inf43] 可走 151.9 m²（主块 139.0, 91.5%）｜ 房间主块内 5/5 ｜ 挖门 4 ｜ ✅
        配对 6 条 IoU_min=1.000000 安慰剂max=1.0000 ✅
① PASS 2/2 ｜ ③ PASS ｜ ② 待你们跑（本地没有 ProcTHOR 房子，density 基线算不出来）
```

> **③ 通过意味着最关键的一件事：A/C/B 配对干预机制在 Infinigen 世界上原样成立
> （框外 IoU 精确 1.000000、安慰剂 ratio 1.0000）。Infinigen 语料路线没有被否掉。**

⚠ 一个诚实的保留：Infinigen 可映射物体里 **`storage` 占 56%**，而 storage 的先验最弱
（对角 1.39）。所以"**有信息的**密度"没有 2× 那么好。这条写进回执，别当成"Infinigen 更好"。

## ④ 语料账

ProcTHOR train 剩约 **130–150 栋**；Infinigen 现有 2 个场景。
**两条腿都要补**，见 T3 / T4。

---

# T1 · 修好的重放：解锁 (a) 线（~1 h）

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.replay_2x3_case \
  --houses-dir "$PROCTHOR_HOUSES" \
  --cases "$NAVFORGE_WORK/stale_cases.json" --max-cases 80 \
  --n-per-house 50 --min-area-m2 100 --seed 0 \
  --verify-against "$NAVFORGE_WORK/g3v2_2x3/g3_g4_2x3_merged.json" \
  --out-dir "$NAVFORGE_WORK/a3_cases" \
  2>&1 | tee "$NAVFORGE_WORK/a3_cases.txt"
```

- [ ] `n_verify_failed = 0`，`n_ok ≈ 80`
- [ ] 每条打印的 `max|Δ|` 记下来 —— **应当是 0.000e+00**（补了 `FAST_GEO`，代码路径同一条）。
      若是 ~1e-13，说明 `FAST_GEO` 没生效（`reference_body` 没打卡 14B T2 的补丁），
      仍在容差内可用，但要在回执里写明。
- [ ] `a3_cases.json` 打包回传（含每决策点的候选 frontier、语义乘子、oracle 代价）

> 让 Agent 看这批证据、提"语义先验何时过时"的判据，是**卡 18**。
> 那一步要守 idea §2·C1 的不变式：Agent 只在**设计期**出现，判据一旦冻结即不可变
> 确定性代码，**agent 的判断绝不充当失败真值标签**。

---

# T2 · 语义 decoy 旋钮 v3（PI 已选 decoy 方向）

随卡附带 `knob_semantic_decoy.py`。它与插墙旋钮**同构**：

```
try_targeted(墙)     找 start→target 最短路，把墙插在**路上**            → 逼它绕
pick_decoy_region    找一个「离起点代价相当、但去了不会更接近目标」的区域，
                     把 k 件高 lift 提示物**全堆在那儿**                  → 骗它走偏
```

三臂仍是 **A 原始 / C 中性提示（同一批位置） / B 高 lift 提示**，
几何逐格相同，**FBE 三臂必须逐位相同**（不为 0 直接退出码 2）。

**强度闸门换成「方向对比」**（v2 那种"多少采样位置被抬高"在这里不适用）：

```
dir_contrast = [score_B(错误方向) − score_B(正确方向)]
             − [score_C(错误方向) − score_C(正确方向)]      ≥ --min-dir-contrast
```

正确方向的代表点取**最短路上距起点测地距离与 decoy 点最接近**的那个 ——
这样比的才是**方向**，不是距离。它仍然**只看世界不看 rollout、两臂对称、策略无关**。

## T2a · 自测（秒级，先跑）

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.knob_semantic_decoy --selftest
```

我本地 9/9 PASS（合成"两条岔路等长、一条通目标一条绕路"的世界）：

```
[PASS] decoy 落在**上**横廊（错误方向）   [PASS] ref 落在**下**横廊（正确方向）
[PASS] 绕行比 > 1.5           got=3.12   [PASS] 方向对比 > 1.0      got=1.697
[PASS] 中性臂几乎不抬        got=0.163   [PASS] 提示物不污染正确方向  got=1.0
```

- [ ] 9 条全 PASS（不全 PASS 就停下报告）

## T2b · 可行性 + 剂量：**用旧房子，只读操纵检验量**

```bash
for MC in 0.3 0.5 1.0; do
  OUT="$NAVFORGE_WORK/sem_decoy_mc$MC"; mkdir -p "$OUT"
  for i in $(seq 0 63); do
    ( conda run -n sagenav python -u -m tools.stage_a.knob_semantic_decoy \
        --houses-dir "$PROCTHOR_HOUSES" --n-houses 128 --n-per-house 10 \
        --min-area-m2 100 --seed 0 --house-offset 0 \
        --k-cues 3 --cluster-r-m 1.5 --min-dir-contrast "$MC" \
        --shard "$i" --n-shards 64 --out-dir "$OUT" \
        > "$OUT/log_s$i.txt" 2>&1 ) &
  done
  wait
  conda run --no-capture-output -n sagenav python -m tools.stage_a.knob_semantic_decoy \
    --houses-dir "$PROCTHOR_HOUSES" --out-dir "$OUT" --merge \
    2>&1 | tee "$OUT/merged_report.txt"
done
```

**只许读五个量，不许读任何 B−C 的行为效应**（房子是旧的）：

| # | 量 | 期望 |
|---|---|---|
| ① | `fbe_arms_max_abs_diff` | **精确 = 0** |
| ② | **净剂量**（B−C 的改变决策数/episode） | 目标 **≥ 0.76**（v1 是 0.222，v2 最好 0.376） |
| ③ | `dir_contrast` p10/p50 | p10 应 ≥ 设定的 `--min-dir-contrast` |
| ④ | `detour_ratio` p10/p50 | 应 **> 1.3**（decoy 区域确实是绕路） |
| ⑤ | 接受率 + `skips` 明细 | 太低说明选区条件过严，记 `no_region` / `weak_contrast` 各弃了多少 |

**产出 = 一张三行表**（`min_dir_contrast ∈ {0.3, 0.5, 1.0}`），选 **② 达标且 ⑤ 最高**的那一档。

**停机条件**：① 不为 0 ／ 三档 ② 全部 < 0.4 ／ 接受率全部 < 15% —— 任一出现停下报告。

## T2c · 预注册（**跑前写死，本卡不执行确证**）

```markdown
## 语义 decoy 确证实验 · 预注册（2026-08-05，先于数据）

- **假设方向（事先声明）**：B（错误方向放高 lift 提示）**比 C 更差**。
  依据：卡 14B 已测出拓扑扰动后先验会变成过时情报（★ 交互三指标一致为负、
  剂量-反应成立）；直接在语义通道里造假线索应产生**同向、更大**的伤害。
- **主指标**：`n_frontier_decisions` 的 `B − C`（建筑级 cluster bootstrap）。
- **判据**：95% CI 不跨 0 **且方向为「更差」**（决策数增加）。
- **操纵检验（硬前置）**：净剂量 ≥ T2b 选定的那一档实测值；不过**不解读结局**。
- **阴性对照**：`fbe_arms_max_abs_diff` 必须精确 0；`(C−A)` 应 ≈ 0。
- **规模与语料**：≥400 栋**未用过**的房子 × 50 条；来源见 T3/T4，**跑前定死、只跑一次**。
- **反向结果如何记**：若 B 比 C **更好**，那是对"语义先验只是被动过时"这一解释的
  反证，须原样记录，不得改判据。
```

---

# T3 · Infinigen 复判（用修好的导出器与判据）

**不需要重新生成场景**，USD 还在盘上；甚至连抽取都不用重跑 —— 修的是导出层。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.infinigen_export --selftest      # 应 10/10 PASS

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.check_infinigen_corpus \
  --scan-dir "$NAVFORGE_OUT" --houses-dir "$PROCTHOR_HOUSES" \
  --baseline-houses 20 --n-per-scene 10 --min-area-m2 100 \
  --door-carve-pad-m 0.4 --min-main-frac 0.80 \
  --out "$NAVFORGE_WORK/infinigen_corpus_check_v2.json" \
  2>&1 | tee "$NAVFORGE_WORK/infinigen_corpus_check_v2.txt"
```

我本地跑出来 ① PASS 2/2、③ PASS，② 因为没有 ProcTHOR 房子被 SKIP。**你们那边三条应当全过。**

- [ ] ① 主块占比 / 房间主块内 / 挖门数（应与我上面的数一致）
- [ ] ② Infinigen 密度 vs ProcTHOR 密度（**这是本次唯一的新数**）
- [ ] ③ `IoU_outside == 1.000000` 且 `ratio_placebo_max ≤ 1.001`
- [ ] 顺手记一下 Infinigen 可映射物体里 **storage 占比**（我算的是 56%，先验最弱）

**三条全过 ⇒ 再生成 8 个场景**（`seed 44..51`，`nice -n 19`、一次一个、
无 T3 竞争时约 30 min/场景），凑够 10 个做一次**小规模配对预演**。
**⚠ 放量到 500 场景仍须 PI 拍板**（治理红线：不自主放量生成）。

---

# T4 · 语料兜底：导出 ProcTHOR val + test

```bash
# ⚠⚠ 必须用**独立目录**！ ⚠⚠
# `sorted(glob("*.json"))` 会把 val_* / test_* 排在 train_* **前面**，
# 一旦混进同一个目录，`--house-offset` 的语义就全变了，
# 卡 13B/14B 的"房子不重叠"记录会**追溯性失效**。
export PROCTHOR_VAL="$NAVFORGE_WORK/procthor_houses_val"
export PROCTHOR_TEST="$NAVFORGE_WORK/procthor_houses_test"

conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/prepare_procthor_houses.py" \
  --out-dir "$PROCTHOR_VAL" --split val --count 1000
conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/prepare_procthor_houses.py" \
  --out-dir "$PROCTHOR_TEST" --split test --count 1000

cd "$NAVFORGE_REPO/code"
for D in "$PROCTHOR_VAL" "$PROCTHOR_TEST"; do
  conda run --no-capture-output -n sagenav python -m tools.stage_a.precheck_episodes \
    --houses-dir "$D" --n-houses 30 --n-per-house 50 --min-area-m2 100 \
    --house-offset 0 --out "$D/precheck.json" 2>&1 | tee "$D/precheck.txt"
done
```

- [ ] 两个目录各 1001 个文件、`manifest.json` 的 revision 与 train 一致
- [ ] 两边的**通过率**与 episode 中位数（train 上实测是 10.4% / 50.0）
- [ ] 按通过率外推：val+test 合计能出多少栋 ≥100 m²（我估约 200）

---

# T5 · 周志三条

```markdown
### 33.35 · 重放失败的方式本身是证据（卡 16 T5）
80 条全部卡在 `KEYS` 的第 6 个 `total_regret_m`，差 ~1e-13 ⇒ 前 5 个（含 path_len、
n_frontier_decisions）逐位相等 ⇒ **rollout 重放是忠实的**。两个 bug 都在我这儿：
`run_arm` 漏了 `**FAST_GEO`（代码路径与正式跑不同）、`verify()` 用 `!=` 比浮点。
⇒ 通则：**任何"与产物比对"的自检，判据必须与产生该产物时的口径一致**；
卡 14B T2 已经定过"离散精确 + 连续 ≤1e-9"，我在下一个脚本里没沿用，是低级错误。

### 33.36 · 语义是「对比」信号，不是「水平」信号（卡 16 T3 的剂量反转）
k_cues 3/6/10 的净剂量 +0.376 / −0.189 / −0.451，单调反转。
根因：`Affinity.score` 取 max，提示物撒在目标周围一圈 ⇒ k 越大越多 frontier 被同时抬高
⇒ frontier 间差异被抹平 ⇒ 语义排序塌回 FBE。中性臂不抬地板反而保住了差异。
⇒ 语义干预必须造**方向性对比**，不能造**均匀水平**。v3 因此改为"全堆在一个错误方向"，
闸门也从"多少位置被抬高"改为"错误方向相对正确方向被抬高多少"。

### 33.37 · 判据写错比实验失败更贵（卡 15 三条 FAIL 的复盘）
①"栅格连通块必须 == 1"——错：HM3D 也不是单连通，`pick_main_component_seed` 就是为此存在；
ProcTHOR 靠 `is_fully_connected` 过滤 28.3%。该问"主块够不够大"。
②"覆盖率 ≥ ProcTHOR"——错：Infinigen 每栋 150+ 件物体，比率天然吃亏；
决定语义通道强弱的是**单位面积可用地标数**（Infinigen 12.9 vs ProcTHOR 6.34 件/25 m²）。
③ 真问题只有一个：门在 geom 里是 class=furniture 且名字含 factory，
`extract_walls` 与 `extract_furniture` **两头都把它漏了**，相邻房间的两层墙壳把门口封死。
挖回门洞后主块占比 44.7%→83.7% / 38.7%→91.5%，配对机制 IoU 精确 1.000000。
⇒ **0/3 变 3/3，其中 2 条是判据的错。** 教训：验收判据也要像代码一样被审。
```

---

# 回执格式

```markdown
## 执行卡 17 · 回执

### T1 · 重放
- n_ok = ／ **n_verify_failed =（必须 0）** ／ max|Δ| =（期望 0.000e+00）
- a3_cases.json 大小 = ／ 平均每条决策记录数 =

### T2 · 语义 decoy v3
- `--selftest` = （应 9/9 PASS）
- **三行表**（min_dir_contrast = 0.3 / 0.5 / 1.0）：
  | mc | fbe_arms_max_abs_diff | **净剂量** | dir_contrast p10/p50 | detour p10/p50 | 接受率 | skips |
- 选中哪一档、为什么 = ／ 落在停机条件里了吗 =
- 预注册 `PREREG_SEM_DECOY.md` 已写、未执行 =

### T3 · Infinigen 复判
- infinigen_export --selftest = （应 10/10）
- ① 主块占比 inf42/inf43 = ／ 房间主块内 = ／ 挖门数 =
- ② Infinigen 密度 = ／ ProcTHOR 密度 = ／ **是否 PASS** =
- ③ IoU_outside_min = ／ ratio_placebo_max = ／ 命中率 =
- storage 占可映射物体的比例 =
- 三条是否全过 = ／ 若全过，是否已生成 seed 44..51 =

### T4 · 语料兜底
- val / test 文件数 = ／ revision 一致 =
- 两边通过率 = ／ episode 中位数 = ／ 外推可用栋数 =
- **确认用的是独立目录** =

### T5 · 周志
- §33.35 / 33.36 / 33.37 已写 =

### 资源
- 是否用满 64 分片 = ／ 各步 wall time = ／ 是否动过 GPU =（应为否）

### 打包
- grep 'sk-' = ／ 包大小 = ／ sha256 =
```

---

# 本卡不做的事

- ❌ 不做语义 decoy 的**确证**（T2 只出可行性与剂量；确证在卡 18，且要新房子）
- ❌ 不解读 T2 的任何 B−C 行为效应（房子是旧的）
- ❌ 不把 val/test 混进 `procthor_houses/`（会让历史的 `--house-offset` 追溯失效）
- ❌ 不放量生成 Infinigen（三条全过后最多再生成 8 个，凑 10 个预演；500 场景须 PI 拍板）
- ❌ 不补 `group_of` / 不动冻结先验表
- ❌ 不启动训练、不上 GPU（理由见卡 16 PART 0b）
- ❌ 不在本卡让 Agent 提判据（那是卡 18，且要守 C1 不变式）
- ⚠ `n_verify_failed ≠ 0` ／ 任一 `--selftest` 不全 PASS ／ `fbe_arms_max_abs_diff ≠ 0`
  —— 任一出现就**停下报告**

---

*关联：`UBUNTU_RUN_CARD_15_2026-08-04.md`、`UBUNTU_RUN_CARD_16_2026-08-04.md`、
`UBUNTU_RUN_CARD_14B_2026-08-04.md`（数据来源）、
`logs/idea.md` §7 D9 / §9.2 a3'' / §9.3（语义提示行需在卡 18 回写为 v3）。*
