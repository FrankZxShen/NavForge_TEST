# Ubuntu 执行卡 · 第十四张 B · 2026-08-04

> **卡 14 先别跑。** 两个错在我这里：
>
> 1. **房子池已经用尽** —— `--house-offset 512` 拿不到新房子，G3-v2 的预注册直接不成立。
> 2. **我在卡 13B 说的性能瓶颈是错的** —— 剖了一遍，慢的不是墙搜索。真瓶颈找到了，
>    补丁和验证脚本随卡附带，能省掉约 1/3 的机时。
>
> 本卡把这两条修掉，再启动卡 14 的两个实验。**顺序不能颠倒。**
>
> **禁止**：LLM 批量生成、训练、改 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 两条证据

## ① 房子池已经用尽（阻塞级）

我把 13B 交付里 `g3_g4_2x3_merged.json` 的 433 栋文件号拉出来数了一遍：

```
文件区间     0-499  500-999  1000-1499  1500-1999  2000-2499  2500-2999  3000-3499  3500-3999
被采用栋数     51      62        56         51         56         59         49         49
```

**全程均匀，最大号 train_03994** —— 首次 G3 已经把整个 4000 文件目录扫了一遍。
再看每片实得栋数（按 `文件序号 % 32` 还原）：

```
[9,10,11,11,11,11,11,12,12,12,12,13,13,13,13,13,14,14,14,14,15,15,
 16,16,16,16,16,16,16,16,16,16]
                └── 只有 10 片够到配额 16；另外 22 片是**把文件扫完了才停**
```

`exp_knob_policy_2x3.py:296` 的 `if used >= per_shard: break` 只统计**出了配对的**房子，
所以 22 片停下来的原因是没文件了，不是达标了。用这 22 片算无偏通过率：

```
273 栋 / 2750 文件 = 9.9%     （≥100 m² + 全连通把九成 ProcTHOR 房子筛掉了）
```

于是：

- `--house-offset 512` 只跳过 512 个**文件** ≈ 51 栋可用房；
- 剩下 3488 个文件里约 380 栋可用房，**首次 G3 全用过了**；
- 更糟：`--seed 0` 下 `build_episodes` 走同一条 RNG 流，`--n-per-house 50` 的
  **前 10 条与首次 G3 逐条相同** —— 新样本把旧样本整个包含进去。

⇒ 预注册里"换一批房子、512 栋"两条都不成立。**这是我加 `--house-offset` 时没查目录容量。**

## ② 慢在哪：我在卡 13B 的判断是错的

卡 13B 我写"`_components` 纯 Python BFS 是 50 小时的主因"。回头看实测就知道不对：

```
单进程估计 50 h → 实测 90 min = 33×
但 32 分片本身就是 32×
⇒ scipy 那次 _ncomp 替换在 wall time 上贡献约 1.03×
```

**加速全部来自分片，`_ncomp` 那个改动没错但基本没用。** 我用 cProfile 重新剖了一条完整
episode（37,766 可走格、84 个 frontier 决策，与 ≥100 m² 的房子同量级）：

| 位置 | 耗时 | 说明 |
|---|---:|---|
| `decision_regrets` | **1.29 s** | 736 次**冷** Dijkstra（见下） |
| `rollout` 合计 | 1.34 s | 其中 `frontiers()` 0.69 s（内含 821 次全图 `np.nonzero`）、`integrate_scan` 0.41 s、`distance_field` 0.22 s（每次重规划重建部分图 CSR） |
| 墙搜索 `try_targeted`+`try_placebo` | **≈0.75 s** | 每候选 ≈12 ms（`ndimage.label` 0.13 ms + 建 CSR 6.6 ms + Dijkstra 5.1 ms） |

**墙搜索只占约 5%。真正的大头是 `decision_regrets`，而且原因很具体：**

```python
# reference_body.py:905-906
d1, _ = pf.geodesic(agent3, p3)     # 源 = agent3 ⇒ 一个决策点内所有候选共享缓存 ✅
d2, _ = pf.geodesic(p3,  goal)      # 源 = p3     ⇒ **每个候选一次全图 Dijkstra** ❌
```

`GridPathfinder._dij_cache` 是**按源缓存**的（`pathfinder_api.py:168`），d2 每次换源 ⇒
全部 miss，256 条的缓存上限还被反复冲垮。实测 84 个决策 × 平均 8.8 个候选 = **736 次冷 Dijkstra**。

**而 2×3 设计把上面这一切乘以 6。** 一条 episode ≈ 6 × 2.63 s ≈ 16 s（我本地 Rosetta；
Ubuntu 上 32 进程争抢内存带宽后与你们实测的 ~40 s/episode 同量级）。
**这就是 T1/T2 慢的全部原因：不是某个函数写错了，是"每条 episode 跑 6 遍完整 rollout +
每个候选一次全图最短路"这个设计本身的代价。**

---

# T0 · 扩池（先做，不然后面全白搭）

`prepare_procthor_houses.py:83-91` 是**按数据集下标命名、已存在的文件跳过不覆盖**，
所以扩池是纯追加：`train_00000..03999` 一个字节不变，历史结果仍可复现。
ProcTHOR-10K train 有 10000 栋，我们只导了 4000。

**第一步：先核对 revision，不一致就停。**

```bash
cat "$PROCTHOR_HOUSES/manifest.json"
# 必须是 "revision": "ab3cacd0fc17754d4c080a3fd50b18395fae8647"
# 不是的话**停下报告** —— 追加进来的房子会来自另一个数据集版本，池子就混了
ls "$PROCTHOR_HOUSES"/*.json | wc -l      # 期望 4001（含 manifest.json）
```

**第二步：追加到 10000（在 Holodeck 环境跑，数据集已缓存，只写 JSON）。**

```bash
conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/prepare_procthor_houses.py" \
  --out-dir "$PROCTHOR_HOUSES" --split train --count 10000
# 期望输出：written=6000, kept=4000
ls "$PROCTHOR_HOUSES"/*.json | wc -l      # 期望 10001
```

- [ ] `manifest.json` 的 revision 与上面一致（**追加前后都要看**，脚本会重写它）
- [ ] `written=6000, kept=4000`
- [ ] 抽查 `train_00013.json` 的 sha256 与追加前相同（证明旧文件没被动）

**新池子容量**：6000 新文件 × 9.9% ≈ **594 栋可用**，每片 187 个文件、期望 18.5 栋 ≥ 配额 16。
约 7 片会差一两栋，最终落在 **490–512 栋**。功效上无所谓（见 T1 的换算）。

---

# T1 · episode 体检（2 分钟，跑前必做）

G3-v2 的功效**完全押在每栋 episode 数**上（ICC≈0.010）。但 50 条不是保证值：
`holodeck_rollout.py:77` 的重试上限是 `n_per_house*20`，还要过 `MIN_GEODESIC`。
**若中位数只有 30，半宽从 0.341 退到 0.409，已经大于待测效应 0.372 —— 8 小时白烧。**

随卡附带 `precheck_episodes.py`，**只调 `build_episodes`、不跑任何 rollout**，
因此不产生任何策略/结果指标，**不构成对预注册数据的窥视**。
默认在 `--house-offset 0`（已烧过的旧房子）上体检，新池子一格不碰。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.precheck_episodes \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 30 --n-per-house 50 \
  --min-area-m2 100 --house-offset 0 \
  --out "$NAVFORGE_WORK/precheck_episodes.json" \
  2>&1 | tee "$NAVFORGE_WORK/precheck_episodes.txt"
```

脚本会直接打出功效换算：

```
→ 480 栋 × N 条 ⇒ 95% CI 半宽 ≈ x.xxx （待测效应 0.372）
→ 512 栋 × N 条 ⇒ 95% CI 半宽 ≈ x.xxx
```

- [ ] 退出码 0（中位数 ≥ 45）
- [ ] 顺便记下实测通过率，与我算的 9.9% 对不对得上

⚠ **退出码 2 就停下报告**，把 `precheck_episodes.json` 发回来 —— 那说明得改设计
（提高 `--n-per-house` 到 80 让 `build_episodes` 有更多重试预算，或降低 `MIN_GEODESIC`），
不是硬跑。

---

# T2 · 提速补丁（可选但强烈建议，约省 1/3 机时）

两处改法，**风险等级不同，必须分开判**。先跑验证脚本，**它不改任何文件**，
只把 `reference_body.py` 读进来做字符串替换后 exec，在**你们自己的房子**上逐项对比。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.check_regret_identity \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 3 --n-per-house 3 --min-area-m2 100 \
  --out "$NAVFORGE_WORK/regret_identity.json" \
  2>&1 | tee "$NAVFORGE_WORK/regret_identity.txt"
```

我在本地合成栅格上的实测（供对照，你们的数应当同量级）：

| 变体 | 加速 | 不等项 | max\|Δ\| | 判据 |
|---|---:|---:|---:|---|
| ② 免折线 | 1.24× | **0 / 1576** | **0** | 必须**逐位相同** |
| ① 换参数顺序 | 2.20× | 861 / 1576 | 6.9e-14 m | 离散字段全等 + 连续 \|Δ\| ≤ 1e-9 m |
| ①+② | **3.43×** | 861 / 1576 | 6.9e-14 m | 同上 |

> ⚠ **我先纠正自己一次**：我最初按 9 位小数比对，得出"逐位相同"。全精度一比不是。
> 原因是 Dijkstra 的浮点累加顺序随源不同 —— d(a,b) 与 d(b,a) 数学上相等，末位差 ~1e-14。
> 这不是 bug，是浮点不可结合性，但**判据必须写成容差，不能写成逐位相同**，否则是自欺。
> 1e-14 m 对以米计、跨数千 episode 聚合的指标毫无影响；`was_optimal` 的比较阈值是 1e-6。

**退出码 0 才动手改。** 三处改动，anchor 都是唯一的：

**(a) `pathfinder_api.py:39`（habitat 侧，接受并忽略）**

```python
    def geodesic(self, a, b):                 # 改成
    def geodesic(self, a, b, want_path=True):
```

**(b) `pathfinder_api.py:259`（栅格侧）**

```python
    def geodesic(self, a, b):                 # 改成
    def geodesic(self, a, b, want_path=True):
```

并在 `if not np.isfinite(dist[t]): return float("inf"), []` **之后**插入两行：

```python
        if not want_path:
            return float(dist[t]), []
```

**(c) `reference_body.py:876` 加参数、`:905-906` 改两行**

```python
def decision_regrets(res, pf, goal_xyz, max_candidates=64):                    # 改成
def decision_regrets(res, pf, goal_xyz, max_candidates=64, fast_geodesic=False):
```

把这两行

```python
            d1, _ = pf.geodesic(agent3, p3)
            d2, _ = pf.geodesic(p3, goal)
```

替换为

```python
            if fast_geodesic:
                # 无向图（_build_csr 显式对称化）⇒ d(f,goal)≡d(goal,f)；
                # 把源换成 goal ⇒ 整条 episode 只需 1 次 Dijkstra。折线本就被丢弃。
                d1, _ = pf.geodesic(agent3, p3, want_path=False)
                d2, _ = pf.geodesic(goal, p3, want_path=False)
            else:
                d1, _ = pf.geodesic(agent3, p3)
                d2, _ = pf.geodesic(p3, goal)
```

**`fast_geodesic` 默认 False —— 所以 HM3D 那边和所有历史结果的口径一个字节不变。**
只有生成世界的两个实验脚本会打开它，而且是**自动探测**的
（`exp_knob_policy_2x3.py` / `knob_semantic_cue.py` 里的 `FAST_GEO`，
用 `inspect.signature` 判断；没打补丁就是空字典 ⇒ 走原路径，不会报错）。

- [ ] `check_regret_identity` 退出码 0
- [ ] 改完后 `python -c "from tools.stage_a.exp_knob_policy_2x3 import FAST_GEO; print(FAST_GEO)"`
      打印 `{'fast_geodesic': True}`（没改就是 `{}`，也能跑，只是慢）
- [ ] **HM3D 侧不受影响**：随便挑一条 `_d13_v2safe` 的旧 episode 重算，`total_regret_m` 完全相同

⚠ 补丁只许在**正式跑之前**打，不许中途换。打了就在 research log 里写明"跑前打的"。

---

# T3 · 正式跑（卡 14 的两个实验，只改参数）

命令与卡 14 相同，**三处参数订正**：

| 参数 | 卡 14 写的 | 改成 | 为什么 |
|---|---|---|---|
| `--house-offset` | 512 | **4000** | 512 拿不到新房子（PART 0 ①） |
| `--n-houses` | 512 | 512（不变） | 实得 490–512 都够，见下 |
| 线程 | 未设 | `OMP_NUM_THREADS=1` 等 | 64 进程会在 128 核上超订 |

```bash
cd "$NAVFORGE_REPO/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# T3a · G3-v2（预注册的确证实验）
OUT2="$NAVFORGE_WORK/g3v2_2x3"; mkdir -p "$OUT2"
for i in $(seq 0 31); do
  ( conda run -n sagenav python -u -m tools.stage_a.exp_knob_policy_2x3 \
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 512 --n-per-house 50 \
      --min-area-m2 100 --gap-m 0.9 --min-ratio 1.2 --seed 0 \
      --house-offset 4000 --shard "$i" --n-shards 32 --out-dir "$OUT2" \
      > "$OUT2/log_s$i.txt" 2>&1 ) &
done

# T3b · 语义提示旋钮（探索性）
OUT1="$NAVFORGE_WORK/g3b_cue"; mkdir -p "$OUT1"
for i in $(seq 0 31); do
  ( conda run -n sagenav python -u -m tools.stage_a.knob_semantic_cue \
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 512 --n-per-house 50 \
      --min-area-m2 100 --seed 0 \
      --house-offset 4000 --shard "$i" --n-shards 32 --out-dir "$OUT1" \
      > "$OUT1/log_s$i.txt" 2>&1 ) &
done

wait
for O in "$OUT2" "$OUT1"; do ls "$O"/*_s*of32.json | wc -l; done   # 各应 32
```

合并（两个脚本都支持 `--merge`，统计口径与单进程完全一致）：

```bash
conda run --no-capture-output -n sagenav python -m tools.stage_a.exp_knob_policy_2x3 \
  --houses-dir "$PROCTHOR_HOUSES" --out-dir "$OUT2" --merge 2>&1 | tee "$OUT2/merged_report.txt"
conda run --no-capture-output -n sagenav python -m tools.stage_a.knob_semantic_cue \
  --houses-dir "$PROCTHOR_HOUSES" --out-dir "$OUT1" --merge 2>&1 | tee "$OUT1/merged_report.txt"
```

**预计耗时**（打了 T2 补丁：单实验 5–7 h；两实验共 64 进程互相拖慢 ⇒ 总 wall **6–9 h**。
不打补丁则 8–13 h）。**跑满 30 分钟后先看一眼 `log_s00.txt` 的进度行**，
按"每片 16 栋"外推，对不上就早停别等 8 小时。

> ⚠ T3a 与 T3b **共用同一批房子**（都是 offset 4000）。这没问题（旋钮不同），
> 但两者结果**不独立**，回执里不要把它们合成一个联合结论。

## 判读（不变，别加第四条）

**T3a · G3-v2**：主指标 `n_frontier_decisions`，判据 = 建筑级 95% CI 不跨 0 且方向为正。
**跑完不许调参重跑。**

**T3b · 语义提示旋钮**：四条检查照卡 14 原样。
① `fbe_arms_max_abs_diff` **精确 = 0**；② `changed_rate` B **明显高于** C；
③ ★ (B−C) 建筑级 CI；④ (C−A) 应接近 0。
⚠ ② 不成立（B≈C）就**停下报告** —— 提示物没进通道是实现问题，不是科学结论。

---

# PART X · 预注册修订（跑前落盘，与 T3 的数据无关）

卡 14 PART 0b 已写的那份保持有效，**只改两处口径措辞**，判据一个字不动：

```markdown
## G3-v2 预注册 · 修订 1（2026-08-04，先于任何 T3 数据）

- 修订原因：房子池容量核算错误（见卡 14B PART 0 ①），原文的"512 栋 / offset 512"
  在物理上无法满足。这是**可行性修正**，不是判据修正。
- 房子来源：`procthor_houses` 扩池至 10000 后的 **files[4000:]**（与首次 G3 完全不重叠）。
- 规模：**≥480 栋 × ≥45 条/栋**（原文"512 栋 × 50 条"）。
  依据：ICC 口径下 480 栋 × 45 条的 95% CI 半宽 ≈ 0.34 < 待测效应 0.372，与原设计等效。
- **主指标、判据（建筑级 95% CI 不跨 0 且方向为正）、只跑一次 —— 均不变。**
- 首次 G3（433 栋 × 10 条）仍判为「欠功效、不可解读」，不记为 null。
- 评分器：本轮启用 `fast_geodesic=True`（卡 14B T2），相对首次 G3 有 <1e-13 m 的浮点扰动，
  已记录；HM3D 侧默认关闭，历史结果口径不变。
```

**另加一条卡 14 漏掉的**（我自检时发现）：

```markdown
## T3b（语义提示旋钮）· 声明为探索性

本实验**没有**预注册的主指标与判据，因此**只作探索**，不得在任何场合被表述为确证结果。
它的产出是"这个旋钮是否操纵得动语义通道"（检查 ①②）与效应方向的初步估计；
若 ★(B−C) 看起来有效应，**必须换一批房子重新预注册后确证**，才算数。
```

---

# 自检 · 14B 是否满足现阶段要求

| 现阶段要求 | 14B 是否满足 | 说明 |
|---|---|---|
| G3-v2 用**真·未见过**的房子 | ✅ | T0 扩池 + offset 4000；与首次 G3 零重叠 |
| G3-v2 功效足够分辨 +0.372 | ✅ | T1 体检把"50 条是不是真的拿得到"变成跑前的硬闸门 |
| 预注册先于数据 | ✅ | PART X 落盘，判据未动；修订原因与时点写明 |
| 修订不是"看了结果再改判据" | ✅ | 改的是房子来源与规模（可行性），主指标/判据/一次性均不变 |
| 旋钮能操纵语义维度 | ⚠ 待验 | T3b 的检查 ② 就是这件事；不成立则停 |
| 不动冻结先验 / `group_of` | ✅ | 本卡不碰；合并时脚本会校验 sha256 一致 |
| 不放量生成 / 不训练 | ✅ | T0 只解压已下载数据集的 JSON，无 LLM、无 DeepSeek |
| 历史结果仍可复现 | ✅ | 扩池纯追加；`fast_geodesic` 默认 False |
| 机时可控 | ⚠ | T2 补丁省 1/3；仍需 6–9 h，且要 30 分钟处早看一眼 |

**14B 覆盖不了、必须由 PI 知情的两点：**

1. **修订发生在看过首次 G3 之后。** 虽然改的只是可行性参数，但时序上确实是"先看了
   点估计 +0.372，再决定加大样本"。这在预注册纪律里属于**可接受但必须披露**的一类，
   PART X 已写明时点与原因。**若 PI 认为这仍构成污染，唯一干净的替代是把待测效应
   改成一个不来自本数据的先验值（例如 HM3D 上的 +0.687）来定样本量。** 请拍板。
2. **T3b 无预注册。** 我在卡 14 给了四条判读却没给主指标 —— 这是卡 14 的缺口，
   PART X 已把它明确降级为探索性。

---

# 回执格式

```markdown
## 执行卡 14B · 回执

### T0 · 扩池
- manifest revision（追加前/后）= ／ 是否一致 =
- written= / kept= ／ 目录文件总数 =
- train_00013.json sha256 追加前后是否相同 =

### T1 · episode 体检
- 退出码 = ／ 中位数 = ／ p10 = ／ 满 50 条占比 =
- 实测通过率 = （我算的是 9.9%）
- 功效换算两行（原样贴回）=

### T2 · 提速补丁
- check_regret_identity 退出码 = ／ 三行表格（原样贴回）=
- 是否打了补丁 = ／ FAST_GEO 打印 =
- HM3D 旧 episode 的 total_regret_m 是否完全相同 =

### T3 · 正式跑
- 各 32 分片、失败片数 = ／ 实际 wall time =
- **T3a**：n_houses = ／ n_pairs = ／ 每栋 episode 中位数 =
  - 六格均值 + 六个对比（脚本打表，原样贴回）
  - **G3-v2 是否通过（主指标 n_frontier_decisions）** =
  - 硬不变式四条 = ／ semantic_prior_sha256 =
- **T3b**：fbe_arms_max_abs_diff = （**必须 0**）
  - changed_rate A/C/B = ／ ★(B−C) = ／ (C−A) =
  - 四条检查落点 =

### 周志
- §33.25（房子池用尽 + 我在 13B 的性能误判）已写 =
- §33.26（decision_regrets 的按源缓存失效）已写 =
- §33.27（G3-v2 预注册修订 1）已写 =

### 打包
- grep 'sk-' = ／ 包大小 = ／ sha256 =
```

---

# 本卡不做的事

- ❌ 不在 T0 之前跑 T3（房子不新，预注册作废）
- ❌ 不在 `check_regret_identity` 退出码非 0 时打补丁
- ❌ 不中途改 `fast_geodesic`（要么全程开，要么全程关）
- ❌ 不动 `holodeck_export._components`（selftest 的验收不变式在用）
- ❌ 不改任何统计口径 —— `analyse()` 一字未动
- ❌ 不做 LLM 批量生成、不训练、不动冻结先验表
- ⚠ T1 退出码 2、T3b 的 `changed_rate` B≈C、`fbe_arms_max_abs_diff ≠ 0`
  —— 任一出现就**停下报告**，不要接着跑

---

*关联：`UBUNTU_RUN_CARD_14_2026-08-04.md`（T3 的判读与预注册正文）、
`UBUNTU_RUN_CARD_13B_2026-08-04.md`（分片与一致性回归）、
`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准）、`research_log_2026-W31.md` §33。*
