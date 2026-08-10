# Ubuntu 执行卡 · 第十张 · 2026-08-03

> **PI 已拍板：G4 走路线 2**（house JSON 确定性后处理），**不碰 Holodeck 生成、不动红线**。
>
> T2 结论接受，`_d13_v2safe` 作最终候选。T1/T3 完成。
> 本卡把重心正式从路 A 移到路 C —— **这是项目第一个真正的受控干预实验**。
>
> **禁止**：批量生成、训练、跑 final-test、`generate_variants` / `generate_multi_scenes`、
> 改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export NAVFORGE_OUT="$NAVFORGE_REPO/out_stage_a"
export STAGE_A_DIR="$NAVFORGE_OUT/stage_a"
```

---

# T1 · 补交产物包（上一轮只到了回执）

`v2safe_vs_fbe.json` 是冻结最终候选的**唯一凭据**，现在无法核对。请补：

```
t2_v2safe/v2safe_vs_fbe.json + .txt
t2_v2safe/v2safe_vs_v2/          （export_delivery_bundle 输出）
t1_freeze_d12_v2.md
t4_density_dist.txt
t5_g4_findings.md
```

---

# T2 · 冻结口径的两处表述修正 + 一次自查

## ① "安全机构免费"要补半句

```
_d12_v2      n_decisions +0.679 [+0.223,+1.121]   stuck_max 14
_d13_v2safe  n_decisions +0.687 [+0.239,+1.119]   stuck_max 14
```

两臂几乎完全重合，是应该的：门控关了、scorer 等价，唯一差别是退化检测，
而它只在约 2% 的 episode 上触发 ⇒ 98% 的轨迹逐步相同。**内部自洽。**

但 `stuck_max` 14 = 14 说明**退化检测这一轮也没有阻止任何事**。
它是免费的，**但目前也没做功**。留着当廉价保险可以，
**不能写成"它保住了尾部"——尾部是检测器修复保住的。**

## ② 一次等价性自查（可能影响冻结口径的措辞）

`SemanticScorerV3(aggregation="max")` 比 v2 的 `SemanticScorer` 多一步
`clip(lift, 0.25, 4.0)`。数字几乎重合说明它实际是 no-op，但请确认：

```bash
conda run -n sagenav python - <<'PY'
import numpy as np
from tools.stage_a.semantic_policy import Affinity, LIFT_CLIP
aff = Affinity.load()
v = np.array([float(x) for x in aff.lift.values()], dtype=float)
print("lift 取值范围 [%.4f, %.4f]，clip 区间 %s" % (v.min(), v.max(), (LIFT_CLIP,)))
print("越界条目数 = %d  → clip %s"
      % (int(((v < LIFT_CLIP[0]) | (v > LIFT_CLIP[1])).sum()),
         "是 no-op，两个 scorer 等价" if ((v >= LIFT_CLIP[0]) & (v <= LIFT_CLIP[1])).all()
         else "**不是** no-op，冻结口径必须写明用的是 V3+max 而非 v2"))
PY
```

结果写进 `t1_freeze_d12_v2.md`。

---

# T3 · G2 的筛选判据改成**密度**（上一轮选错了量）

分布本身有用：`可映射物体数 p10/p50/p90/mean = 4/14/33/15.8`，
`≥20 件 → 28.4%（外推 ~2036 栋）`、`≥25 件 → 17.6%（~1261 栋）`。数量够用。

**但按绝对数量筛是错的**：

> 40 件物体铺在 300 m² 的房子里，和 13 件铺在 100 m² 的房子里，**语义密度一样**。
> 决定 `n_near_per_candidate` 的是**单位可走面积的物体数**，不是总数。

```bash
cd "$NAVFORGE_REPO/code"
conda run -n sagenav python - <<'PY' | tee "$NAVFORGE_WORK/t3_density_per_area.txt"
import glob, json, os, numpy as np
from tools.stage_a.holodeck_export import (export_house, object_category,
                                           _detect_house_format, is_fully_connected)
from tools.stage_a.semantic_prior import group_of
rows = []
for p in sorted(glob.glob(os.environ["PROCTHOR_HOUSES"] + "/*.json")):
    if p.endswith("manifest.json"):
        continue
    h = json.load(open(p))
    if not isinstance(h, dict) or "objects" not in h or not is_fully_connected(h):
        continue
    fmt = _detect_house_format(h)
    n = sum(1 for o in h["objects"] if group_of(object_category(o, fmt)))
    ex = export_house(h, furniture_blocks=True)
    area = float(ex["free"].sum()) * ex["cell"] ** 2
    if area > 1.0:
        rows.append((n, area, n / area * 25.0))   # 每 25 m² 的可映射物体数
a = np.array(rows, dtype=float)
print("全连通房子 %d 栋" % len(a))
print("可走面积 m2      p10/p50/p90 = %.0f/%.0f/%.0f" % tuple(np.percentile(a[:,1],[10,50,90])))
print("每 25m2 可映射物体 p10/p50/p90 = %.2f/%.2f/%.2f" % tuple(np.percentile(a[:,2],[10,50,90])))
for thr in (2, 3, 4, 5, 6):
    m = a[:,2] >= thr
    print("  密度 >=%d /25m2 : %4d 栋 (%.1f%%) → 外推 10k 约 %d 栋；"
          "这些房子的可映射物体中位 %.0f 件"
          % (thr, m.sum(), 100*m.mean(), int(10000*0.717*m.mean()),
             np.median(a[m,0]) if m.any() else -1))
PY
```

**同时必须写进将来的结论模板的一句**：按语义信息量筛房，
等于把 final-test 限定在"语义有活可干的房子"上，**会相对随机 ProcTHOR 房子抬高效应**。
结论必须写成"**在语义信息充足的生成房子上**，v3 相对 FBE 的效应是 …"，
不能省略前半句。

**把新分布 + 三个选项交回，由 PI 定案。本卡不替 PI 选。**

---

# T4 · 🔴 G4 路线 2：第一个受控旋钮 = **封掉一扇内门**

## 为什么是它

`idea.md` §9.3 把 **decoy** 列为首个旋钮，定义是"**欧氏近但测地远**"。
封一扇门：**欧氏距离逐点不变，测地距离在门两侧成倍增加** —— 这就是 decoy 的定义本身。

而且 **`IoU_outside = 1.0` 是按构造成立的**，不是"尽量不变"：
`export_house` 是遍历 `house["doors"]` 在墙上开洞（`holodeck_export.py:11,231-237`），
删掉一条门记录 ⇒ 那面墙保持实心，**其余每一格逐格相同**。

**不违反 D7**：不生成房子，只对别人生成好的 house JSON 做确定性编辑。
**不需要 LLM / API / Holodeck 运行时** —— ProcTHOR-10k 的多房间房子已经在盘上。

## 随卡附带：`code/tools/stage_a/knob_close_door.py`

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.knob_close_door \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 20 \
  --n-per-house 30 --seed 0 \
  --out-dir "$NAVFORGE_WORK/g4_knob" 2>&1 | tee "$NAVFORGE_WORK/g4_knob.log"
```

脚本一次做完四件事：

| # | 做什么 | 判据 |
|---|---|---|
| ① **受控性** | 逐格比较封门前后的可通行栅格，报**编辑框外 IoU** | G4 要求 ≥0.90；**这里应当是 1.000000** |
| ② **有效性** | 封门后 `is_fully_connected()` 必须仍为 True | 断开就成了"目标不可达"的同义反复（`STAGE_A_AUDIT` §3 判死过），自动跳过割边门 |
| ③ **旋钮强度** | 同一组 (start, target) 的测地距离比 `geo_after / geo_before` | 欧氏不变而测地变大 = decoy 成立 |
| ④ **配对干预** | episode 在**封门前**的世界上生成，筛出封门后仍成立的那些 ⇒ **两臂逐条相同**，冻结 FBE 各跑一遍 | 项目第一个受控干预实验 |

## 我在本地用合成户型验过 ② 的两种情形

```
环形户型（A-B-C-A）  封任一内门 → 全连通=True   可用
链式户型（A-B-C）    封任一内门 → 全连通=False  割边，正确跳过
```

⇒ **本轮要量的第一个数是"ProcTHOR 里有多少房子是有环的"。**
若 `skip_reasons` 里 `every interior door is a cut edge` 占绝大多数，
说明 ProcTHOR 户型多为树状，封门旋钮的可用房子有限——
**那不是 bug，是需要立刻知道的事实**，它决定要不要再设计第二个旋钮
（例如"加一堵隔墙"：在房间中间插一段墙，同样是确定性编辑，且不受户型拓扑限制）。

## 本轮要回的五个数

1. 扫描 / 可用房子数 + `skip_reasons` 分布
2. **编辑框外 IoU 的 min / mean**（期望 1.000000）
3. 每栋变化格数与变化面积（应当只有门洞那一小块）
4. 测地比 `p50 / p90 / max` 与 `frac_gt_1_2`
5. 配对 rollout：`reached / n_decisions / path_len` 封门前 → 封门后

**⚠ 若"编辑框外 IoU"不是 1.0，停下报告** —— 那说明 `export_house` 的光栅化
对 doors 之外的东西也有依赖，是导出器的问题，不是旋钮的问题。

---

# T5 · 周志

```markdown
### 33.16 EXP-2026W31-0XX · G1 收口 + G4 转向路线 2

**G1 通过的是 `_d12_v2` / `_d13_v2safe`（朴素 D8 语义策略，无几何门控）。**
`_d13_v2safe` = v2 scorer + 退化检测 + 尾部闸门，与 `_d12_v2` 在主指标上重合
（n_decisions +0.687 [+0.239,+1.119] vs +0.679 [+0.223,+1.121]，stuck_max 均为 14），
⇒ **安全机构免费**。但 `stuck_max` 14=14 也说明**退化检测本轮未阻止任何事**，
尾部是检测器修复（§33.14/§33.15）保住的，不是它。留作廉价保险，不计功。

**G4 转向路线 2（PI 2026-08-03 拍板）**：
Holodeck 的受控编辑入口是 `--mode generate_variants`，正好在
`UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md` 的禁止清单里；且 DeepSeek API 当前不可用。
改走 **house JSON 确定性后处理**：不生成房子，只编辑别人生成的房子，
**不违反 D7**（D7 否掉的是自建生成器），且 `IoU_outside = 1.0` 按构造成立。

首个旋钮 = **封掉一扇内门**，对应 `idea.md` §9.3 的 decoy
（欧氏近但测地远）。有效性判据：封门后必须仍全连通，否则退化为
`STAGE_A_AUDIT` §3 判死的"目标不可达"同义反复。

**G2 的筛选判据修正**：按可映射物体**绝对数量**筛房是错的（面积未归一），
应按**单位可走面积的密度**。且筛选本身会抬高效应，结论必须声明
"在语义信息充足的生成房子上"。
```

---

# 回执格式

```markdown
## 执行卡 10 · 回执

### T1 · 补交产物
- v2safe_vs_fbe.json / v2safe_vs_v2/ / t1_freeze / t4_density / t5_findings：已交/缺

### T2 · 冻结口径
- lift 取值范围 = ；clip 是否 no-op = ；两 scorer 是否等价 =
- "安全机构免费但未做功"已写进冻结记录：是/否

### T3 · G2 密度分布
- 可走面积 p10/p50/p90 =
- 每 25m² 可映射物体 p10/p50/p90 =
| 密度阈值 | 房子数 | 占比 | 外推 10k | 该组可映射物体中位 |
|---|---|---|---|---|
| ≥2 / ≥3 / ≥4 / ≥5 / ≥6 | | | | |
- 给 PI 的建议阈值 =

### T4 · G4 封门旋钮
- 扫描 / 可用房子数 =
- skip_reasons =（**若 cut edge 占多数请明确说**）
- **编辑框外 IoU min / mean =**（期望 1.000000）
- 每栋变化格数 / 变化面积 m² =
- 测地比 p50 / p90 / max / frac>1.2 =
- 配对 rollout：reached ___ → ___ ｜ n_decisions ___ → ___ ｜ path_len ___ → ___
- G4 初判：受控性成立 / 不成立（附理由）

### T5 · 周志
- §33.16 已写：是/否

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ **不碰 Holodeck 生成**（PI 已选路线 2；`generate_variants` 仍在禁止清单里）
- ❌ 不跑 final-test（等 T3 的 PI 定案）
- ❌ 不再调策略参数（`_d13_v2safe` 冻结后不动）
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 若"编辑框外 IoU"≠ 1.0，或割边门占绝大多数，**停下报告**，不要自行改判据

---

*关联：`UBUNTU_RUN_CARD_9_2026-08-03.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准在其 PART B）、
`WORKFLOW_STAGE_A_v9.md` §5.3、`logs/idea.md` §9.3、`research_log_2026-W31.md` §33。*
