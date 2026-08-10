# Ubuntu 执行卡 · 第十一张 · 2026-08-03

> **G1 已确认通过**：`v2safe_vs_fbe.json` 核对无误——`gates_ok=True`、`gate_errors=[]`、
> `n_decisions +0.6868 [+0.2392, +1.1194] p=0.000335`（CI 不跨 0）、`stuck_max 14`。
> **`_d13_v2safe` 冻结成立，路 A 收口。**
>
> **G4 的受控性也已经证明**：封门旋钮的 `IoU_outside = 1.000000` —— 不是 ≥0.90，是精确的 1。
> **路线 2 的机制成立，缺的只是一个有效的旋钮。**
>
> 本卡换旋钮 + 修判据 + 定考场，五项。
>
> **禁止**：批量生成、训练、跑 final-test、`generate_variants`、改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
```

---

# PART 0 · 上一轮查明的两件事

## ① ProcTHOR 的户型是**树状**的

```
扫描 350 栋全连通房子：
  无内门:                    95 栋 (27.1%)
  每扇内门都是割边:         254 栋 (72.6%)   ← 房间图是树
  可用:                       1 栋 (0.3%)
唯一那栋封门后：测地比 p50 = p90 = max = 1.00   ← 旋钮空转
```

**decoy 需要环。** decoy = "欧氏近但测地远" = "看着能直接过去、实际要绕"；
**树上任意两点只有一条路，没有'绕'可言。** 封门在树上只有两种结果：断开，或什么都没变。

⚠ **这条独立印证了 R2**：家具补上了移动难度约 2/3，却对决策质量差距
（regret 0.62 vs 0.78、有损占比 53.6% vs 59.5%）几乎零贡献。
当时只能说"差距来自布局拓扑"，**现在有了直接证据：真实 HM3D 有环，ProcTHOR 是树。**

## ② 语义信号稀疏的根因是"房子小"，不是"物体少"

```
每 25 m² 可映射物体  p50 = 6.34        ← 密度一点不低
可走面积             p10/p50/p90 = 13 / 43 / 115 m²   ← 房子很小
```

`n_near_per_candidate` 数的是**已观测到的**物体。房子中位只有 43 m² ⇒
episode 短（决策中位 13 vs HM3D 24）⇒ **agent 还没看见几件东西就找到目标了**。

因果链彻底理清：**面积小 → episode 短 → 观测少 → n_near 小 → 齐次 → changed 低。**

---

# T1 · 换旋钮：**插隔墙**（随卡附带，我已在本地验过）

在一个房间中间插一段墙、**只在一端留缺口**：墙两侧的点欧氏距离不变，
测地距离必须绕到缺口再回来。**不受户型拓扑限制，树状房子同样有效。**

## 我的本地验证（合成 6×8 m 房间，无家具）

```
生成的隔墙端点:  (0.15, 4.00) → (4.95, 4.00)     缺口 0.9 m 留在右端
栅格连通块 before/after = 1 → 1                  ✅ 没切断
变化格 505 / 1.26 m²   编辑框外 IoU = 1.000000    ✅ 受控性按构造成立
墙两侧欧氏 1.00 m 的两点：测地 1.00 m → 3.00 m    ✅ **3 倍绕行，decoy 成立**
```

## ⚠ 有效性判据与封门旋钮**不同**，这一条踩错会造出坏世界

`is_fully_connected()` **只读 `doors` 元数据**（`holodeck_export.py:291`），
**对新加的墙完全看不见**。所以必须用**栅格连通块数** `_components(ex["free"])` 判，
不能用门图。判错就会造出"把房间切成两半"的世界，退化成
`STAGE_A_AUDIT` §3 判死的"目标不可达"同义反复。脚本里已经这么写了。

## 运行

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.knob_insert_wall \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 20 \
  --n-per-house 30 --seed 0 --gap-m 0.9 --min-ratio 1.2 \
  --out-dir "$NAVFORGE_WORK/g4_wall" 2>&1 | tee "$NAVFORGE_WORK/g4_wall.log"
```

**如果可用房子太少**（`skip_reasons` 里 `no room admits a partition` 占多数），
说明 ProcTHOR 房间太小（`min(w,h) < 2.0 m` 会被跳过）。
**先试 `--gap-m 0.7`**，仍不行就报回来——那意味着要改到更大的房子上做（见 T3）。

---

# T2 · 旋钮验收加硬判据：**受控性 + 有效性，两条都过才算成立**

上一轮拿到一个"完美受控的空旋钮"：`IoU_outside = 1.000000` 而 `测地比 max = 1.00`。
**只验受控性是不够的。** 今后任何旋钮的验收都必须同时满足：

| # | 判据 | 门槛 |
|---|---|---|
| ① **受控性** | 编辑框外 IoU | **= 1.000000**（确定性编辑就该是精确 1，不是 ≥0.90） |
| ② **世界仍合法** | 栅格连通块数不变 | 相等（用 `_components`，**不是** `is_fully_connected`） |
| ③ **有效性强度** | 测地比 > `min_ratio` 的配对占比 | **> 0**，且 p50 明显 > 1.0 |
| ④ **可归因** | 配对 rollout 的行为差异 | reached / 决策数 / 路长 / regret 逐项报 |

**③ 是这次新加的，就是被空旋钮抓出来的那条。**
写进 `WORKFLOW_STAGE_A_v9.md` §5.3 的验收标准表（第 4 条"受控改动"下面）。

---

# T3 · G2 的筛选改成**按可走面积**（第三次修正，但这次因果链清楚了）

三次修正的关系：

```
第一次（卡 9）：按可映射物体**绝对数量**筛   ← 没除面积，错
第二次（卡 10）：按**单位面积密度**筛        ← 密度其实不低（p50=6.34/25m²），筛不出东西
第三次（本卡）：按**可走面积**筛             ← 直接命中根因：面积小 → episode 短 → 观测少
```

```bash
cd "$NAVFORGE_REPO/code"
conda run -n sagenav python - <<'PY' | tee "$NAVFORGE_WORK/t3_area_filter.txt"
import glob, json, os, numpy as np
from tools.stage_a.holodeck_export import export_house, is_fully_connected, _components
rows = []
for p in sorted(glob.glob(os.environ["PROCTHOR_HOUSES"] + "/*.json")):
    if p.endswith("manifest.json"):
        continue
    h = json.load(open(p))
    if not isinstance(h, dict) or "rooms" not in h or not is_fully_connected(h):
        continue
    ex = export_house(h, furniture_blocks=True)
    area = float(ex["free"].sum()) * ex["cell"] ** 2
    rooms = len(h.get("rooms", []))
    rows.append((area, rooms))
a = np.array(rows, dtype=float)
print("全连通房子 %d 栋" % len(a))
for thr in (60, 80, 100, 120, 150):
    m = a[:, 0] >= thr
    print("  可走面积 >=%3d m2 : %4d 栋 (%.1f%%) → 外推 10k 约 %d 栋；"
          "房间数中位 %.0f"
          % (thr, m.sum(), 100*m.mean(), int(10000*0.717*m.mean()),
             np.median(a[m,1]) if m.any() else -1))
print("\nfinal-test 需要 >=500 栋（卡 5 的功效计算）——看哪个阈值还够。")
PY
```

**必须一起写进结论模板的一句**：按面积筛房 = 把 final-test 限定在"探索时间足够长的房子"上，
**会相对随机 ProcTHOR 房子抬高效应**。结论必须写成
"**在可走面积 ≥ X m² 的生成房子上**，v3 相对 FBE 的效应是 …"，不能省前半句。

**把分布交回，阈值由 PI 定。本卡不替 PI 选。**

---

# T4 · 一个战略性的重新表述（这是本轮最值钱的一句）

考场的拓扑贫瘠，**从障碍变成了可控变量**。

```
旧的困境：ProcTHOR 是树 → 没有 decoy → 不适合当"选 frontier"的考场
新的表述：我们能确定性地往任意房子里**注入**可控强度的 decoy
        → 不再需要"找到有 decoy 的房子"
        → 而是"给任意房子造出指定强度的 decoy"
```

**这正是 NavForge 的本意**（生成有针对性难度的世界），而且它让 **G4 与 G2 在同一件事上合流**：
同一个插隔墙旋钮，既是 G4 的受控干预机制，又是 G2 造考场的手段。

**若 T1 跑通（③ 有效性占比 > 0），请在回执里明确写下这句判断**，
它会改变后面几个月的组织方式——从"找合适的房子"变成"造合适的房子"。

⚠ 但**不要**因此就去批量造房：G4 还差"可归因"那一条（④），
而放量生成仍是 PI 拍板项。本卡只做 20 栋的验证。

---

# T5 · 周志三条

```markdown
### 33.17 EXP-2026W31-0XX · ProcTHOR 的户型是树状的（与 R2 互证）

350 栋全连通 ProcTHOR：**72.6% 每扇内门都是割边**（房间图是树），27.1% 无内门，
仅 0.3%（1 栋）可封门；而那唯一一栋封门后测地比 p50=p90=max=**1.00**（旋钮空转）。

**decoy 需要环**：树上任意两点只有一条路，"欧氏近但测地远"无从谈起。
⇒ **ProcTHOR 作为 decoy 研究的场地，拓扑上是贫瘠的。**

⚠ 这独立印证了 §33.6（R2 家具 A/B）：家具补上移动难度约 2/3，
却对决策质量差距（regret 0.62 vs 0.78、有损占比 53.6% vs 59.5%）几乎零贡献。
当时的推断"差距来自布局拓扑"现在有了直接证据：**真实 HM3D 有环，ProcTHOR 是树。**

### 33.18 · 语义信号稀疏的根因是"房子小"，不是"物体少"

每 25 m² 可映射物体 p50 = **6.34**（密度不低）；可走面积 p10/p50/p90 = **13/43/115 m²**（房子很小）。
`n_near` 数的是**已观测到的**物体 ⇒ 面积小 → episode 短（决策中位 13 vs HM3D 24）
→ 观测少 → n_near 小 → 齐次 → changed 低。
⇒ G2 的筛选量应为**可走面积**，不是物体数、也不是物体密度（前两次都改错了）。

### 33.19 · 空旋钮的教训：受控性 ≠ 有效性

封门旋钮的 `IoU_outside = 1.000000`（受控性完美），但 `测地比 max = 1.00`
（什么都没改变）。**只验受控性会拿到"完美受控的空旋钮"。**
今后旋钮验收必须同时过四条：① 框外 IoU = 1.0 ② 栅格连通块数不变
③ 测地比 > 阈值的占比 > 0 ④ 配对 rollout 的行为差异可报。
⚠ ② 必须用**栅格**连通块：`is_fully_connected()` 只读 doors，看不见新加的墙。
```

---

# 回执格式

```markdown
## 执行卡 11 · 回执

### T1 · 插隔墙旋钮
- 扫描 / 可用房子数 / skip_reasons =
- ① 编辑框外 IoU  min / mean =（判据 1.000000）
- ② 栅格连通块数 before/after 是否全部相等 =
- ③ 测地比 p50 / p90 / >1.2 占比 =（**判据 > 0**）
- ④ 配对 rollout：reached ___→___ ｜ 决策 ___→___ ｜ 路长 ___→___ ｜ 总regret ___→___
- 用的 --gap-m =
- **旋钮是否成立（①②③ 全过）**：是 / 否

### T2 · 验收判据
- 四条判据已写进 WORKFLOW_STAGE_A_v9.md §5.3：是/否

### T3 · G2 按面积筛
| 面积阈值 | 房子数 | 占比 | 外推 10k | 房间数中位 |
|---|---|---|---|---|
| ≥60 / ≥80 / ≥100 / ≥120 / ≥150 m² | | | | |
- 哪个阈值下仍 ≥500 栋 =
- 给 PI 的建议阈值 =

### T4 · 战略判断
- 若 T1 成立，是否确认"考场拓扑贫瘠已变成可控变量" =

### T5 · 周志
- §33.17 / §33.18 / §33.19 已写：是/否

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ 不批量造房——本卡只验 20 栋
- ❌ 不跑 final-test（等 T3 的 PI 定案）
- ❌ 不再动策略（`_d13_v2safe` 已冻结）
- ❌ 不碰 Holodeck 生成 / `generate_variants`
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 若插隔墙也拿到"③ 占比 = 0"，**停下报告**——那说明 ProcTHOR 房间小到连绕行都构不成，
  要换更大的场地（HM3D 本身，或按 T3 筛出的大房子）

---

*关联：`UBUNTU_RUN_CARD_10_2026-08-03.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准）、
`WORKFLOW_STAGE_A_v9.md` §5.3、`logs/idea.md` §9.3、`research_log_2026-W31.md` §33。*
