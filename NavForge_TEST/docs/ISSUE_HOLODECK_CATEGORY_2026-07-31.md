# ISSUE-2026-07-31-A · Holodeck house JSON 的物体类别在导出时被毁掉

| | |
|---|---|
| **严重度** | 高 —— 会让语义 π 在生成世界里静默退化成纯 FBE |
| **阻塞** | paired-intervention harness、W3-b 的任何语义实验、Stage B |
| **不阻塞** | W4（HM3D 侧不受影响）、W3-a 的 ProcTHOR 几何验收 |
| **发现于** | `NavForge_TEST_0731` 交付的 `holodeck_smoke/a_simple_accessible_living_roo.json` |
| **相关 commit** | `fca0c1f`（`holodeck_export.py` 自 EXP-045 起未改此处） |
| **复现脚本** | `code/tools/stage_a/repro_holodeck_category.py`（只读，不改任何模块） |

---

## 一句话

`holodeck_export.object_category()` 用的是 **ProcTHOR 的 id 约定**，而 Holodeck 的 id 是另外两种格式。
结果是：**24 个物体被切成 22 个"类别"，只有 22.7% 能映射到功能组**，其余在
`SemanticScorer` 里一律返回 `multiplier=1.0`。**语义 π 一接到 Holodeck 世界就变回 FBE，而且不报错。**

---

## 1. 复现

```bash
cd "$NAVFORGE_REPO/code"

# ① Holodeck 单场景（应当 FAIL）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.repro_holodeck_category \
  --houses-dir "$HOLODECK_ONE_DIR" --show-categories

# ② ProcTHOR 对照（**先跑一遍记下数字，不预设结论**，理由见下）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.repro_holodeck_category \
  --houses-dir "$PROCTHOR_HOUSES" --limit 50 --show-categories
```

② 的作用是把「①②（id 切错）」和「④（功能组映射不上）」两件事分开：

- ①②③ 是 **Holodeck 特有**的（ProcTHOR 的 `Chair|1|2|3` 被 `split("|")[0]` 切得是对的），
  预期 ProcTHOR 侧不报 ①②。
- ④ **很可能 ProcTHOR 侧也过不了** —— ProcTHOR 用 CamelCase（`DiningTable` / `CounterTop` /
  `SideTable`），而 `group_of` 的分词只切 `-` `/` 和空格，同样切不开。
  若确实如此，那就是一条**更大的**结论：`group_of` 是照 HM3D 的小写空格词表写的，
  **在任何生成世界里都不工作**，语义 π 在 ProcTHOR 上同样是哑的。
  请把这个数字如实报回来，不要因为"对照组应该 PASS"就跳过或改判据。

**① 的实测输出（本地已跑通，退出码 1）：**

```
houses=1  objects=24  伪类别=22  assetId=16
① 每类别物体数            = 1.09   (判据 >= 1.5)
② 同一 assetId 被拆成多类  = 4 / 16  (拆分率 25.0%, 判据 = 0)
③ 同一类别横跨多个 assetId = 0 个类别
④ 可映射到功能组的类别占比 = 22.7%  (判据 >= 50%)
   └ 仅诊断：若分词也切下划线 → 54.5%
```

**同一 assetId 被拆成不同"类别"：**

```
assetId=0d3227868ed0…  ->  armchair-0 (living room) / armchair-1 (living room)
assetId=5a88798f1d37…  ->  floor_lamp-0 (living room) / floor_lamp-1 (living room)
assetId=163a06c3895a…  ->  wall_shelf-0 (living room) / wall_shelf-1 (living room)
assetId=577431a070b1…  ->  coffee_table-0 (living room) / side_table-0 (living room)
```

最后一条要单独注意：Holodeck **把同一个资产同时当茶几和边几用**。所以
`assetId` 是比 id 字符串好得多的分组键，但它**本身也不是类别名**。

**功能组映射（22 条里只有 5 条命中，其中 1 条是错的）：**

```
armchair-0/-1 (living room) -> seating      sofa-0 (living room) -> seating
bookshelf-0 (living room)   -> storage      table lamp-0 -> worksurface   ← 错
media_console / side_table / wall_shelf / floor_lamp / console_table /
coffee_table / wall_art / throw pillow / decorative clock / …  -> None
```

---

## 2. 根因（三层，逐层都要确认）

### 2.1 id 约定不匹配 —— `holodeck_export.py:185-188`

```python
def object_category(obj):
    oid = ...
    return oid.split("|")[0] if oid else str(obj.get("assetId", "unknown"))
```

`split("|")[0]` 是 **ProcTHOR** 的写法（`Chair|1|2|3` → `Chair`，正确）。
Holodeck 的 `objects[].id` 有**两种**格式，两种都被切错：

| 物体种类 | id 形如 | `split("|")[0]` 得到 | 应当得到 |
|---|---|---|---|
| 地面 / 墙面物体 | `sofa-0 (living room)` | `sofa-0 (living room)`（整串） | `sofa` |
| 摆在承接面上的小物体 | `coffee mug-0\|coffee_table-0 (living room)` | `coffee mug-0` | `coffee mug` |

注意第二行：`|` 后面是**承接家具**，不是类别层级。所以"有没有 `|`"**不能**用来判别是
ProcTHOR 还是 Holodeck —— 修的时候不要用它当分支条件。

### 2.2 分组信号被用反

实例序号 `-0` / `-1` 进了类别名 ⇒ 同一资产的两个实例变成两个类别（上面 4 例）。
反过来，三只挂在不同架子上的钟因为 id 前缀都是 `decorative clock-0`，被并成同一类别的
3 个实例。**该合的拆了，该拆的合了。**

后果：`build_episodes` 里 `by_cat` 按这个键分桶（`holodeck_rollout.py:64-70`），
`n_instances_of_cat` 几乎恒为 1 ⇒ ObjectNav 退化成"去找这一个特定实例"，
即 `STAGE_A_AUDIT` §3 判死过的那类同义反复的近亲。

### 2.3 功能组映射几乎全落空 —— `semantic_prior.py:42-49`

```python
words = set(c.replace("/", " ").replace("-", " ").split())
```

分词切 `-` `/` 和空格，**不切下划线**。而 Holodeck 的资产名全是下划线连写
（`media_console` / `side_table` / `wall_shelf` / `floor_lamp` / `console_table` /
`coffee_table` / `wall_art`）⇒ 全部落到 `None`。

`SemanticScorer.frontier_multiplier` 在 `self.target_group is None` 时**直接返回 1.0**
（`semantic_policy.py:166-167`），并且**不抛异常** —— 于是语义臂和 FBE 臂在
Holodeck 世界上是同一个策略。

顺带一个独立的小 bug：`table lamp` 因为 `words & keys` 命中了 `"table"`，
被判成 `worksurface`。这条在 HM3D 上同样会误触发，与本 issue 独立，见 §6。

---

## 3. 为什么现在必须修，而不是等到 Stage B

1. **现有闸门永远抓不到它。** `holodeck_rollout.py:106` 把 `selection` 写死成
   `nearest_to_agent`，W3-a / W3-b 从不跑语义臂；`policy_compare.py` 的处理强度闸门
   只作用在 HM3D 的 W4 上。所以这条缺陷可以一路活到 paired-intervention 实验里。
2. **它是同一类错误的第三次。** EXP-041"缺陷不报错、只污染统计"、EXP-046"通道饿死
   却看着像 null result"，现在是"类别毁掉却看着像跑通了"。前两次的教训写在
   `WORKFLOW_STAGE_A_v9.md` §4.1 和 `research_log_2026-W31.md` §31.2：
   **报告"两组没差别"之前，必须先证明处理组真的被处理了。**
3. **不修就会做出一个"看起来完成了"的 harness。** 受控配对干预的因变量是执行体行为；
   如果执行体在生成世界里根本收不到语义信号，整套 harness 量到的只有几何。

---

## 4. 硬约束：不要顺手改 `group_of`

`group_of` 同时喂着**冻结的 HM3D 语义先验**（`semantic_policy.py:48-53`
`_groups_by_region` → `build_affinity`）。改它 ⇒ lift 表变 ⇒
`semantic_prior_sha256` 变 ⇒ **W4 的三臂结果全部作废、必须重跑**。

所以：

- ✅ 允许：在 **导出层 / 类别层** 做归一化（Holodeck id → 类别名），`group_of` 一字不动。
- ⚠ 需先请示：若确实要给 `group_of` 加下划线分词或补词表，必须同时
  重新冻结先验、重跑 W4 三臂、并在周志里作为一次新的 EXP 记账。
  **不允许**改了 `group_of` 却沿用旧的 W4 结论。

---

## 5. 修复方向（供选择，最终形态由你们定）

**推荐**：在 `holodeck_export.object_category` 里按 schema 分派，不动下游任何模块。

- 判别 schema 用 **house 级特征**而不是单条 id：ProcTHOR 的 `objects[].id` 普遍形如
  `Name|i|j|k`（`|` 后是数字坐标段）；Holodeck 形如 `name-<int>` 且带 ` (<room>)` 后缀，
  `|` 后是另一个物体 id。建议在 `export_house` 里判一次、往下传，不要每条 id 猜。
- Holodeck 分支的解析：先取 `|` 前的一段（小物体的自身名），再去掉尾部 ` (<room>)`
  与 `-<int>` 实例序号，最后把 `_` 归一为空格 → `coffee_table-0 (living room)` → `coffee table`。
- 保留 `assetId` 作为**实例去重/一致性校验**的旁证（同 assetId 落到不同类别时告警），
  但不要拿它当类别名 —— 上面已证明同一资产会承担两种角色。

**替代方案**（更重）：接 objathor annotations 的类别字段。W3-a 明确说过不依赖 objathor
（`WORKFLOW_STAGE_A_v9.md` §5.2b），走这条要重新评估依赖，我不推荐现在做。

---

## 6. 验收判据

修完后必须同时满足：

- [ ] `repro_holodeck_category.py --houses-dir "$HOLODECK_ONE_DIR"` 退出码 0，
      且 `④ 功能组覆盖率` 明确报出修复后的数值（不要求 100%，`wall_art` /
      `decorative clock` 这类本来就不该有功能组）。
- [ ] `repro_holodeck_category.py --houses-dir "$PROCTHOR_HOUSES" --limit 50`
      的 **①②③ 三项修复前后逐字节相同** —— 证明 ProcTHOR 的 id 路径零回归，
      W3-a 那 300 栋的验收不必重跑。
      （④ 允许变化；若 ProcTHOR 侧 ④ 本来就不过，另开 issue，不在本条验收内。）
- [ ] `holodeck_export.py --selftest` 的 300 栋交叉验证仍然 0 失败。
- [ ] 新增一条 selftest：**同一 assetId 的多个实例必须落进同一类别**
      （这正是当前挂掉的那条不变式，应当被闸门而不是被人眼抓住）。
- [ ] 用修好的导出器在 Holodeck 单场景上跑一次 **`selection="semantic"`** 的 rollout，
      并落盘 `semantic_nontrivial_decision_rate` 与 `semantic_changed_vs_fbe`。
      **这一步是本 issue 的真正验收**：只有它能证明语义通道在生成世界里是活的。
      （现有 `holodeck_rollout.py:106` 写死了 `nearest_to_agent`，需要加一个开关。）
- [ ] `semantic_prior_sha256` 与 W4 时一致 —— 证明没有顺手改到 `group_of`（见 §4）。

---

## 7. 不要做的事

- ❌ 不要为了让覆盖率好看而往 `FUNCTIONAL_GROUPS` 里堆词，然后不重跑 W4。
- ❌ 不要在 `SemanticScorer` 里把 `target_group is None` 改成"退回某个默认组" ——
  那是把哑掉的通道伪装成活的，正是 EXP-046 的错误。
- ❌ 不要因为这个 issue 去动 HM3D 侧的任何产物；W4 的数据是干净的。
- ❌ 不要在修完之前开始 paired-intervention harness。

---

## 8. 顺带记一条独立的小 bug（不在本 issue 验收范围内）

`group_of("table lamp")` → `worksurface`，因为 `words & keys` 命中了单词 `"table"`
（`semantic_prior.py:47`）。同样的机制会让 `"bed side table"`、`"tv table"` 之类
在 HM3D 上也误判。**它影响冻结先验，所以修它等于重跑 W4** —— 建议先只记账，
与 semantic v3 的先验重建一起处理，不要单独动。

---

*报告人：mac 侧分析（基于 0731 交付物实测）。相关：`PIPELINE_STATUS_2026-07-31.md` 第 8 关、
`WORKFLOW_STAGE_A_v9.md` §5.2b、`research_log_2026-W31.md` §30.5 / §31.2。*
