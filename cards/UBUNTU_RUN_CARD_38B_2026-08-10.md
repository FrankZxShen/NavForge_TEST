# Ubuntu 执行卡 · 第三十八张 B · Infinigen 底座批量生成 · 2026-08-10

> **和 38A 同时开跑，互不依赖。** 38A 是问"UE 还能不能用"，
> 本卡是"**趁那一晚把底座房子生出来**" —— 即便 38A 判 NO-GO，
> 这批场景对 C4 的 OOD 臂照样有用，**不浪费**。
>
> **本卡不碰 UE、不碰 SPEAR、不训练。** 只做三件：**生成 → 健康筛查 → 入库。**

## 为什么值得花这一晚

Infinigen 单场景 coarse **14–28 分钟**（W31 记载）。听起来慢，但要看清楚它是**哪种成本**：

```
生成底座场景：**一次性**   50–80 栋 ÷ 4 路并行 ≈ 6–12 小时（跑一晚）
物体级干预：  **循环里**   在已生成的场景上 spawn/move/delete —— 秒级
```

**我上一轮把一次性成本错算成了循环成本，据此反对 Infinigen，那个论证是错的。**
生成一次，之后所有干预都在这批房子上做。

而且和 Holodeck 不同：**Infinigen 是约束求解器，不是 LLM 生成器**。
杀死 Holodeck 的那个模式（LLM 自由文本输出、五级串行相乘、物体放置 0/7）**在这里不存在**。

```bash
conda activate navforge-infinigen-mac   # ← 按你们 Ubuntu 上的实际环境名改，
                                        #   requirements-infinigen-env.txt 在仓库根
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export NAVFORGE_OUT="$NAVFORGE_WORK/c38b_out"
export CORPUS="$NAVFORGE_WORK/corpus"
mkdir -p "$NAVFORGE_OUT"
```

---

# ① 先生成 2 栋，确认还能跑（**30 分钟，别跳**）

和 38A 同样的道理：Infinigen 那条线最后一次跑是 7 月底。

```bash
# 用 W26/W29 那套流程生成 2 栋（build_level_infinigen.py 或你们当时的入口脚本）
# 产物必须落成下游认识的两个文件：
#   $NAVFORGE_OUT/geom_<tag>.csv          cls,cx,cy,cz,dx,dy,dz,name
#   $NAVFORGE_OUT/nav_points_<tag>_dense.csv
```

⚠ **`navmesh_on_infinigen.py` 报 `EDITOR_UPROJECT` 断言**是已知技术债（idea.md 记为非阻塞）。
**如果它挡住了，绕过去**：本卡只要 `geom_*.csv` 和 `nav_points_*.csv`，
navmesh 的最终裁决在 38A 的 UE 侧做。**别在这个断言上花超过 1 小时。**

**过关线**：两栋都出了那两个 CSV，且下面 ② 的健康闸门至少 1 栋过。
**不过就停下报**，别开批量。

---

# ② ★ 健康筛查（新工具，9/9 自测）

## 为什么必须有这一关

W26-005d 记了一个诚实的发现，**这是 Infinigen→UE 最阴的一个坑**：

> *可导航点落在 **z=0.67–3.07 m、XY 仅 6.4×3.3 m 的连通 patch**，**不是 z≈0 主地板**。
> Infinigen 地板"渲染网格当复杂碰撞"没生成连续地面 navmesh，
> Recast 只在**抬升面（家具/台面）**找到可走区。*

M1/Multi 后来修到 1500/1500，**但这是按场景变化的质量问题**。它在下游长这样：
**episode 能生成、图能渲、什么都不报错 —— 只是机器人在台面上走路。**
跟卡 35 那个"0 objects 却算 success"是同一类事故。

## 怎么用

```bash
python -m tools.stage_a.ue_scene_health --out-dir "$NAVFORGE_OUT" --selftest   # 先跑自测
python -m tools.stage_a.ue_scene_health --out-dir "$NAVFORGE_OUT" \
  --out "$NAVFORGE_WORK/c38b_health.json"
```

四条判据（全部纯读 CSV，不起 UE，几十栋几秒）：

| 判据 | 默认阈值 | 挡住什么 |
|---|---|---|
| `frac_on_ground` | ≥ **0.80** | **★ 005d 那个病** —— 可达点是否集中在最低那个 30 cm 高度带 |
| `main_component_frac` | ≥ 0.70 | navmesh 碎成多块（门/碰撞有问题） |
| `xy_coverage` | ≥ 0.35 | navmesh 只覆盖地板一小片 |
| `n_categories` | ≥ 6 | 能当目标的语义类别太少 |

自测里这几条是专门照着 005d 写的：

```
[PASS] ★★ 点全在家具高度 ⇒ 挡住（W26-005d 那个病）   got=0.1625
[PASS] ★ 覆盖率也一并抓到                           got=0.0541
[PASS] ★ navmesh 碎成两块 ⇒ 挡住                    got=(2, 0.5)
```

⚠ **阈值是我拍的，不是标定过的。** 先在那 2 栋上跑一遍：
如果**已知健康的 M1/Multi 被挡下来**，说明阈值不合理 —— **报给我调，别自己改**
（改闸门凑过关是红线）。

---

# ③ 批量生成（**后台，跑一晚**）

② 过了再开。**目标 50–80 栋可用**。

## 房型配置：★ 直接照 Agent 的 S2 spec 来

卡 37 甲臂产出的第二条 spec 原文：

```json
{"name": "room_type_semantic_unused", "type": "semantic",
 "generation_params": {"distinct_room_types": ["bedroom","kitchen","livingroom","office"],
                       "furniture_per_room_min": 3, "target_room_association": true}}
```

**这正是 Infinigen 参数化户型的强项，也是我们换基座的主要理由**
（RoboTHOR 的 60 栋固定公寓做不出指定房型组合）。所以生成时：

- **每栋 ≥ 4 个房间，且房型要多样**（卧室/厨房/客厅/办公，允许重复房型 ——
  **"两个卧室 + 一个卫生间"这种组合恰恰是我们要的**）
- **每个房间 ≥ 3 件特征家具**
- 记下每栋的房型构成，写进 `c38b_scenes.json`

## 并发与留存

```bash
# 4 路并行，一个场景一个进程，跑完就退
# ★ 每生成完一批就 corpus add 一次，别攒到最后 —— 中途挂了也不丢
python -m tools.stage_a.ue_scene_health --out-dir "$NAVFORGE_OUT" \
  --corpus "$CORPUS" --tag-prefix c38b_infinigen \
  --out "$NAVFORGE_WORK/c38b_health.json"
python -m tools.stage_a.corpus --root "$CORPUS" verify
```

⚠ **一个场景一个进程、跑完就退。** 长驻进程挂一次丢一批 —— THOR 那边刚吃过这个亏。
失败的场景记下 tag 重试，**别让单个失败停掉整批**。

⚠ **入库的是 `geom_*.csv` + `nav_points_*_dense.csv`**（几百 KB），
不是 USD/blend 本体（几百 MB）。**USD 留在原地，但路径要写进 `c38b_scenes.json`**
—— 38A 判 GO 之后要拿它导进 UE。

---

# ④ 顺手记两件事（给下一张卡用）

1. **每栋的实际生成耗时** → 反推放量到 200 栋要多久
2. **`geom_*.csv` 里 `name` 字段的取值样本**（20 条即可）
   —— 我要确认 `canonical_category` 认得 Infinigen 的工厂名。
   THOR 那边 `objectType` 恒为 `Undefined` 害我们查了一整张卡（卡 22），**这次先看一眼**。

---

# 交付

```bash
python -m tools.stage_a.pack_receipt \
  --manifest "$NAVFORGE_REPO/c38b_manifest.txt" --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c38b_blocked.txt" \
  --extra "$NAVFORGE_WORK/c38b_receipt.md" --extra "$CORPUS/manifest.jsonl" \
  --extra "$NAVFORGE_WORK/c38b_scenes.json" \
  --code-dir "$NAVFORGE_REPO/code/tools/stage_a" \
  --out "$NAVFORGE_WORK/navforge_card38b_receipt.tar.gz"
```

## 回执模板（**短**）

```markdown
## 卡 38B · Infinigen 底座生成 回执

### 先跑 2 栋
- 还能生成 = 是/否 ｜ 单栋耗时 __ min ｜ EDITOR_UPROJECT 挡路了没 = __

### 健康闸门
- 自测 9/9 = 是/否
- **已知健康的 M1/Multi 过闸没 = 是/否**（不过就是我的阈值有问题，报给我）
- 生成 __ 栋 ｜ **可用 __ 栋（__%）** ｜ 剔除原因分布 = __
- 均值：nav 点 __ ｜ 贴地率 __ ｜ 主块占比 __ ｜ 覆盖 __ ｜ 类别 __

### 房型（S2 spec 要的）
- 每栋平均房间数 __ ｜ 房型分布 = __
- **有多少栋含"同一房型出现 ≥2 次"= __**（多卧室那类，语义旋钮要用）

### 语料
- 入库 __ 个文件 ｜ corpus verify = PASS/FAIL ｜ 标签 c38b_infinigen
- USD 本体路径已记进 c38b_scenes.json = 是/否

### 给下一张卡
- 单栋耗时 __ min ｜ 4 路并行 200 栋 ≈ __ h
- **`geom_*.csv` 的 name 字段样本（贴 20 条）**
```

---

# 红线

**语料不许丢**：一律 `corpus add`，实验只从 `corpus list` 取。
**不许调健康闸门的阈值去凑过关** —— 不合理就报给我改。
不改 `reference_body.py`；不训练；不碰 UE/SPEAR（那是 38A）；不提交不推送。

> **本卡最坏的结果是"Infinigen 也生成不了了"**——那也是有价值的答案，
> 当天报回来即可，**不要花第二天去修**。
