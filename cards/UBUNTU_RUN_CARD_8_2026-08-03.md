# Ubuntu 执行卡 · 第八张 · 2026-08-03

> **T2 的诊断方向对了，但归因错了一层。** 我把你们重跑出的卡停坐标和目标坐标对上之后，
> 发现根因不在"补图循环"，而在**检测器**：
>
> ```
> 00878 armchair  卡停点距目标 0.051 m  → reached=False
> 00680 stool     卡停点距目标 0.089 m  → reached=False
> ```
>
> `SUCCESS_DIST = 1.0 m`。**agent 站在离目标 5 公分处，被判失败。**
>
> **G1 的第五条（尾部）根因已定位，且不属于 v3。** 前四条已全部通过。
>
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export HM3D_ROOT="<你的 hm3d 路径>"
export HM3D_SPLIT="train,val"
export NAVFORGE_OUT="$NAVFORGE_REPO/out_stage_a"
export STAGE_A_DIR="$NAVFORGE_OUT/stage_a"
```

---

# PART A · 五项

## T1 · 🔴 修检测器的近距离视线判据 + 补自测

### 机制

`make_detector` 判成功前要过 `line_of_sight`，而后者用的是**比例**判据：

```python
n = max(3, int(d / 0.25))          # 采样点数随距离缩
return (blocked / n) <= 0.10       # VIS_MAX_BLOCKED
```

**采样点数随距离缩，被挡的那一点却不缩：**

```
距离 0.05 m → 采样  3 点, 一点被挡 → 33.3%  FAIL
距离 1.00 m → 采样  4 点, 一点被挡 → 25.0%  FAIL
距离 2.00 m → 采样  8 点, 一点被挡 → 12.5%  FAIL
距离 2.50 m → 采样 10 点, 一点被挡 → 10.0%  PASS
距离 3.00 m → 采样 12 点, 一点被挡 →  8.3%  PASS
```

成功半径是 1.0 m，**在这个区间 `n ≤ 4`，只要有一个采样点不可通行，`found` 就永远不可能置 True。**
目标经 `snap_point` 落在导航网格边缘、紧贴家具，中点采样落进家具里是再自然不过的事。
于是 **3 米外看得见，走到跟前反而"看不见"了** → 一直重规划奔向目标 → 撞 → 卡停 → 预算耗尽。

中招的两个类别是 `armchair` 和 `stool` —— 都是中心埋在实体里的家具，完全吻合。

### 改法（推荐 ③，同时改 ①）

**③ 成功半径以内不查视线**（`semantic_task.make_detector`）：

```python
    def detector(pos):
        p = np.asarray(pos, dtype=float)
        dxz = np.hypot(T[:, 0] - p[0], T[:, 2] - p[2])
        order = np.argsort(dxz)
        seen_xz, found = None, False
        for k in order:
            if dxz[k] > detect_range:
                break
            # 2026-08-03：成功半径以内**不查视线**。
            #   LOS 的作用是防"隔墙看见远处目标"，1 m 内没有这个风险；
            #   而 line_of_sight 的比例判据在 d<=1 m 时只有 3–4 个采样点，
            #   一个被挡就是 25–33% > VIS_MAX_BLOCKED=10%，**必然 FAIL**。
            #   实测：agent 站在目标 0.051 m 处被判 reached=False（00878 armchair）。
            if dxz[k] > success_dist and not line_of_sight(pf, p, T[k]):
                continue
            seen_xz = (float(T[k][0]), float(T[k][2]))
            if dxz[k] <= success_dist:
                found = True
            break
        return {"found": found, "seen_xz": seen_xz}
```

**① `line_of_sight` 本身的近距离放宽**（同一个尺度病也作用在 `make_semantic_sensor` 上——
近处的物体会被系统性漏报）：

```python
    # 近距离时 n 太小，单点被挡就超阈值。允许至少 1 个被挡点。
    return blocked <= max(1, int(np.ceil(max_blocked * n)))
```

⚠ ① 会让近距离"看穿薄障碍"，所以**必须配 T1 的自测一起上**，不能只改不测。

### 必须补的自测：`selftest_body.py` 新增 `t9_detector_geometry()`

用现有的 `SW.world_open()` / `_p3()` / `check()` 三件套，加进 `main()` 的调用链：

```python
def t9_detector_geometry():
    """检测器几何自测。2026-08-03：这一层此前完全没有自测，
    结果 line_of_sight 的近距离尺度病活到了第 8 张卡。"""
    from .semantic_task import make_detector, line_of_sight, SUCCESS_DIST, DETECT_RANGE
    print("\n[T9] 检测器几何")
    pf, _ = SW.world_open()
    ok = True
    tgt = _p3(pf, (5.0, 0.0))
    det = make_detector(pf, [list(tgt)])

    for d in (0.05, 0.2, 0.5, 1.0):
        p = _p3(pf, (5.0 - d, 0.0))
        ok &= check("站在目标 %.2f m 处应判 found" % d,
                    bool(det(p)["found"]), "d=%.2f" % d)

    p = _p3(pf, (5.0 - (SUCCESS_DIST + 0.5), 0.0))
    ok &= check("成功半径外不应判 found", not det(p)["found"])

    p = _p3(pf, (5.0 - (DETECT_RANGE + 1.0), 0.0))
    ok &= check("检测量程外 seen_xz 应为 None", det(p)["seen_xz"] is None)

    # 目标必须落在可通行处（build_episodes 已 snap，这里防回归）
    ok &= check("目标 snap 后可通行", bool(pf.is_navigable(tgt)))
    return ok
```

**前四条现在是破的**——先跑一遍确认它们 FAIL，再改代码让它们 PASS，把两次输出都留档。
这是这张卡最重要的一件事：**把发现的缺陷变成会大声失败的自测**，
否则下一个同类缺陷还会活到第 9 张卡。

**再加一条隔墙用例**（用 `SW.world_decoy()` 那类有墙的世界）：
远距离隔实墙 → `found=False` 且 `seen_xz is None`。改 ① 之后这条不能退化。

---

## T2 · 修 `n_steps` 的口径 + 重标 T3 阈值

同一条 episode，普查产物 `n_steps=124`，定向重跑 `n_steps=400`。原因在
`reference_body.py:764`：

```python
n_steps = max(len(traj)-1, 0) if keep_trajectory else sum(dd["n_steps"] for dd in decisions)
```

不开轨迹时是"归属到某次决策的步数之和"，**漏掉了不归属任何决策的步**——
正是卡停打转那些。⇒ 普查里所有除以 `n_steps` 的量
（`backtrack_rate`、`wasted_rate`，以及 **T3 新用的 `n_stuck_events/t`**）
**在卡停 episode 上被系统性高估**。

**改法**：`rollout` 里维护一个独立的步计数器 `n_steps_total`（每走一步 +1），
两条分支都用它；`keep_trajectory` 只决定要不要落盘轨迹，不再影响任何统计量。

**自测**：同 seed、同 episode，`keep_trajectory=True/False` 两次 rollout 的
`n_steps / backtrack_rate / wasted_rate / n_stuck_events` 必须**逐项相同**。
加进 `t9`（或另立 `t10`）。

⚠ **改完必须重标 T3 的退化阈值**：现在的 `n_stuck_events/t > 0.02` 是在旧口径
（分母偏小、比值偏大）上标的，分母变大后触发率会掉。标定要求不变：
触发率 1–3%、对 `stuck>10` 召回 100%、对 `00878`/`00680` 必须触发。

---

## T3 · 五臂全量重跑（`FrontierBody.version` → 6）

T1/T2 改的是**评分与感知层**，影响每一条 episode 的成败判定 ⇒
**这是 EXP-041 级别的修复，旧产物（含 `_d11_*`）全部作废。**

```
nearest_to_agent                      α=—   _d12_fbe
semantic       (v2, 无门控)            α=1   _d12_v2
semantic_v3    agg=max  gate=0.50     α=1   _d12_v3      ← 候选（τ 已冻结在 0.50）
semantic_v3    agg=max  gate=0.50     α=0   _d12_v3_a0
```

τ=0.25 那一臂**不必再跑**——它已作为已否定的消融记档（§33.11）。

开跑前的预检与命令沿用第六张卡 T6 那一段，只把 tag 换成 `_d12_*`、
`--semantic-gate-m 0.50`。

### 硬不变式

- [ ] 每臂 **6753** 条 / **121** 栋 / `hm3d_split=train,val` / **无缺片**
- [ ] `t9`（含 T1/T2 的自测）**全部 PASS**，且留有"改前 FAIL / 改后 PASS"的对照输出
- [ ] `_d12_v3` 的 `penalty max ≤ 0.50`
- [ ] `_d12_v3_a0` 精确复现 FBE
- [ ] `semantic_prior_sha256` 仍为 `48cd8df1…`

### 预期（写在这里，跑完对一下）

四个臂的 `stuck_max` 应当**一起塌下来**——因为缺陷在共用的检测器里。
若只有语义臂降、FBE 不降，说明我这个归因错了，**停下报告，不要继续往下走**。

---

## T4 · 周志立一条新 EXP

```markdown
### 33.14 EXP-2026W31-0XX · ⚠ 检测器的近距离视线尺度病（第四次"看起来在测 A"）

**现象**：agent 站在目标 **0.051 m**（00878 armchair）/ **0.089 m**（00680 stool）处，
`reached=False`，随后卡停 79 / 70 次直到预算耗尽。`SUCCESS_DIST = 1.0 m`。

**根因**：`make_detector` 判成功前过 `line_of_sight`，后者用比例判据
`blocked / n <= 0.10`，而 `n = max(3, int(d/0.25))` 随距离缩、被挡点不缩：

| 距离 | 采样点 | 一点被挡 | 判定 |
|---|---|---|---|
| 0.05 m | 3 | 33.3% | FAIL |
| 1.00 m | 4 | 25.0% | FAIL |
| 2.50 m | 10 | 10.0% | PASS |

⇒ **成功半径（1 m）内 `n ≤ 4`，任一采样点被挡则 `found` 永远无法置 True。**
3 米外看得见，走到跟前反而"看不见"。中招的 `armchair` / `stool` 都是中心埋在实体里的家具。

**性质**：缺陷在**四个臂共用**的评分/感知层，不属于任何策略。
它同时解释了 v2 的 `stuck_max=108` 与 v3 的 `79`——灾难在不同 episode 之间挪位置，
是因为不同策略从不同角度做最后接近，撞上这个判据的概率不同。

**连带**：`n_steps` 的定义随 `keep_trajectory` 变（`reference_body.py:764`），
不开轨迹时漏掉不归属决策的步 ⇒ `backtrack_rate` / `wasted_rate` /
`n_stuck_events/t` 在卡停 episode 上被系统性高估。T3 的退化阈值是在旧口径上标的，须重标。

**教训**：这是本项目第四次"看起来在测 A、实际测的是 B"
（EXP-041 缺陷不报错 / EXP-046 通道饿死 / A1 生成世界目标泄漏 / 本条）。
四次的共同点：**出问题的那一层没有自测。**
本轮起 `selftest_body` 新增 `t9_detector_geometry`，把这一层的不变式钉住。

⚠ §33.11 / §33.12 的效应数字是在带此缺陷的检测器上测出来的，
`_d12_*` 重跑后须整体更新。
```

---

## T5 · G1 复评

重跑完成后逐条对照第五张卡 PART B 的 G1：

| 判据 | 门槛 | `_d11`（旧） | `_d12`（新） |
|---|---|---|---|
| 建筑级效应 | ≥1 项 CI 不跨 0 且正向 | ✅ 2 项 | |
| 处理强度 | `attempted_change_rate ≥ 1%` | ✅ 2.24% | |
| 退化触发率 | 1–3% | ✅ 1–2% | |
| 门控内收益 | ≥ +0.10 | ✅ +0.104 | |
| 尾部 | `stuck_max ≤ 30` | ❌ 79 | |

**G1 全过 ⇒ v3 冻结**（记 commit + 参数 sha256），进 G2。
**任一项退化 ⇒ 停下报告**，不要自行调门槛。

---

# PART B · 什么时候才能真正往前推

## 三条互不依赖的路，现在只有一条在动

```
路 A · 测量与策略（v3）      ██████████░  离 G1 只差这一次重跑
路 B · 考场（生成世界）      ████░░░░░░░  卡在 ProcTHOR 物体密度，需一个设计决定
路 C · 受控配对 harness      ░░░░░░░░░░  **零进度** ← 批量生成的真正闸门
```

**从第一张卡到现在，八轮全部在路 A 上。** 而按第五张卡 PART B 的闸门链，
**放量生成的闸门是 G4（路 C），不是 G1（路 A）。**

## 各条路的现实判断

**路 A（G1）**：本卡这一次重跑就到门口。**前提是 `t9` 自测不再抓出新东西。**
按过去八轮的经验，每一轮都会冒出一个新缺陷，但性质在变——
早期是"实验什么都没测到"，最近两轮是"某个数值判据定错了"，
而且**最近两个缺陷都是我从交付产物里分析出来的，不是靠跑挂发现的**。
说明仪表已经够用了。**T1 的自测层是把这个趋势收口的关键**：
四次事故的共同点都是"出问题的那一层没有自测"。

**路 B（G2/G3）**：障碍已经查清且不是 bug——ProcTHOR 的
`n_near_per_candidate p90 = 1`（HM3D 是 5），每栋只有 15.9 个可用物体。
这是**数据的性质**，工程修不掉。要么按"可用物体数"筛房子，
要么加大每栋 episode 数，要么接受功效不足并改成"HM3D dev + 生成世界"双报告。
**这需要一个设计决定，不需要更多实验。**
另提醒：final-test 的规模按第五张卡的功效算法，要 **≥500 栋**，不是 50 栋。

**路 C（G4）**：`WORKFLOW_STAGE_A_v9.md` §5.3 自己写着这是
"**最关键、最可能不成立的一条**"，而且 **一行代码都还没写**。
它要证明的是"同一基础场景，只改一个 knob，非目标区域可通行栅格 IoU ≥ 0.90"。
目前 Holodeck 只造过 **1 个** 场景，受控改动的 API 从未碰过。

## 所以，直接回答"什么时候能往前推"

| 目标 | 还差什么 | 现实估计 |
|---|---|---|
| **G1（v3 毕业）** | 本卡这一次重跑 | **1–2 轮** |
| **G3（final-test 通过）** | G2 的设计决定 + 一次 ≥500 栋的一次性测试 | G1 之后 **1–2 轮** |
| **批量生成** | **G4：受控配对 harness，零进度** | **不是轮数问题，是有没有开工的问题** |
| **训练 π** | G1–G4 全过 + Stage B 跨栈 + D3 数据契约 + PI 拍板 | 远 |

**最重要的一句**：**路 C 不依赖 v3 的任何结论，现在就可以并行启动。**
v3 是"有一个值得被诊断的策略"，而 G4 是"能不能做因果实验"。
EXP-042/044 已经用 600 对证明了观察式 AUC 0.71 与干预式 0.54 的差距是真的——
**没有受控配对，造一万栋房子也只是更多的观察式数据。**

如果目标是"尽快开始批量生成"，**关键路径不在这张卡上**，
建议在路 A 跑重跑的同时，另开一条线做 G4 的最小验证：
拿已经跑通的那 1 个 Holodeck 场景，改一条约束再生成一次，量一次逐格 IoU。
**这件事一天就能知道 G4 到底成不成立**，而它决定后面几个月的方向。

---

# 回执格式

```markdown
## 执行卡 8 · 回执

### T1 · 检测器
- t9 改代码**前**的输出（应看到前四条 FAIL）：
- t9 改代码**后**的输出（应全 PASS）：
- 采用的改法：③ / ③+① / 其他
- 隔墙用例是否仍 FAIL（不能因 ① 而退化）：

### T2 · n_steps 口径
- 统一后的实现方式：
- keep_trajectory True/False 逐项一致自测：PASS/FAIL
- T3 退化阈值重标：新阈值= 触发率= 召回= 00878/00680 是否触发=

### T3 · _d12 全量重跑
- 每臂 episode/建筑/split/缺片 =
| 臂 | stuck_p99 | stuck_p99.9 | **stuck_max** | stuck>10 | found_rate |
|---|---|---|---|---|---|
| _d12_fbe | | | | | |
| _d12_v2 | | | | | |
| _d12_v3 | | | | | |
- **四个臂的 stuck_max 是否一起下降**（关键判据）：是/否
- v3 vs FBE 建筑级 Δ + CI（注意符号：正数 = v3 更好）=
- penalty max / 平均 oracle 收益 =
- α=0 精确复现 FBE：PASS/FAIL

### T4 · 周志
- §33.14 已写、§33.11/§33.12 已标注"待 _d12 更新"：

### T5 · G1 复评
| 判据 | 门槛 | 实测 | 结果 |

### PART B
- 路 C（G4 最小验证）是否愿意并行启动：是/否

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ 不跑 final-test（等 G1 过 + G2 的设计决定）
- ❌ 不再调 τ（已冻结 0.50）
- ❌ 不因为 `stuck_max` 往策略上加规则——根因在检测器
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 若 `_d12` 里 FBE 臂的 `stuck_max` 没跟着下降，**停下报告**——那说明归因错了

---

*关联：`UBUNTU_RUN_CARD_7_2026-08-03.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准在其 PART B）、
`WORKFLOW_STAGE_A_v9.md` §5.3、`research_log_2026-W31.md` §33。*
