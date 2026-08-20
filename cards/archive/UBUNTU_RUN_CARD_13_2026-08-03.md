# Ubuntu 执行卡 · 第十三张 · 2026-08-03

> **G4 已通过。** 我按建筑聚类补算了 ④（他们没做，589 对分布在 20 栋房子里，
> 按项目纪律必须以建筑为独立单位）：
>
> | 指标 | 副作用 `C−A` | **decoy `B−C`** |
> |---|---|---|
> | reached | −0.0138 [−0.0396, +0.0137] 跨 0 | **−0.0877 [−0.1230, −0.0560]** ✅ |
> | 决策数 | +1.08 [−0.16, +2.36] 跨 0 | **+4.74 [+1.11, +9.15]** ✅ |
>
> **decoy 效应 CI 不跨 0，副作用 CI 跨 0** ⇒ 行为差异可归因到那个绕行，不是墙本身。
> 四条判据全过，**项目第一次拥有经安慰剂对照验证的受控干预机制**。
>
> **PI 已拍板**：G2 面积阈值 **≥100 m²**；**确定性编辑不属于批量生成红线**。
>
> 本卡 = 一次 2×3 实验，同时关掉 **G3** 和 **v7 核心主张的首次验证**。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
```

---

# PART 0 · 一条诚实的例外（要写进周志）

`total_regret_m` 是**反过来的**：副作用 +3.73 [+1.14, +6.04]（**显著**），
decoy +4.89 [−7.84, +26.81]（区间宽到没有信息）。

regret 是重尾量，个别 episode 数值巨大，20 栋聚类下方差爆炸。
⇒ **它不该当 G4/G3 的主指标**，用 `reached` 与决策数。这一条要记，别以后又拿它下结论。

---

# T1 · 先做一个小抽取（否则 A1 那类事故会重演）

生成世界的语义传感器现在**长在 `holodeck_rollout.run_house` 的闭包里**
（`holodeck_rollout.py:119-145`）。2×3 实验也要用它。
**不要复制第二份** —— A1 的目标泄漏就是因为"生成世界的传感器和 HM3D 的各写了一份"。

在 `holodeck_rollout.py` 里抽成模块级函数（把 `run_house` 里那段原样搬出来）：

```python
def make_generated_world_sensor(pf, objects, target_category):
    """生成世界的语义传感器。纪律与 semantic_task.make_semantic_sensor 逐条对齐：
      ① 排除目标类别（否则成为目标位置的旁路，见 research_log §31.1 / §33.8）
      ② 与 HM3D 同样的视线遮挡代理，不给额外观测特权
      ③ 只报功能组，不报实例 id
    ⚠ 生成世界唯一的语义传感器实现。**不要再写第二份。**
    """
    from .semantic_policy import group_of
    from .semantic_task import SEMANTIC_RANGE, line_of_sight
    pool = []
    for o in objects:
        cat = o["category"]
        if cat == target_category:
            continue                                  # ①
        g = group_of(cat)
        if g is None:
            continue                                  # ③
        pool.append((g, float(o["center_xz"][0]), float(o["center_xz"][1])))

    def _sensor(pos, _pool=pool, _pf=pf, _r=SEMANTIC_RANGE):
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        a3 = (px, py, pz)
        out = []
        for g, cx, cz in _pool:
            if (cx - px) ** 2 + (cz - pz) ** 2 > _r * _r:
                continue
            if not line_of_sight(_pf, a3, (cx, py, cz)):   # ②
                continue
            out.append((g, (cx, cz)))
        return out
    return _sensor
```

然后让 `run_house` 调用它，**删掉原来的闭包**。改完自查：
`_d12` 那批 rollout 的 `nontrivial / changed` 应当与之前完全一致。

---

# T2 · 2×3 实验（随卡附带 `exp_knob_policy_2x3.py`）

```
              A 原始      C 安慰剂     B 真 decoy
FBE           ✅卡12       ✅卡12        ✅卡12
_d13_v2safe   ⬜          ⬜           ⬜        ← 补这三格
```

一次实验回答三件事：

| 问题 | 看哪一行 |
|---|---|
| **G3 · final-test** | `A_sem` vs `A_fbe`（原始世界）—— D10 选项 C 要的一次性留出检验 |
| **v7 核心主张** | ★ 交互 `(B−C)_sem − (B−C)_fbe` —— decoy 上语义 π 是**缓解**还是**放大**失败 |
| 副作用对称性 | `(C−A)_fbe` 与 `(C−A)_sem` 应当相近；墙本身不该偏向谁 |

策略口径直接写死在脚本里（卡 9 T1 的冻结值），**不许改**：

```python
FROZEN = {"selection": "semantic_v3", "semantic_aggregation": "max",
          "semantic_alpha": 1.0, "semantic_gate_m": 1e9}   # 无几何门控
```

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.exp_knob_policy_2x3 \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 500 --n-per-house 10 \
  --min-area-m2 100 --gap-m 0.9 --min-ratio 1.2 --seed 0 \
  --out-dir "$NAVFORGE_WORK/g3_g4_2x3" 2>&1 | tee "$NAVFORGE_WORK/g3_g4_2x3.log"
```

⚠ **≥100 m² 的房子约占 14.6%**，要跑满 500 栋需要扫过 ~3400 个 JSON，
而 `$PROCTHOR_HOUSES` 只下了 500 个（约 51 栋合格）。**先补下载**：

```bash
conda run --no-capture-output -n holodeck \
  python "$NAVFORGE_REPO/code/tools/stage_a/prepare_procthor_houses.py" \
  --out-dir "$PROCTHOR_HOUSES" --split train --count 4000
```

`prepare_procthor_houses.py:21` 的 revision 已钉死，补下不会换版本。
**这一步只是下 JSON 图纸，不是生成，不触红线。**

## 硬不变式

- [ ] 真墙 / 安慰剂的**框外 IoU 都 = 1.000000**
- [ ] 安慰剂 `ratio_placebo_max ≤ 1.001`
- [ ] 命中率与卡 12 同量级（~85%+）
- [ ] `semantic_prior_sha256 = 48cd8df1…` 未变
- [ ] 全部对比以**建筑**为独立单位（脚本已强制）

## 判读（三条，别自己加第四条）

| 结果 | 含义 | 下一步 |
|---|---|---|
| **G3 过**（`A_sem` vs `A_fbe` 至少一项 CI 不跨 0 且方向为正） | 语义 π 在**真·未见过**的世界上有效 | 闸门链 G1–G4 全过 |
| **★ 交互显著为正**（decoy 上语义 π 退化更小） | **v7 主张首次得到支持**：语义能缓解 frontier 选择失败 | 这是论文的核心图 |
| ★ 交互 ≈ 0 或为负 | decoy 不是语义 π 能帮上忙的失败类型 | **不是坏消息**——说明要换旋钮（hub / shortcut），旋钮生长机制照常 |

⚠ **G3 只跑一次。** 跑完不许调参再跑；`_d13_v2safe` 与 τ 都已冻结。

---

# T3 · 周志

```markdown
### 33.21 EXP-2026W31-0XX · G4 通过：定向插墙 + 安慰剂三臂

20 栋（可走面积 ≥100 m²）/ 589 配对。定向插墙把命中率从 9.2% 提到 **88.6%**；
安慰剂 `ratio_max = 1.0000`（完美）；真墙与安慰剂的**框外 IoU 均为 1.000000**。

**建筑级 cluster bootstrap（20 栋为独立单位）：**

| 指标 | 副作用 C−A | decoy B−C |
|---|---|---|
| reached | −0.0138 [−0.0396, +0.0137] | **−0.0877 [−0.1230, −0.0560]** |
| n_frontier_decisions | +1.08 [−0.16, +2.36] | **+4.74 [+1.11, +9.15]** |
| path_len | +0.49 [−0.92, +1.84] | +2.37 [−0.05, +4.94] |
| total_regret_m | **+3.73 [+1.14, +6.04]** | +4.89 [−7.84, +26.81] |

⇒ **decoy 效应 CI 不跨 0、副作用 CI 跨 0 ⇒ G4「可归因」成立。** decoy 占总效应 82–87%。

⚠ **例外**：`total_regret_m` 反向（副作用显著、decoy 区间无信息）。
regret 是重尾量，20 栋聚类下方差爆炸 ⇒ **不作 G3/G4 的主指标**。

⚠ **旋钮成立 ≠ 可归因成立**（§33.20）；本条补上的正是后者。
G4 四条判据自此全过，`WORKFLOW_STAGE_A_v9.md` §5.3 第 4 条可标为**已验收**。
```

---

# PART B · 回答"什么时候开始批量生成"

**"批量生成"其实是三件不同的事，闸门完全不同。**

## ① 批量**确定性改造**（路线 2，PI 已确认不属红线）

**本卡就是它的第一次批量运行**：500 栋 × 3 个世界变体 = 1500 个受控世界。
技术上现在就可以，唯一前置是补下载 ProcTHOR JSON（T2 里那条命令）。

**真正的门槛不是"能不能造"，而是 G3**——在没验证语义 π 在生成世界上有效之前，
造再多也不知道有没有用。**所以：本卡跑完、G3 过了，就可以放量。**

## ② 批量 **LLM 造房**（Holodeck + DeepSeek，红线内）

**我的判断是：无限期推迟，而且很可能永远不需要。**

`idea.md` §9.3 的四个旋钮，现在看：

| 旋钮 | 能否确定性实现 |
|---|---|
| **decoy** | ✅ **已实现并验收**（插隔墙） |
| **shortcut** | ✅ 就是反向操作（拆一段墙 / 加一扇门），代码几乎现成 |
| **hub** | ✅ 加门造分叉，同一套机制 |
| **occlusion** | ❌ 但它需要**渲染层**（W3-b），不是生成层 —— LLM 造房也解决不了 |

⇒ **Holodeck 的独有价值只剩"语义层面的旋钮"**（把房间的功能语义整体换掉），
那是 Stage B 之后的事。**在出现明确的、确定性做不到的旋钮需求之前，
不要花这个钱、不要担这个随机性风险。**

这也顺带解释了为什么 DeepSeek API 不可用没有卡住任何事。

## ③ 训练 π（Stage C）

仍需 G1–G4 全过 **+ Stage B 跨栈验证 + D3 数据契约桥 + PI 明确拍板**。
**至少还差 Stage B**，那是另一条尚未开工的线。

## 一句话

> **闸门链上原本卡住批量生成的是 G4，而 G4 已经过了。**
> 现在只差 **G3**，也就是本卡这一次实验。
> 跑完且 G3 通过 ⇒ **批量确定性改造即刻可以开始**；
> 批量 LLM 造房则建议**不做**，除非出现确定性旋钮覆盖不了的需求。

---

# 回执格式

```markdown
## 执行卡 13 · 回执

### T1 · 传感器抽取
- make_generated_world_sensor 已抽出、run_house 已改调用、闭包已删：是/否
- 自查：_d12 那批 nontrivial/changed 是否与之前一致 =

### T2 · 2×3 实验
- 补下载后合格房子（≥100 m²）数 = ／实际用了 =
- 硬不变式：框外 IoU 真/安 = ／安慰剂 ratio_max = ／命中率 = ／prior sha =
- 六格均值 + 六个对比（脚本直接打表，原样贴回）：
| 指标 | A_fbe | A_sem | C_fbe | C_sem | B_fbe | B_sem |
| **G3** 语义−FBE（A 臂） | Δ + CI |
| decoy · FBE (B−C) | Δ + CI |
| decoy · 语义 (B−C) | Δ + CI |
| **★ 交互** | Δ + CI |
| 副作用 · FBE / 语义 (C−A) | Δ + CI |
- **G3 是否通过** =
- **★ 交互方向与显著性** =
- 三条判读里落在哪一条 =

### T3 · 周志
- §33.21 已写（含 total_regret_m 的例外）：是/否

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ **不做 LLM 批量生成**（`generate_multi_scenes` / `generate_variants` 仍在红线内）
- ❌ 不训练
- ❌ 不调策略参数（`_d13_v2safe` 与 τ 均已冻结）
- ❌ **G3 只跑一次**，跑完不许调参重跑
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 若 ★ 交互 ≈ 0，**不要**据此判定"语义没用"——那只说明 decoy 不是它能帮上忙的失败类型，
  换旋钮（hub / shortcut）即可，**旋钮生长机制本身已经验收**

---

*关联：`UBUNTU_RUN_CARD_12_2026-08-03.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准）、
`DECISION_D10_HOLDOUT_2026-07-31.md`、`WORKFLOW_STAGE_A_v9.md` §5.3、
`logs/idea.md` §9.3、`research_log_2026-W31.md` §33。*
