# Stage A 执行手册（Ubuntu · 可直接照抄执行）

> # 🛑 停止：本手册已过期（2026-07-28）
>
> PI 于 2026-07-28 拍板 **D5（v7 转向：被诊断的失败 = frontier 选择失败，不是低层避障失败）**。
> **本手册描述的 a1/a2/a3 流程建立在 `BlindGreedyBody`（盲目直线执行体）上，其行为接地结论已作废——不要照此执行。**
>
> 判决实验 EXP-023：同样 570 对起止点，直线体卡停 69%、**会规划的执行体卡停 0%**（8/8 场景）→ 卡停 100% 是执行体的产物，不是世界的性质。
>
> **恢复执行的前置条件**：先按 `logs/idea.md` v7 §1.5 + §9.2 把 `code/tools/stage_a/reference_body.py` 重写为 `FrontierBody`（部分图建图 → frontier 提取 → 故意贪心的选择 → **部分图上** A*/FMM），本手册随之更新为 a1'/a2'/a3'。
>
> **本手册中仍然有效的部分**：§1 环境准备、HM3D 路径与数据检查、`--selftest`、以及 a1 的结构侧（区域分割/门洞净宽/漏斗确认）。
> **已失效的部分**：a2 的 deadend 靶子（**deadend 旋钮已舍弃**）、一切以 `stalled` 为因变量的 B 段判定。
>
> 详见 `logs/idea.md` v7 §0.2/§0.3/§9.2、`logs/STAGE_A_AUDIT.md` §8、`logs/PHASE1_KNOB_SIGNALS.md` v2、`logs/research_log_2026-W31.md`。

> **对象**：在 Ubuntu 上执行 Stage A 的 Claude Code / 人。
> **锚点**：~~`logs/idea.md` v6 §9.2~~ → **`logs/idea.md` v7 §9.2 Stage A（重写版）**
> **必读顺序**：本文 §0 → `logs/STAGE_A_AUDIT.md`（首版为什么作废）→ `code/tools/stage_a/agent_protocol.md`（§5 之前必须读完）
> **范围红线**：只在 Habitat + HM3D 栈内跑。**不碰 UE / Infinigen / SAGE 训练；不放量生成；不训 π。** 越界即违反 `idea.md` §7 治理红线。

---

## 0. 三十秒搞清楚要干什么

Stage A 只验一件事，也是 v6 最 risky 的一条主张：

> **LLM Agent 能不能从「策略在真实场景里的 grounded 失败」中诊断出失败机制，
> 并把它编译成一段可验证、可冻结的判据代码？**

分三步，**严格顺序，前一步不过不许进下一步**：

| 步 | 命令 | 验什么 | 过关标志 |
|---|---|---|---|
| **a1** | `--stage a1` | HM3D 能加载、建图不退化 | 退化场景 ≤ 1/3 |
| **a2** | `--stage a2` | 把 Phase 1 已验证的 deadend 判据搬到真实数据，**A+B 反标定方法本身走不走得通** | A+B 四关全过 → 自动冻结 |
| **a3** | `--stage a3-evidence` → 写判据 → `--stage a3` | **Agent 自己**从真实失败里长出一个新判据，过同一套 A+B | A+B 四关全过 → 自动冻结 |

a2/a3 都过 = Stage A 过关 = C1(自扩展) + C3(真实数据反标定) 被证明可行 → 回写 logs → **停下请示 PI**。

---

## 1. 环境准备

```bash
source /workdir/szx/NavForge_TEST/env.sh
conda activate sagenav
cd $REPO/code/tools
mkdir -p $NAVFORGE_OUT/stage_a          # 产物目录，后面所有 tee 都往这里写
```

**依赖**（都很轻）：`habitat-sim`(0.2.x)、`numpy`、`scipy`、`networkx`。
**不需要** sklearn / torch / matplotlib / DINOv2 —— 首版依赖的 sklearn 已被移除。

自检一下：

```bash
python - <<'PY'
for m in ("numpy","scipy","networkx","habitat_sim"):
    try:
        mod=__import__(m); print("OK  ", m, getattr(mod,"__version__","?"))
    except Exception as e:
        print("MISS", m, e)
PY
echo "HM3D_ROOT=$HM3D_ROOT"; ls -1 "$HM3D_ROOT/${HM3D_SPLIT:-val}" | head -5; ls -1 "$HM3D_ROOT/${HM3D_SPLIT:-val}" | wc -l
echo "NAVFORGE_OUT=$NAVFORGE_OUT"
```

期望：四个包全 OK；HM3D 目录下能列出若干 `00xxx-XXXXXXXX` 形式的场景目录。
路径全部走 `HM3D_ROOT` / `NAVFORGE_OUT` 环境变量，**代码里没有硬编码路径**（首版有，已清掉）。

> 换 split：`export HM3D_SPLIT=val`（默认 val）。

---

## 2. 第 0 步 · 离线自测（必做，30 秒，**不需要 habitat**）

```bash
python -m stage_a.run_stage_a --selftest 2>&1 | tee $NAVFORGE_OUT/stage_a/run_selftest.log
```

<details>
<summary>期望输出（点开对照）</summary>

```
[C0] 拓扑判据 vs 构造 GT
  synth_linear         regions= 7 edges= 6  deadend: got=6 expected=6  PASS
  synth_star           regions= 5 edges= 4  deadend: got=4 expected=4  PASS
  synth_cycle          regions= 5 edges= 5  deadend: got=1 expected=1  PASS
  synth_open           regions= 1 edges= 0  deadend: got=0 expected=0  PASS
[C1] A 段 · 漏斗测试（pathfinder 独立源）
  mean funnel pass = 1.000 (>= 0.80)  PASS
[C2] 防线② · 参考执行体不得使用全局规划器
  rollout() 内出现的全局规划调用: 无  PASS
[C3] B 段 · grounded 相关性 + 阴性对照（合并样本；真门限在 HM3D 上判）
  deadend AUC=0.685 p=4.55e-05 | 阴性对照 AUC=0.565 (须落在 (0.35, 0.65)) | PASS
[C5] held-out split 确定性  ... PASS
[C4] AUC 实现自检  perfect=1.00 inverted=0.00 random=0.50  PASS
SELFTEST: ALL PASS
```
</details>

**末行必须是 `SELFTEST: ALL PASS`。没过就不要往下走**——那说明是环境问题
（scipy/networkx 版本），先修环境，不要改代码逻辑。

自测在 4 个 GT 已知的合成户型上验证：建图 → 判据 → 参考执行体 → A+B 统计
四层的数学正确性，外加"参考体不得使用全局规划器"的**源码级**检查。
它验的是**代码**，不是科学结论；科学结论只在 HM3D 上产生。

---

## 3. 第 1 步 · a1 前置检查

```bash
python -m stage_a.run_stage_a --stage a1 --n-scenes 12 2>&1 | tee $NAVFORGE_OUT/stage_a/run_a1.log
```

**耗时**：约 1–3 分钟（每场景 ~5–15 秒，主要花在稠密栅格化）。

<details>
<summary>期望输出形态</summary>

```
dataset_config: /workdir/szx/nav_data/.../hm3d_annotated_basis.scene_dataset_config.json
  [00800-TEEsavR23oF] free=118.3m2 regions=14 edges=15 deg1=6 nav_area=121.7m2
  [00802-wcojb4TFT35] free=86.1m2  regions=9  edges=9  deg1=4 nav_area=88.4m2
  ...
=== a1 前置检查 ===
  场景数=12, 建图退化(<2 区域)=0 []
  总 deg-1 区域=53
  → a1: PASS
  saved: .../stage_a/a1_inventory.json
```
</details>

### 3.1 a1 结果怎么判

| 现象 | 含义 | 怎么办 |
|---|---|---|
| `regions` 普遍 ≥ 5，`deg1` 普遍 ≥ 2 | 建图正常 | 直接进 a2 |
| `regions` 普遍 = 1 | 整栋房子没被切开 | **调大 `--r-core`**（0.55 → 0.65 → 0.75）。HM3D 真实门洞常比合成的宽，需要更强的腐蚀才能切断 |
| `regions` 几十上百、面积都很小 | 切碎了 | **调大 `--min-region`**（1.0 → 2.0 → 3.0）；或调小 `--r-core` |
| 大量 `LOAD FAILED` | navmesh 缺失 | 见 §7 Q2 |
| 单场景 > 60 秒 | 栅格太细 | **调大 `--cell`**（0.08 → 0.12） |

`--r-core` 的物理含义 = **房间核心的最小净空半径**。它必须**大于门净宽的一半**，
否则门口切不断（实测：0.8m 门在 0.45 下 7 个房间只分出 4 个区域，0.55 下 7/7 正确）。
HM3D 门洞多在 0.8–1.1m → `r_core` 建议先试 **0.55**，不行再 **0.65**。

**调参扫一遍**（推荐，2 分钟出结论）：

```bash
for rc in 0.45 0.55 0.65 0.75; do
  echo "=== r_core=$rc ==="
  python -m stage_a.run_stage_a --stage a1 --n-scenes 4 --r-core $rc \
    --out $NAVFORGE_OUT/stage_a/sweep_rc$rc 2>&1 | grep -E "regions=|总 deg-1"
done
```

挑一个让 `regions` 落在 **5–30**、`deg1` 落在 **2–10** 的 `r_core`，**后续 a2/a3 全部沿用同一个值**。
（选定值请记在 logs 里——它是全部结论的前提条件。）

---

## 4. 第 2 步 · a2 复现 deadend 判据并走通 A+B

```bash
python -m stage_a.run_stage_a --stage a2 --n-scenes 12 --r-core 0.55 \
  2>&1 | tee $NAVFORGE_OUT/stage_a/run_a2.log
```

**耗时**：约 10–25 分钟（20 组阈值鲁棒带扫描是大头）。
先快跑摸底可加 `--no-robustness`（约 3–5 分钟），**但正式结论必须带鲁棒带**。

<details>
<summary>期望输出形态</summary>

```
split: calib=[...7个场景...] | held-out=[...5个场景...]

=== A 段 · 结构一致性（多源独立确认 + 鲁棒带）===
  [00800-...] hits=6 funnel_pass=0.94 stability=0.78
  ...
  → A 段: funnel=0.912 (>=0.80) stability=0.731 (>=0.60) → PASS

=== B 段 · 行为接地 [calib] ===
  [00800-...] rollouts=84 stalled=37 (44%)
  → AUC=0.712  stall(fires)=0.61 vs stall(quiet)=0.33  Δ=0.28  p=1.2e-06  (n=520)

=== B 段 · 行为接地 [held-out] ===
  → AUC=0.688  ...  p=3.4e-04  (n=360)

=== B 段 · 行为接地 [held-out/阴性对照] ===
  → AUC=0.507  ...

=== 判据 deadend_topo 的 A+B 结论 ===
  A(结构一致性): PASS | B(行为接地,held-out): PASS | 阴性对照 AUC=0.507 OK
  → OVERALL: PASS（可冻结）
  已冻结 → .../stage_a/frozen/deadend_topo.frozen.json
```
</details>

### 4.1 四关门限（**全部在 held-out 上判**）

| 关卡 | 门限 | 它在防什么 |
|---|---|---|
| A · 漏斗独立确认 | ≥ 0.80 | 防"自说自话"：用 Recast 的测地路径（与我们自己的栅格分割**独立**）确认命中区域确实只有那一个出口 |
| A · 阈值鲁棒带（5×4=20 组） | ≥ 0.60 | 防"调出来的阈值"：换参数就消失的结构不算结构 |
| B · held-out AUC | ≥ 0.65 | 防"过拟合到标定场景"：外部效度 |
| B · Mann-Whitney 单侧 p | ≤ 0.05 | 防"样本少碰巧" |
| 阴性对照 AUC | ∈ [0.35, 0.65] | **防管线本身有偏**：伪判据必须测不出东西，否则全部结论作废 |

### 4.2 a2 没过怎么办

**a2 FAIL 不许进 a3。** 但也**不许**为了过关去动门限。可做与不可做：

| ✅ 可以做 | ❌ 不可以做 |
|---|---|
| 回看 a1：区域数是否合理？`r_core` 是否选错？ | 调低 `B_AUC_MIN` / `A_FUNNEL_MIN` |
| 增加 `--n-scenes`（12 → 20）提高统计功效 | 删掉阴性对照 |
| 增加 `--n-goals`（6 → 10）增加每区样本 | 拿 held-out 调参后再跑一遍 |
| 检查阴性对照 AUC 是否越界（越界=管线有偏，先修管线） | 把 held-out 比例调到只剩 1 个场景 |
| **如实把负结果写进 logs**，指出机制假设错在哪 | 反复重跑直到某次侥幸过关 |

> 参考项目先例：EXP-019（口袋 dead_end=0）、EXP-013/014（H1' 强形式被证伪）都是负结果，
> 都写进了正式记录。**负结果是结论。**

---

## 5. 第 3 步 · a3 判据自扩展（Stage A 的科学核心）

### 5.1 产出 grounded 失败证据

```bash
python -m stage_a.run_stage_a --stage a3-evidence --n-scenes 12 --r-core 0.55 \
  2>&1 | tee $NAVFORGE_OUT/stage_a/run_a3_evidence.log
```

→ `$NAVFORGE_OUT/stage_a/a3_failure_evidence.json`
**只含 calib 场景**（held-out 绝不导出，否则外部效度失效）。

结构：每条 = 一次 grounded rollout
```jsonc
{
  "scene": "00800-TEEsavR23oF",
  "region_id": 7,
  "grounded": {            // ← 模拟器执行真值，唯一的标签来源
    "stalled": true, "reached": false, "n_steps": 9,
    "progress_ratio": 0.12, "detour_ratio": 1.9,
    "start": [...], "goal": [...], "end": [...]
  },
  "geometry": {            // ← 判据的唯一合法输入
    "degree": 1, "area_m2": 6.4, "gate_width_min_m": 0.83,
    "deep_to_gate_m": 2.9, "deep_clearance_m": 1.2, "elongation": 3.4, ...
  },
  "already_explained_by_deadend_topo": false
}
```

### 5.2 Agent 诊断 → 编译（**先读 `stage_a/agent_protocol.md`**）

重点看 `stalled=true` **且** `already_explained_by_deadend_topo=false` 的那批——
它们是既有判据的盲区，也是新判据的原料。

先做个统计摸底：

```bash
python - <<'PY'
import json, os, collections
p = os.path.join(os.environ["NAVFORGE_OUT"], "stage_a", "a3_failure_evidence.json")
d = json.load(open(p))
ev = d["evidence"]
un = [e for e in ev if e["grounded"]["stalled"] and not e["already_explained_by_deadend_topo"]]
ok = [e for e in ev if not e["grounded"]["stalled"]]
print("rollouts=%d stalled=%d 未解释卡停=%d" % (len(ev), d["n_stalled"], len(un)))
keys = ["degree","area_m2","gate_width_min_m","deep_to_gate_m","deep_clearance_m","elongation"]
import statistics as st
for k in keys:
    a = [e["geometry"][k] for e in un if e["geometry"].get(k) == e["geometry"].get(k)]
    b = [e["geometry"][k] for e in ok if e["geometry"].get(k) == e["geometry"].get(k)]
    if a and b:
        print("  %-20s 未解释卡停 median=%.2f | 未卡停 median=%.2f" % (k, st.median(a), st.median(b)))
PY
```

看哪个几何量在两组间分离最明显 → 那是机制的线索。**但要写成机制，不是阈值**：

- ❌ 阈值式（不合格）：「`gate_width_min_m < 0.62` 时更容易 stall」
- ✅ 机制式（合格）：「当区域是长条形（elongation 高）且唯一出口在长边中部时，
  直线趋向域外目标会把执行体压到长边墙上贴墙滑行；滑行方向与出口相反时卡死在端角」
  —— 它同时预言了 `elongation`、`degree`、`deep_to_gate_m` 三者的联合形态，可证伪。

然后在 `code/tools/stage_a/agent_criteria.py` 里按模板写（该文件出厂为空，**这是有意的**：
判据必须由 Agent 自己长出来，预置就等于没验）：

```python
@register("elongated_leaf_trap", origin="agent", version=1,
          doc="长条形叶区域 + 出口偏离深点方向 → 贴墙滑行卡死。"
              "归纳自 a3_failure_evidence.json 中 scene=00800 region 7/12、scene=00802 region 4 等 N 条。")
def elongated_leaf_trap(f):
    """<机制陈述写这里>"""
    deep = f["deep_to_gate_m"]
    fires = (f["degree"] <= 2 and f["elongation"] >= 2.5 and deep >= 2.0)
    score = f["elongation"] * (deep / 3.0) / max(f["degree"], 1)   # 连续分数，AUC 用它
    return {"fires": bool(fires), "score": float(score)}
```

**硬约束**（违反即结论作废，见 agent_protocol.md §1）：
- 只能读 `criteria.FEATURE_KEYS` 里的几何字段；**禁止**读 `stalled`/`progress_ratio`/`n_steps`
- **禁止**使用 `region_id`（那是分割顺序的产物，不是几何）
- 必须是确定性纯函数：不随机、不联网、不调 LLM
- `score` 必须连续（只给 0/1 会让 AUC 退化）

### 5.3 校验与冻结

```bash
python -m stage_a.run_stage_a --list-criteria       # 确认判据已注册
python -m stage_a.run_stage_a --stage a3 --criterion elongated_leaf_trap \
  --n-scenes 12 --r-core 0.55 2>&1 | tee $NAVFORGE_OUT/stage_a/run_a3.log
```

同一套 A+B、同一条 held-out、同样四关。全过 → 自动冻结到
`frozen/<name>.frozen.py`（源码 + SHA256）+ `frozen/<name>.frozen.json`（标定报告）。
**冻结后即为不可变确定性代码，运行期零 agent 参与。要改就换新名字重新标定。**

> 允许失败。第一个机制假设没过，可以提第二个（新名字、新判据）再来。
> 每次尝试**都要记 logs**，包括失败的那些——那是"Agent 诊断能力"的真实画像。

---

## 6. 收尾（**必做**，否则等于没跑）

### 6.1 回写实验记录

新建 `logs/stage_a_log_2026-W31.md`，照项目既有格式（参考 `logs/phase1_log_2026-W30.md`）记：

```markdown
## STAGE-A1 · HM3D 前置检查
- 参数: --n-scenes 12 --cell 0.08 --r-core <选定值> --min-region 1.0
- 结果: 场景 N 个, 退化 M 个, 总 deg-1 = K
- r_core 扫描: 0.45→regions=?, 0.55→?, 0.65→?  选定 = ?  理由 = ?
- 判定: PASS / FAIL

## STAGE-A2 · deadend_topo 的 A+B 反标定
- split: calib=[...] held-out=[...]
- A: funnel=?  stability=?  → PASS/FAIL
- B(held-out): AUC=?  Δ=?  p=?  n=?  → PASS/FAIL
- 阴性对照 AUC=?  → 在带内 / 越界
- 判定与解读: ...

## STAGE-A3 · Agent 自生成判据
- 证据包: rollouts=? stalled=? 未被 deadend_topo 解释=?
- 机制假设 #1: <一句话机制陈述>  → 判据名 <name>  → A+B 结果 ... → PASS/FAIL
- (若有) 机制假设 #2: ...
- 冻结产物: frozen/<name>.frozen.json  sha256=...
```

同时在 `logs/idea.md` §8 追踪专区加一条。

### 6.2 打包回传

```bash
bash $REPO/code/tools/stage_a/collect_results.sh
```

→ `$NAVFORGE_OUT/stage_a_handback_<日期>.tar.gz`（含报告 / 逐条 rollout / 冻结判据 /
agent 判据源码 / 终端日志 / 环境指纹，**不含大文件**）。

回传内容清单与"能分析出什么"，见 **§8**。

### 6.3 停下请示 PI

Stage B（跨栈部署到 UE/Infinigen）、Stage C（接 SAGE 训 π）都需 PI 明确点头。
**Agent 不得自主推进**（`idea.md` §7 红线：不自主放量生成 / 不自主启动 π 训练 /
不自主用 agent 判断充当失败真值标签）。

---

## 7. 排障

**Q1 `no HM3D scenes found under HM3D_ROOT=...`**
```bash
echo $HM3D_ROOT; ls $HM3D_ROOT
```
目录下需有 `val/`（或 `val_glb/`），其中每个场景一个子目录含 `.glb` / `.basis.glb`。

**Q2 `navmesh not loaded for xxx.glb`**
该场景没有预建 navmesh。脚本会打印 `LOAD FAILED` 并跳过，不阻塞。
若失败场景过多，在 `stage_a/hm3d_scenes.py::load_pathfinder` 的
`if not sim.pathfinder.is_loaded:` 处改为现场重建：
```python
ns = habitat_sim.NavMeshSettings(); ns.set_defaults()
sim.recompute_navmesh(sim.pathfinder, ns)
```
（改了要在 logs 里注明——navmesh 参数会影响所有几何结论。）

**Q3 栅格化很慢 / 卡住**
`rasterize_pathfinder` 是逐格调 `is_navigable` 的 Python 循环。大场景（60m×40m @ 0.08m）
约 40 万次调用、数秒量级。若明显更慢，调大 `--cell` 到 0.10–0.12。

**Q4 `regions=1` 且怎么调 `r_core` 都不变**
检查 `nav_area` 是否异常小（navmesh 只覆盖一小块），或场景是多层建筑
被高度切片切掉了主楼层。可试 `--scenes <单个场景名>` 单独调试。

**Q5 a2 的 AUC 只有 0.55**
这是**真结果**。先排除技术因素（a1 区域数是否合理、阴性对照是否越界），
排除后就如实记录：说明"拓扑 dead-end 能预测观测受限执行体卡停"这条
在 HM3D 上比在 Infinigen 上弱。这个负结果本身对 idea.md 有信息量。

**Q6 想看首版三个脚本**
在 `code/tools/deprecated/`，**仅作溯源，不得据其结论行动**（见 `logs/STAGE_A_AUDIT.md`）。

---

## 8. 跑完之后回传什么（供后续分析）

`collect_results.sh` 打的包已覆盖下列全部内容。按**分析价值**排序：

### 8.1 必传（缺了没法分析）

| 文件 | 内容 | 能分析出什么 |
|---|---|---|
| `reports/a2_deadend_topo_calibration.json` | a2 的 A+B 完整报告（含每场景 funnel/stability、B 段三组统计、verdict） | **方法可行性**：C3 的 A+B 反标定在真实数据上到底成不成立；哪一关卡住 |
| `reports/a3_<name>_calibration.json` | a3 同上 | **自扩展是否成立**（C1 的核心主张） |
| `rollouts/a2_*_rollouts.json`、`a3_*_rollouts.json` | **逐条 grounded rollout**（起终点、步数、卡停、progress/detour、所属区域、判据分数） | 分析价值最高的一份：能重算任意统计量、做失败模式聚类、找判据的系统性盲区、检验是否存在场景级混杂 |
| `reports/a3_failure_evidence.json` | 证据包（几何特征 + grounded 结果 + 是否已被解释） | 复核 Agent 的诊断链条：它看到的证据是否真支持它提出的机制 |
| `code/agent_criteria.py` | **Agent 写的判据源码** | Stage A ③ 的核心产物。判断"机制 vs 阈值"、是否越界读了非几何量、阈值是否卡在鲁棒带边缘 |
| `ENVIRONMENT.txt` | 包版本 / 环境变量 / HM3D 场景数 / git HEAD | 复现与排障；确认 `r_core` 等前提条件 |
| `logs/stage_a_log_2026-W31.md` | 你的实验记录（含选参理由、失败的机制假设） | 把数字还原成推理链；失败假设往往比成功的更有信息量 |

### 8.2 强烈建议传

| 文件 | 为什么 |
|---|---|
| `logs/run_a1.log` / `run_a2.log` / `run_a3*.log` | 终端输出里有逐场景的 `regions/edges/deg1/nav_area` 与逐场景卡停率，JSON 里没有的中间量 |
| `reports/a1_inventory.json` | 各场景的区域数、门宽分布——判断建图质量与 `r_core` 是否选对 |
| `frozen/*.frozen.{py,json}` | 冻结判据的源码 + SHA256 + 标定快照，Stage B 要直接用它 |
| `r_core` 扫描的几份 `sweep_rc*/a1_inventory.json` | 让我判断分割参数的稳定区间，而不是只看你选中的那一个点 |

### 8.3 如果失败了，额外传这些

| 情况 | 传什么 | 我能帮你判什么 |
|---|---|---|
| a1 建图退化 | 1–2 个典型场景的 `--scenes <name>` 单跑日志 | 是 `r_core` 问题、navmesh 质量问题，还是多层切片问题 |
| a2 A 段不过 | `a2_*_calibration.json` 里 `A.per_scene.*.robustness` | 是漏斗测试不过（分割和 Recast 打架）还是鲁棒带不过（阈值悬崖） |
| a2 B 段不过 | `rollouts/` 全量 | 是执行体太容易/太难卡停（全 0% 或全 100% 都没信息量），还是判据真的不预测卡停 |
| **阴性对照 AUC 越界** | 全部 | **最优先**：这说明标定管线本身有偏，其余结论全部作废，必须先修 |
| a3 反复不过 | 每次尝试的 `agent_criteria.py` 版本 + 各自的 calibration.json | 是机制假设错，还是当前 `FEATURE_KEYS` 表达不了这个机制（后者需要扩展特征集，是有价值的产出） |

### 8.4 **不要**传

- HM3D 场景文件 / `.glb` / 图像（体积大且我这边无法用）
- conda 环境整包
- `__pycache__`

### 8.5 一句话版本

> 跑完把 `stage_a_handback_*.tar.gz` 给我就够了。里面最关键的是
> **`rollouts/*.json`（逐条执行真值）+ `agent_criteria.py`（Agent 写的判据）+
> `*_calibration.json`（四关成绩单）** —— 有这三样我就能独立复核结论、
> 重算统计量、并判断 Stage A 是真过关还是数字巧合。
