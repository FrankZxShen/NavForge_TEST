# Ubuntu 执行卡 · 第二十八张 · 2026-08-06

> **A0 那一步你们抓到了一个我没看出来的 bug，而且带实测证据（holo_2 seed_1 的
> `view_how = metadata.visible`、`goal_seen_at = []`）。修法你们提的也完全正确。
> 我照做了 —— 而且自测又从同一个洞里挖出了它的另一半。**
>
> **但更值钱的是 A 步那条：holo_1 的 12 个候选目标全不可见。
> 那不是代码问题，那是关于 Holodeck 房子的一条事实，而我们的选法一直没能力测量它。**
>
> 🚩 **PI 指示仍然有效：不放量。** 本卡不需要任何梯度。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 27 的账

## ① 你们找到的 bug 是真的，修法照收

```python
if dets:
    if goal["name"] in seg_labels(...):
        return True, yaw, "seg"
    # ← 这里没有 return，继续往下掉
for o in metadata["objects"]:
    return bool(o.get("visible"))      # ← 0.7 m 内恒为 True
```

**seg 开着时它就是真值，没命中就是没命中。** 已按你们说的在 `if dets` 块内
直接 `return False, yaw, "seg-no-hit"`。

**实测证据那一句尤其好** —— `holo_2 seed_1 view_how=metadata.visible 且
goal_seen_at=[]`。**证据比论断有力得多，以后都这么写。**

## ② 自测把同一个洞的另一半也挖出来了

我按你们的修法改完，跑自测，**FAIL 了一条**：

```
[FAIL] ★ seg 开着但未命中 ⇒ 判「看不见」  got=metadata.visible(≤1.5m 量程)
```

原因：`if dets:` 对**空 dict** 也是假。而**对着白墙时 seg 就返回空 dict** ——
那是"seg 开着，这一帧啥也没检测到"，**不是"seg 拿不到"**。于是空帧照样掉进兜底。

⇒ 改成 `if dets is not None:`。**你们修了一半，自测把另一半揪出来了。**

## ③ A 步那条比 bug 更重要：**holo_1 的 12 个候选目标全不可见**

这不是代码问题。它是一条**关于生成器的事实**：
Holodeck 造的房子里，相当一部分物体**从任何可达点都拍不到**
（塞在柜子里、贴在天花板上、被家具挡死、或者根本没有分割 ID）。

**而我们的选法一直没能力测量这件事** —— 卡 27 的做法是
"挑一个目标 → 找能看见它的位姿"，代价 `O(候选 × 位姿)`，
候选上限我写死 12。**12 个全不可见就抛异常，然后我们什么也没学到。**

## ④ 顺带：你们那张表暴露了选法的第二个毛病

```
holo_2 seed 1-3  painting/book/print  → view_how = metadata.visible
holo_4 seed 1-8  armchair/frame/stool → view_how = metadata.visible
holo_5 seed 1-3  armchair/stool       → view_how = metadata.visible
```

**4/12 可用，而且能用的全是 TV / bed pillow。** 修掉假阳性之后，
这些 seed 不会变好 —— 它们会变成 **RuntimeError**。
所以光修 bug 不够，**选法本身要换**。

---

# PART 1 · 本卡的改法：把搜索反过来

## 从"挑目标 → 找位姿"改成"先扫房子 → 再挑目标"

```python
scan_visible_objects(c, reachable, n_scan=40)
    # 站 40 个可达点、各转 3 个朝向、记下 seg 到底报了什么
    # → {物体名: [看得见它的位姿…]}
```

三个好处：

| | |
|---|---|
| **不会失败** | 只要房子里有任何东西看得见，就一定挑得出目标。holo_1 不会再 RuntimeError |
| **代价从 O(候选×位姿) 变成 O(扫描点)** | 40×3 = 120 步，比卡 27 的 12×16=192 步还便宜，**而且覆盖全部物体** |
| **白拿一个房子级事实** | **这栋房子的候选物体里，有多大比例是从任何地方都看不见的** —— 正是 ③ 要量的那个数 |

第三条与 SAGE 在 HM3D 上的做法同构：`process_HM3D_data.py` 的 `best_object`
也是"先走路、再看终点拍到了什么"，**先有观测、再定目标**。

## 还加了两条诊断（都来自你们 A0 的线索）

* **线索③「起点就看得见目标」** → 落盘 `goal_visible_at_start`；
  `check_navdataset` 报出比例，**只报不拦**（超过 30% 才 FAIL，由 PI 决定要不要剔）。
  起点就看得见 ⇒ 无需探索 ⇒ 这条 episode 的 frontier 任务退化了。
* **线索①「project 模式判据不同源」** → 你们说得对。可视选点用 seg 判、
  产物用 project（无遮挡），两者会不一致。**本卡先不动**，因为卡 24 已定
  `--label-mode seg`；等真要用 project 时再处理，我记在这里免得忘。

## 自测

```
[PASS] ★ seg 开着但未命中 ⇒ 判「看不见」，不再掉到 1.5 m 量程的 metadata.visible  got=seg-no-hit
[PASS] seg 整个拿不到时，metadata 兜底仍然允许（只是标注了量程）
[PASS] ★ 扫描能摸清哪些物体看得见                          got=(['microwave oven'], 2)
[PASS] ★ 扫描后选出的目标确实可见，且记了房子级比例              got=('microwave oven', 0.5)
[PASS] ★ 房子里看不见的物体比例被算出来（这是关于生成器的独立事实）    got=0.5
```

总数：`thor_render_poses 47/47` ｜ `check_navdataset 17/17` ｜
`probe_nav_reward 24/24` ｜ `nav_label_noise 10/10` ｜
`make_probe_set 14/14` ｜ `goal_visibility_audit 12/12`。

---

# PART 2 · 任务

## A · 自测 + **先把那个房子级事实量出来**（holo_1 是重点）

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.thor_render_poses --selftest         # 47/47

python -m tools.stage_a.thor_render_poses --render \
  --platform cloudrendering --gpu-device 0 --label-mode seg --goal-kind object \
  --house <holo_1 的 json> --scene-id scan_1 --seed 0 --n-scan 40 \
  --out-root "$NAVFORGE_WORK/CG-DATA-SCAN" 2>&1 | tee "$NAVFORGE_WORK/c28_scan1.txt"
```

现在会多打两行：

```
★ 这栋房子：候选物体 N 个，**其中只有 M 个（X%）从任何地方看得见**
⚠ 起点就拍到了目标 ⇒ 这条 episode 无需探索（若触发）
```

**回执写四栋房子各自的 `N / M / X%`。** 这是本卡最有价值的一个数 ——
它直接决定"Holodeck 一栋房子能出几条有效 episode"，也就决定了放量要放多少。

⚠ **若 holo_1 连扫描都一个物体都看不见**：那就是这栋房子作废（不是代码问题）。
把扫到的名字清单回传，**别调 `--n-scan` 硬凑**。

## B · 重渲全部 + 过闸门

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card24.bak"
```

4 栋 × 4 seed，**Controller 复用**。⚠ 每栋房子扫描只需做一次，
若你们的驱动脚本能把 `vis_map` 在同栋房子的多个 seed 间复用，就复用
（`render_to_sage(..., vis_map=…)` 已经支持）；不方便就重扫，40×3 步不贵。

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c28_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c28_audit.txt"

python -m tools.stage_a.goal_visibility_audit \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out "$NAVFORGE_WORK/c28_goalvis.json"
```

**十一条全 PASS 且 `目标一次都没拍到 = 0/N` 才准进 C。**
第十条（终点拍到目标）**不许放宽**。
第十一条（起点退化比例）**是报数不是拦路**，超了写清楚就行。

⚠ 若同一栋房子的 4 个 seed 挑出了**同一个目标**（可见物体太少时会这样），
如实写 —— 那说明这栋房子撑不起 4 条 episode，**别改代码去凑**。

## C · 送分题（这次终于该够条数了）

```bash
python -m tools.stage_a.make_probe_set \
  --src "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out-root "$NAVFORGE_WORK/probe28" --max-per-seed 4 \
  --out "$NAVFORGE_WORK/c28_probe_manifest.json"
```

**easy 臂 ≥ 30 条**才准判读。不够就停下回传诊断表 ——
**并且这次要把"为什么不够"和 A 步的房子级比例对上账**。

够了各跑一次纯推理（**不算梯度、不存 checkpoint**），然后照旧判读：

| 差值 | 结论 | 卡 29 走哪条 |
|---|---|---|
| **≤ 0.10** | 模型没在看图 | 修图文对齐 / 图序 |
| **> 0.25** | 模型看得见 | SFT 暖启 + 降噪 |
| 0.10 ~ 0.25 | 说不清 | 加大条数 |

## D · 大扫描复现

96 组 × n=8 纯推理，报**有效组比例 + CI + 索引直方图 + 按 GT 索引分层 + lift**。
卡 25 的基线是 `0.083 [0.043, 0.156]`。

## E · 周志

`§33.50` 记三件：① 你们找到的 `metadata.visible` 假阳性（**记你们的名字**）；
② 空 dict 那另一半；③ **Holodeck 房子的可见物体比例** —— 这条要单列，
它是关于生成器的独立发现，将来写论文用得上。

---

# PART 3 · 做完 A–E 就停

```
❌ 不放量生成 —— PI 会单独发话
❌ 不算梯度
❌ 不为了让闸门过去而放宽它
❌ 不调 --n-scan 去硬凑可见物体
```

---

# PART 4 · 回执模板

```markdown
## 执行卡 28 · 回执

### A · 自测 + 房子级可见比例（★ 本卡最有价值的数）
- thor_render_poses __/47 ｜ check_navdataset __/17
| 房子 | 候选物体 N | 看得见 M | 比例 | 扫描耗时 |
|---|---|---|---|---|
| holo_1 | __ | __ | __% | __ s |
| holo_2 | __ | __ | __% | __ s |
| holo_4 | __ | __ | __% | __ s |
| holo_5 | __ | __ | __% | __ s |
- holo_1 是否仍然全不可见 = __（是的话贴扫到的名字清单）

### B · 重渲 + 闸门
- 4 栋 × 4 seed ｜ 闸门 __/11 ｜ train __ ｜ val __
- goal_visibility：目标一次都没拍到 = __/N（**必须 0**）
- 起点就看得见目标的比例 = __
- 同一栋房子 4 个 seed 挑到重复目标的情况 = __

### C · 送分题
- easy __ 条（要 ≥30）｜ null __ 条
- **acc(easy)=__ ｜ acc(null)=__ ｜ 差值=__**
- **判读 = 没在看图 / 看得见 / 说不清** = ____
- 若不够 30 条：与 A 步的可见比例怎么对上账 = ____

### D · 大扫描
- 组数 __ ｜ **有效组比例 __ ｜ CI [__, __]**（卡 25：0.083）
- 索引直方图 __ ｜ lift __ ｜ 判级 __

### E · 周志 §33.50 ✅

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；发日志前 `grep -R 'sk-'`。
2. **不放量生成** —— PI 已明确。
3. **不算梯度** —— 一旦要训就停下问 PI。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）。
5. **不改 SAGE / Holodeck 源码**；overlay 只在 `verl_patch/build/`。
6. **任何进入模型上下文的文本一律英文**（G4）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ⚠  **可见物体比例未知** ⬅ 本卡 A 第一次测量它
THOR 渲染器      ✅  cloudrendering 156 ms/帧 ＋ Controller 换房复用
目标 / 终点选法  ✅  先扫描后挑目标，不会失败，且顺带量出房子级事实
数据闸门         ✅  11 条（终点可见性 + 起点退化）
"模型在不在看图" ⏸  等本卡 C —— 第四次尝试
放量生成         ⏸  等 PI 发话
a3'' / Infinigen ⏸  挂起
```
