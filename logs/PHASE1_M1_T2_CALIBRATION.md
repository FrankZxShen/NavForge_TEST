# Phase 1 · M1.0 · T2 结构裁判 `phase1_structure_qc.py` 标定报告

> 2026-07-21(W30)· Agent 执行 · 对应 `PHASE1_WORKFLOW.md` §5·T2
> 脚本:`NavForge_TEST/code/tools/phase1_structure_qc.py`
> 产物:`spear/examples/lane_b_validate/out/phase1/qc/`(structure_*.json、calib_G_*.png、calibration_summary.json)

## 0. 结论先行

- **裁判可用(经 v2 修正)**。四个检测器(dead_end / hub / narrow / shortcut)在**已知拓扑**的合成图上**全部正确**(C0 ALL PASS),且对拓扑变化敏感(C1 PASS)。
- **v2 修了两个真 bug**(PI 目视「圆点数字标错位」触发):① exterior 空地被误当成一个巨型 hub 节点(污染 hub/rooms/leaf 计数);② 画点 x/y 转置。修正后**无 Phase 0 场景存在真 hub**(hub 仅合成标定可验)。详见「v2 修正」节。
- 标定过程**改了三版建图算法**,并**挖出一个真问题**:Phase 0 复用的 `wall_boxes_<tag>.csv` 在墙抽取时**把部分门洞封死了**,导致个别房间**假性孤立**。已用真实 navmesh 采样点交叉验证坐实(非裁判 bug)。
- **对 Phase 1 的直接影响**:Phase 1 **不要**从 `wall_boxes` 反推图,应走 `--from-floorplan`(TODO)**从户型 dict 精确建图**——户型是我们生成的,rooms/doors 已知,无抽取有损性。Phase 0 几何仅作「裁判在真实几何上不崩」的压力测试,不作结构 GT。

## 1. 数据实况(标定中查清,写给后续 Agent)

- 坐标系:UE 世界坐标,**单位 cm**,与 `find_doorways.py` 同(CELL=8cm 栅格)。
- `wall_boxes_<tag>.csv`:`cx,cy,dx,dy,zmin,zmax` 轴对齐墙盒。**关键实况**:墙盒把每个房间**封死**,门洞**没被刻进墙盒**——`open_free=~walls` 直接分裂成一间间封闭房间。故:
  - **节点** = `open_free` 的连通块(滤外部+碎块,阈值 `MIN_ROOM_M2=0.6`)。
  - **边** = `doorways_<tag>.json` 的每个门 → 分配给其邻域窗口内**最近的两个不同房间**(nearest-two-rooms)。
- `doorways_<tag>.json`(find_doorways 检测,门宽过滤 55–140cm):作**边**来源;但检测不全 + 个别真门被墙抽取封死 → **少数房间假性孤立**。
- `blockers_<tag>.json`:Phase 0 的运行时封门盒。**关键实况**:`#blockers == #doors`,即 Phase 0 trap 是**封『全部』门**、把整栋拆成孤立房间的粗暴手段(正是 Phase 1 要取代的东西)。故 **blockers 不能当逐结构 GT**,只作 `--close-blockers` 受控扰动。
- `nav_points_<tag>_walls.csv`(仅 Multi/M1/Trap1 有):真实 navmesh 采样点,是**最可信的连通性 GT**,用于交叉验证抽取有损性。

## 2. 建图算法(最终版,三次迭代后)

- 迭代 1(固定法向偏移采样门两侧房间):偏移落进厚墙采到空 → 边严重缺失。**弃**。
- 迭代 2(测地分水岭多源 BFS):因 `open_free` 本身已被墙封成孤立房间,盆地互不相接 → 几乎零边。**弃**(但过程坐实了「墙封死房间」这一实况)。
- **迭代 3(最终):节点=open_free 连通块,边=doorway 最近两房间**。见脚本 `build_graph()`。narrow 取门净宽(=门盒长边,短边≈墙厚30)与走廊距离变换净宽的较小者;shortcut 取「移除某边后端点最短路 ↑ 倍数」的最大值。

## 3. 标定三支柱

### C0 · 检测器逻辑(合成已知拓扑,`--selftest`)—— **ALL PASS**
| 用例 | 构造 | intent_matched |
|---|---|---|
| dead_end | 链 A-B-C + B 挂叶子 D | ✅ True |
| hub | 中心接 5 外围(度=5) | ✅ True |
| narrow | 单边门宽落 band | ✅ True |
| shortcut | 三角形(直连短、绕行 >1.8×) | ✅ True |
| neg(直链) | 5 节点直链 | ✅ hub/narrow/shortcut 均不误报(端点叶子=正确) |

> 数学事实(写进报告防误解):**连通图有环 ⟺ 存在 shortcut;无环(树)⟺ 存在叶子(dead_end)**,二者必居其一——不存在「四检测器全不触发」的连通图。故负样本只验 hub/narrow/shortcut 无误报。

### C1 · 拓扑敏感性(合成单门移除,Multi)—— **PASS**
移除 G 的桥边会增连通分量/产生新叶子(桥边 2 条),裁判能检出拓扑变化。

### D · 抽取有损性诊断(**非裁判 bug**)
10 场景里 7 个出现孤立房间(Multi 1、Trap1 2、Trap3 1、Trap4 2、Trap6 1、Trap8 1、Trap9 2)。
**交叉验证**:Multi 的孤立房间被真实 navmesh **覆盖 267 个采样点** → 该房间实际可导航,孤立纯属 `wall_boxes` 把门封死 → **抽取有损性坐实**。

### 10 场景结构表(base,无封门)—— **v2 已修正 exterior 剔除 bug**
| tag | rooms | doors | comp | maxdeg | leaf | iso | minDoor(cm) | maxDetour |
|---|---|---|---|---|---|---|---|---|
| Multi | 3 | 1 | 2 | 1 | 2 | 1 | 120 | 1.00 |
| M1 | 1 | 0 | 1 | 0 | 0 | 1 | – | 1.00 |
| Trap1 | 5 | 2 | 3 | 2 | 2 | 2 | 64 | 1.00 |
| Trap2 | 4 | 3 | 1 | 3 | 3 | 0 | 72 | 1.00 |
| Trap3 | 5 | 5 | 1 | 3 | 1 | 0 | 56 | **5.25** |
| Trap4 | 4 | 1 | 3 | 1 | 2 | 2 | 56 | 1.00 |
| Trap5 | 3 | 2 | 1 | 2 | 2 | 0 | 56 | 1.00 |
| Trap6 | 4 | 3 | 1 | 2 | 2 | 0 | 96 | 1.00 |
| Trap8 | 5 | 4 | 2 | 2 | 0 | 1 | 56 | **5.04** |
| Trap9 | 8 | 6 | 2 | 3 | 3 | 1 | 56 | 1.00 |

> **重要更正(v2)**:早期版本把**房屋外部空地**误当成一个巨型节点,导致虚假 hub(Trap9 maxdeg 显示 6、Trap2/3 显示 4)。修正后**无任何 Phase 0 场景存在 maxdeg≥4 的真 hub 房间**——所以 **hub 判据只能靠合成 selftest 验证,Phase 0 真实数据里没有 hub 正样本**(记入局限)。Trap3/Trap8 自带 shortcut(detour ~5×),是免费 shortcut 正样本。

### v2 修正的两个真 bug(由 PI 目视「圆点数字标错位」触发排查)
1. **exterior 被当节点(严重)**:`open_free` 的最大连通块是房屋外部空地(触栅格边界),旧的「>0.4 总面积才剔除」阈值放过了它 → 外部沿房屋周边的门连了多间房 → 被判成度 6 的假 hub,且污染 rooms/leaf 计数。**修正**:栅格外扩 MARGIN=50cm 后真实房间不触边界,故**凡触栅格边界的连通块一律剔除**。
2. **节点画点 x/y 转置(表面症状)**:质心命名 `ys,xs=np.where(...)` 把 dim0/dim1 弄反,画点落在错误位置(PI 看到的「数字标错位」);且质心对 L 形房间可能落在房外。**修正**:用 `np.nonzero` 正确取 (ix,iy);画点/连边改用**代表内点**(距离变换最深格,保证落在房内)。
> 教训:目视核对(overlay)不是走过场——正是「数字位置不对」这个视觉线索,牵出了 exterior-as-hub 这个会让整张记分卡 hub 列全错的实质 bug。C0/C1 合成标定过不了这种「真实几何特有」的坑,必须靠真实场景 overlay 兜底。

## 4. 待办(交给 M1.1 / 后续)

1. **`--from-floorplan`(P0 优先级)**:从 Phase 1 户型 dict(rooms=Polygon、doors=LineString)直接建 G,绕开抽取有损性。这是 Phase 1 判 G2/G8 的正路;当前脚本已留好 `compute_metrics` 复用接口,只差一个 dict→G 的入口(需在 infinigen env 用 shapely,或把多边形序列化成顶点数组在 base env 栅格化)。
2. **人工核对 overlay**:`calib_G_*.png` 逐张目视(红点=叶子/死胡同,橙点=度≥4/hub)。Multi 已核对——图结构合理,唯一孤立房已归因。
3. 参数 `[PI可调]`:`AGENT_RADIUS=17cm`、`NARROW_MARGIN=15cm`、`SHORTCUT_GAIN=1.8`、`MIN_ROOM_M2=0.6`。改动须记此表。

## 5. 复现命令
```bash
cd /mnt/data/joey_tr/zhixuan/NavForge_TEST/code
python3 tools/phase1_structure_qc.py --selftest      # 检测器逻辑标定(应 ALL PASS)
python3 tools/phase1_structure_qc.py --calibrate     # 全 10 场景 + overlay + summary
python3 tools/phase1_structure_qc.py --tag Trap4 --intent_knob shortcut   # 单场景判据
```

---

# 附:M1.0 · T1 工程指标采集器 `phase1_metrics.py` 回归

> 脚本 `NavForge_TEST/code/tools/phase1_metrics.py`。判 §2 DoD 的 **G3–G7**(工程健康度),与 T2 结构裁判(判 G2/G8)互补。指标全部**从场景现成产物直接算**,不解析 Phase 0 脚本的 stdout。

## 指标定义(对齐 workflow §2)
- **G3 verifier_pass**:geom footprint 有限、非退化(>1e6判退化,捕获1e23)、单边落 [2,100]m。
- **G4 navmesh_build**:`nav_points_<tag>_walls.csv` 存在且 ≥50 点。
- **G5 reachable_rate**:`1 − 最大未覆盖连通块/室内可走地面`。**关键设计**:分母**扣掉家具占地**;用「最大未覆盖*连通块*」而非「总未覆盖」——零散小点=nav 采样稀疏(不算死区),一大片连续未覆盖=真的走不到的死区。复用 T2 的 exterior 剔除。
- **G6 collision_rate**:家具「出房间」(footprint <50% 落在地板内=穿墙/悬空)比例。**直接复用 `collision_analysis.py` 的 `frac_in` 判据**。
- **G7 gen_time**:四段墙钟之和,只记录不卡阈值。

## 回归结果(Phase 0 已知良好场景,应给出健康指标)
| tag | G3 | footprint(m) | G4 | #navpts | G5 reach | G6 coll | #furn |
|---|---|---|---|---|---|---|---|
| Multi | ✅ | 14.0×19.0 | ✅ | 1500 | **0.965** | 0.0 | 151 |
| M1 | ✅ | 6.5×18.5 | ✅ | 1500 | **0.996** | 0.0 | 44 |
| Trap1 | ✅ | 15.5×16.5 | ✅ | 1500 | 0.943 | 0.0 | 135 |
| Trap2–9 | ✅ | 13–24m | –(无navpts) | 0 | –(无navpts) | 0–3.1% | 135–318 |

- **判读**:最干净的 Multi/M1 **G5 过 0.95 阈值**(0.965/0.996)、G3/G4 全过、G6=0 → **采集器在已知良好场景上给出健康指标,标定通过**。Trap1 0.943 略低(trap 场景本就有意结构,且此处未应用 blockers,属正常)。
- **G5 阈值演进(记账)**:初版「覆盖率」定义把家具占地和采样稀疏冤算进不可达 → 已知良好的 Multi 只有 0.826,会误判 fail;改为「最大未覆盖连通块 + 扣家具」后 Multi=0.965,known-good 正确通过。**这验证了「让已知良好场景通过」是标定指标的必要 sanity check**。
- Trap2–9 无 nav_points(Phase 0 只给 3 个场景采了 navmesh),故 G4/G5 触不到;**Phase 1 每场景都会现生成 nav_points,不受此限**。

## 复现
```bash
python3 tools/phase1_metrics.py --regress          # 全 10 场景
python3 tools/phase1_metrics.py --tag Multi --t_gen 120 --t_export 30 --t_build 200 --t_sample 90
```

## M1.0 出口状态
- ✅ **T1 `phase1_metrics.py`** + ✅ **T2 `phase1_structure_qc.py`** 均写完并在 Phase 0 场景回归/标定通过。**两个 QC 裁判就位 = M1.0 出口(D1,Agent 自主)达成**。
- **下一步 M1.1**(参数化户型 + 跑通 UE 全流水线)涉及 Infinigen 生成 + UE,属需 PI 点头的范围。裁判侧仍差:结构裁判的 `--from-floorplan` 精确建图入口(Phase 1 判 G2/G8 的正路),建议放在 M1.1 与首个户型一起做。
