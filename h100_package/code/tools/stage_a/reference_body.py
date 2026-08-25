#!/usr/bin/env python3
# stage_a/reference_body.py — B 段「参考执行体」
#
# ============================================================================
# 执行体契约（idea.md v7 §1.5）—— 三条缺一不可，本文件是它们的实现处
# ============================================================================
#   E1 会规划        —— A*/FMM 在其**当前所知**地图上求最优路。
#                       （规划器是已解决问题；不会规划的执行体测的是「会不会撞墙」，
#                         而 EXP-023 已判定：同 570 对起止点，直线体卡停 69%、
#                         会规划体卡停 0%(8/8 场景) → 卡停 100% 是执行体的产物。）
#   E2 只看已观测部分 —— 增量占据图**只由视线可见性写入**；禁止对完整 navmesh 调
#                       find_path/geodesic/snap_point，禁止逐格刷全图。
#                       本文件用 `ObservationGate` 在**运行期**强制：任何世界查询
#                       必须发生在当前位置的传感半径内，越界直接抛异常。
#                       （不是靠源码扫描"提醒"，是物理上问不到。）
#   E3 决策显式在 frontier 上 —— 每次选择都记录候选集 + 选中项 + 理由，供 C1 诊断。
#
# 两次翻车的记账（不要再犯第三次）：
#   首版   stage_a_hm3d_deadend.py : 会规划 ✅ 但**全知** ❌ → 卡停≡目标不可达，同义反复
#   重写版 BlindGreedyBody         : 观测受限 ✅ 但**不会规划** ❌ → 测杂物与墙，不测建筑
#   本版   FrontierBody            : 会规划 ✅ + 只看已观测 ✅ + 决策在 frontier 上 ✅
#
# 选择规则**故意贪心**（默认「选欧氏上最接近目标的 frontier」）：
#   这不是缺陷，是设计。只有会败的尺子才有诊断力——一个完美的选择策略在任何世界里
#   都不失败，测不出任何东西。decoy 旋钮（欧氏近但测地远）正是这条规则的天敌。
#
# 铁律：oracle 测地距离只允许出现在**评分器**里（算 path_ratio 的分母），
#      绝不允许出现在执行体里。本文件用模块边界物理隔开：
#      class FrontierBody = 执行体（拿不到 geodesic）；def score_episode = 评分器。

import inspect
import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------------------
# 默认参数（全部可扫；改动须记账）
# ---------------------------------------------------------------------------
STEP_LEN = 0.25          # m/步，与 Phase 0/1 一致
MAX_STEPS = 400          # 步。**固定且慷慨**：400×0.25 = 100 m 行程。
                         # 为什么不按测地距离设预算：那会把 oracle 泄漏进执行体（E2）。
                         # 为什么要慷慨：旧 a2 用 60 步(=15 m) 而样本测地中位数 8.8m、
                         # 最大 14.7m，"没到达"与"路程长"完全混杂（idea.md §0.2）。
SUCCESS_RADIUS = 0.4     # m，到目标此距离内视为到达

MAP_CELL = 0.15          # m/格，增量占据图分辨率
MAP_HALF_EXTENT = 40.0   # m，以起点为中心预分配的半边长。
                         # ⚠ 预分配 ≠ 知识：所有格初始为 UNKNOWN，只有射线走到才写入。
SENSOR_RANGE = 5.0       # m，深度传感器可靠量程（也是 E2 的运行期硬边界）
N_RAYS = 90              # 每次观测的射线数（360° 均匀）
OBSERVE_EVERY = 4        # 每走几步做一次观测（4 步 = 1 m）
REDECIDE_EVERY = 12      # 每走几步重新做一次 frontier 决策（允许放弃当前 frontier）
FRONTIER_REACH = 0.6     # m，视为「到达该 frontier」的半径
MIN_FRONTIER_CELLS = 2   # 小于此的 frontier 簇丢弃（滤噪）
STUCK_WINDOW = 3         # 连续多少步近乎零位移视为局部卡住（触发重规划，不是失败）
STUCK_DISP = 0.02        # m
VISIT_CELL = 0.5         # m，回溯统计用的粗栅格
REVISIT_GAP = 8          # 步，间隔小于此的重访不计回溯（滤抖动）

UNKNOWN, FREE, BLOCKED = 0, 1, 2

_FORBIDDEN_WORLD_CALLS = ("geodesic", "find_path", "ShortestPath", "snap_point",
                          "random_point", "sample_points", "navigable_area")


# ===========================================================================
# E2 的运行期强制：观测闸门
# ===========================================================================
class ObservationGate(object):
    """把 pathfinder 包成「只能在传感半径内提问」的受限接口。

    这是 E2 从**约定**升级成**机制**的地方：执行体不是"被要求不要作弊"，
    而是**物理上问不到**传感半径以外的世界——越界即抛异常，测试会立刻发现。
    """

    def __init__(self, pf, sensor_range=SENSOR_RANGE, slack=0.35):
        self._pf = pf
        self.sensor_range = float(sensor_range)
        self.slack = float(slack)      # 容许 try_step 落点略超半径
        self._pose = None
        self.n_queries = 0
        self.n_steps_queried = 0

    def set_pose(self, pos):
        self._pose = np.asarray(pos, dtype=float).copy()

    def _check(self, p, what):
        if self._pose is None:
            raise AssertionError("ObservationGate: 未设置 pose 就查询世界")
        q = np.asarray(p, dtype=float)
        d = float(np.hypot(q[0] - self._pose[0], q[2] - self._pose[2]))
        if d > self.sensor_range + self.slack:
            raise AssertionError(
                "E2 VIOLATION: %s 查询点距当前位置 %.2fm > 传感半径 %.2fm。"
                "执行体试图访问未观测区域（这正是首版全知 oracle 的错误）。"
                % (what, d, self.sensor_range))

    # --- 允许的两个能力 ---
    def is_navigable(self, p):
        self._check(p, "is_navigable")
        self.n_queries += 1
        return bool(self._pf.is_navigable(p))

    def try_step(self, start, end):
        self._check(start, "try_step(start)")
        self._check(end, "try_step(end)")
        self.n_steps_queried += 1
        return np.asarray(self._pf.try_step(start, end), dtype=np.float32)

    # --- 其余一律封死 ---
    def __getattr__(self, name):
        if name in _FORBIDDEN_WORLD_CALLS:
            raise AssertionError(
                "E2 VIOLATION: 执行体调用了全局 oracle `%s`。"
                "参考体受限的是**观测**，但 `%s` 会泄漏未观测区域的信息。" % (name, name))
        raise AttributeError(name)


# ===========================================================================
# 增量占据图（只由观测写入）
# ===========================================================================
class PartialMap(object):
    """以起点为中心的增量占据栅格：UNKNOWN / FREE / BLOCKED。

    ⚠ 预分配整块数组**不构成知识**——所有格初始 UNKNOWN，只有射线实际走到的格
    才会被写成 FREE/BLOCKED。任何"用 pf.is_navigable 逐格刷全图"的写法都违反 E2，
    也会被 ObservationGate 当场拦下（那些格远在传感半径之外）。
    """

    def __init__(self, center_xz, cell=MAP_CELL, half_extent=MAP_HALF_EXTENT):
        self.cell = float(cell)
        n = int(np.ceil(2 * half_extent / self.cell)) + 1
        self.lo = np.asarray(center_xz, dtype=float) - half_extent
        self.state = np.zeros((n, n), dtype=np.int8)
        self.n = n
        self.version = 0                 # 每次写入自增，用于规划图缓存失效
        self._csr = None
        self._node_id = None
        self._csr_version = -1
        # **碰撞证据**（本体撞上去、动不了的格）。它比射线推断强：射线是"我以为那儿能过"，
        # 碰撞是"我试过，过不去"。故 sticky 格不允许被后续扫描改回 FREE。
        # 为什么必须有（2026-07-29 EXP-041）：门框恰好横跨一个地图格时，穿门的射线会把
        # 该格写成 FREE → 规划器让本体贴着门框往墙里走 → 卡停 → 标 BLOCKED → 下一次
        # 扫描又写回 FREE → 死循环。实测单条 episode 130 次卡停、净位移 0、预算全废。
        self._sticky = set()

    # ---- 坐标 ----
    def cell_of(self, xz):
        ix = int((float(xz[0]) - self.lo[0]) / self.cell)
        iz = int((float(xz[1]) - self.lo[1]) / self.cell)
        return ix, iz

    def world_of(self, ix, iz):
        return np.array([self.lo[0] + (ix + 0.5) * self.cell,
                         self.lo[1] + (iz + 0.5) * self.cell], dtype=float)

    def inside(self, ix, iz):
        return 0 <= ix < self.n and 0 <= iz < self.n

    def get(self, ix, iz):
        return int(self.state[ix, iz]) if self.inside(ix, iz) else BLOCKED

    def set(self, ix, iz, v, sticky=False, force=False):
        """写入一格。`sticky=True` 记为碰撞证据；此后只有 `force` 能改写它。

        `force` 只有一个合法用途：本体自身所在的格必定可站（比碰撞证据更强的直接证据）。
        """
        if not self.inside(ix, iz):
            return
        if (ix, iz) in self._sticky and not force:
            return
        if sticky:
            self._sticky.add((ix, iz))
        if self.state[ix, iz] != v:
            self.state[ix, iz] = v
            self.version += 1

    # ---- 观测写入 ----
    def integrate_scan(self, gate, pos, n_rays=N_RAYS, sensor_range=SENSOR_RANGE):
        """从 pos 发射 n_rays 条射线，逐格问 is_navigable，命中障碍即停。

        这就是「深度相机 + 占据建图」的最小抽象：**只有视线走到的格才被写入**。
        已知格不重复查询（缓存），因此在同一房间反复观测几乎不花代价。
        """
        gate.set_pose(pos)
        y = float(pos[1])
        cx, cz = float(pos[0]), float(pos[2])
        ix0, iz0 = self.cell_of((cx, cz))
        self.set(ix0, iz0, FREE, force=True)          # 自身所在处必可站（最强证据）
        march = self.cell * 0.5
        for ang in np.linspace(0.0, 2.0 * np.pi, int(n_rays), endpoint=False):
            dx, dz = float(np.cos(ang)), float(np.sin(ang))
            t = march
            while t <= sensor_range:
                x, z = cx + dx * t, cz + dz * t
                ix, iz = self.cell_of((x, z))
                if not self.inside(ix, iz):
                    break
                st = self.get(ix, iz)
                if st == BLOCKED:
                    break
                if st == FREE:
                    t += march
                    continue
                if gate.is_navigable((x, y, z)):
                    self.set(ix, iz, FREE)
                    t += march
                else:
                    self.set(ix, iz, BLOCKED)         # 视线被挡：其后一律不可见
                    break

    # ---- 规划（E1）：已知自由区上的距离场 ----
    def _build_csr(self):
        from scipy.sparse import coo_matrix
        free = self.state == FREE
        n_free = int(free.sum())
        node_id = np.full(free.shape, -1, dtype=np.int64)
        if n_free == 0:
            self._csr, self._node_id, self._csr_version = None, node_id, self.version
            return
        node_id[free] = np.arange(n_free)
        H, W = free.shape
        rows, cols, vals = [], [], []
        for dx, dz, w in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142136), (1, -1, 1.4142136)):
            a = node_id[max(0, -dx):H - max(0, dx), max(0, -dz):W - max(0, dz)]
            b = node_id[max(0, dx):H - max(0, -dx), max(0, dz):W - max(0, -dz)]
            m = (a >= 0) & (b >= 0)
            if not m.any():
                continue
            rows.append(a[m]); cols.append(b[m])
            vals.append(np.full(int(m.sum()), w * self.cell))
        if not rows:
            self._csr, self._node_id, self._csr_version = None, node_id, self.version
            return
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        g = coo_matrix((np.concatenate([v, v]),
                        (np.concatenate([r, c]), np.concatenate([c, r]))),
                       shape=(n_free, n_free)).tocsr()
        self._csr, self._node_id, self._csr_version = g, node_id, self.version

    def distance_field(self, src_cell):
        """从 src 出发、**只在已知自由区上**的最短距离场 + 前驱（= FMM 的离散版）。

        一次 C 级调用同时给出到所有候选 frontier 的代价——这正是 SemExp/PONI 一族
        用 FMM 做的事。未知格视为不可通行（没看见的地方不能假设能走）。
        """
        if self._csr_version != self.version or self._csr is None:
            self._build_csr()
        if self._csr is None:
            return None, None, None
        ix, iz = src_cell
        if not self.inside(ix, iz) or self._node_id[ix, iz] < 0:
            return None, None, None
        from scipy.sparse.csgraph import dijkstra
        d, pred = dijkstra(self._csr, indices=int(self._node_id[ix, iz]),
                           return_predecessors=True)
        return d, pred, self._node_id

    def path_to(self, dist, pred, node_id, dst_cell):
        """从距离场回溯出到 dst 的折线（世界坐标 (x,z) 列表）。"""
        ix, iz = dst_cell
        if not self.inside(ix, iz) or node_id[ix, iz] < 0:
            return []
        t = int(node_id[ix, iz])
        if not np.isfinite(dist[t]):
            return []
        cells = np.argwhere(self.state == FREE)
        pts, cur, guard = [], t, 0
        while cur >= 0 and guard <= len(cells) + 5:
            cy, cx_ = cells[cur]
            pts.append(self.world_of(int(cy), int(cx_)))
            cur = int(pred[cur])
            guard += 1
        pts.reverse()
        return pts

    # ---- frontier 提取（E3）----
    def frontiers(self, min_cells=MIN_FRONTIER_CELLS):
        """frontier = 已知自由 ∥ 未知 的边界，按连通簇聚合。

        返回 [{"cell":(ix,iz), "xz":(x,z), "n_cells":k}, ...]
        """
        free = self.state == FREE
        unknown = self.state == UNKNOWN
        if not free.any() or not unknown.any():
            return []
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        border = free & ndimage.binary_dilation(unknown, structure=cross)
        if not border.any():
            return []
        lbl, n = ndimage.label(border, structure=np.ones((3, 3), dtype=bool))
        out = []
        for k in range(1, n + 1):
            mask = lbl == k
            cnt = int(mask.sum())
            if cnt < min_cells:
                continue
            xs, zs = np.nonzero(mask)
            # 代表点 = 簇内离质心最近的**真实** frontier 格（质心可能落在墙里）
            cx, cz = xs.mean(), zs.mean()
            j = int(np.argmin((xs - cx) ** 2 + (zs - cz) ** 2))
            ix, iz = int(xs[j]), int(zs[j])
            out.append({"cell": (ix, iz), "xz": self.world_of(ix, iz), "n_cells": cnt})
        return out

    def segment_free(self, a_xz, b_xz):
        """部分图上，a→b 的直线是否全程落在**已知自由**格里。

        给"前瞻取路点"用：路径本身沿着图的边走是对的，但把第 k 个路点当直线目标
        等于**抄近道**，在门框处会横切过墙。这个检查只用本体自己的地图，不碰 oracle。
        """
        a = np.asarray([float(a_xz[0]), float(a_xz[1])], dtype=float)
        b = np.asarray([float(b_xz[0]), float(b_xz[1])], dtype=float)
        d = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(d / (self.cell * 0.5))))
        for t in np.linspace(0.0, 1.0, n + 1):
            p = a + (b - a) * t
            if self.get(*self.cell_of(p)) != FREE:
                return False
        return True

    def stats(self):
        return {"known_free_cells": int((self.state == FREE).sum()),
                "known_blocked_cells": int((self.state == BLOCKED).sum()),
                "known_free_m2": float((self.state == FREE).sum()) * self.cell ** 2}


# ===========================================================================
# 参考执行体
# ===========================================================================
class FrontierBody(object):
    """观测受限 + 会规划 + 决策显式在 frontier 上的冻结参考执行体。

        观测(视线光栅化) → 增量占据图 → 提取 frontier
          → 【选择策略：冻结、故意贪心、可诊断】
          → 在**部分图**上求距离场并跟随路径 → 循环

    任务语义 = PointNav：**目标坐标已知、地图未知**。
    （decoy 的故事正是如此——你知道目标在哪，只是不知道它被一堵没有门的墙隔着。）
    """

    name = "frontier_greedy_euclid"
    # v3：D9/D10 结案 —— 升级 scorer（④ 打掉齐次性）+ 几何门控（①）+
    # 退化检测（③）+ 尾部闸门（⑤）。产物 meta 会记录此版本。
    # v6：卡 8 T1 修复检测器近距离 LOS + T2 统一 n_steps 口径。
    # ⚠ T3 退化阈值 n_stuck_events/t > 0.02 在运行时 t 始终正确，不受 n_steps bug 影响；
    #    卡 7 的标定是用 census 数据做的近似，现 n_steps 修复后二者一致。
    version = 6

    # --- 契约的机器可读声明（assert_executor_contract 会逐条断言）---
    uses_global_planner_on_full_map = False   # E2
    plans_on_partial_map = True               # E1
    exposes_frontier_choice = True            # E3
    # 兼容旧断言名（旧 calibrate 里检查的是这个）
    uses_global_planner = False

    # "semantic" = D8（PI 2026-07-30）：**真的会用语义**的选择规则。
    # 它在 FBE 的路径代价上乘一个语义系数（见 semantic_policy.SemanticScorer），
    # 系数只由**执行体自己观测到的非目标物体**决定 —— 不碰 oracle、不碰目标坐标。
    SELECTION_RULES = ("euclid_to_goal", "nearest_to_agent", "cost_plus_euclid",
                       "info_gain", "semantic", "semantic_v3")

    def __init__(self, pf, selection="euclid_to_goal", task="pointnav",
                 step_len=STEP_LEN, max_steps=MAX_STEPS, success_radius=SUCCESS_RADIUS,
                 map_cell=MAP_CELL, half_extent=MAP_HALF_EXTENT,
                 sensor_range=SENSOR_RANGE, n_rays=N_RAYS,
                 observe_every=OBSERVE_EVERY, redecide_every=REDECIDE_EVERY,
                 frontier_reach=FRONTIER_REACH, min_frontier_cells=MIN_FRONTIER_CELLS,
                 keep_trajectory=False, semantic_scorer=None,
                 semantic_gate_m=0.50):
        if selection not in self.SELECTION_RULES:
            raise ValueError("unknown selection rule %r" % selection)
        if task not in ("pointnav", "objectnav"):
            raise ValueError("task must be pointnav|objectnav")
        self.pf = pf
        self.task = task
        self.selection = selection
        self.step_len = float(step_len)
        self.max_steps = int(max_steps)
        self.success_radius = float(success_radius)
        self.map_cell = float(map_cell)
        self.half_extent = float(half_extent)
        self.sensor_range = float(sensor_range)
        self.n_rays = int(n_rays)
        self.observe_every = int(observe_every)
        self.redecide_every = int(redecide_every)
        self.frontier_reach = float(frontier_reach)
        self.min_frontier_cells = int(min_frontier_cells)
        self.keep_trajectory = bool(keep_trajectory)
        self.semantic_scorer = semantic_scorer
        self.semantic_gate_m = float(semantic_gate_m)
        if selection in ("semantic", "semantic_v3") and semantic_scorer is None:
            raise ValueError(
                "selection='%s' 需要 semantic_scorer —— 不给就会静默退化成 FBE，"
                "那正是 D8 要消除的情形（看起来在用语义，实际只用距离）" % selection)
        # 执行体一路观测到的**非目标**物体：[(功能组, (x,z))]。
        # 由 rollout 的 semantic_sensor 累积；目标本身走 detector，不进这里。
        self.seen_objects = []

    # ---------------- 选择策略（冻结、故意贪心）----------------
    def _choose(self, cands, agent_xz, goal_xz, costs):
        """从候选 frontier 中选一个。

        * pointnav（目标坐标已知）：默认"选欧氏上最接近目标者"。
        * objectnav（**目标位置未知**）：`goal_xz=None` → 强制退化为**最近 frontier**
          （经典 FBE）。这不是偷懒——目标未知时"朝目标最近"根本算不出来；
          FBE 是无语义知识的规范基线，任何像样的语义策略都该赢它，
          它的 regret 恰好刻画"纯几何在哪里会坑你"。
        为什么故意贪心：只有会败的尺子才有诊断力（idea.md §1.5）。
        """
        ax = np.array([agent_xz[0], agent_xz[1]], dtype=float)
        gx = np.array([goal_xz[0], goal_xz[1]], dtype=float) if goal_xz is not None else None
        # 目标位置未知时，"朝目标最近"算不出来 → 退化为 FBE。
        # **但 semantic 规则例外**：它正是为"目标未知"设计的——用沿途看见的东西
        # 推断目标在哪个方向。若这里也把它退化掉，D8 就等于没做（看着在用语义、
        # 实际还是纯距离），那恰恰是 EXP-042 §26.5 判定的病根。
        if gx is not None:
            rule = self.selection
        elif self.selection in ("semantic", "semantic_v3"):
            rule = self.selection
        else:
            rule = "nearest_to_agent"
        # v3 ③ 退化检测：重规划率过高 → 回退 FBE
        # 阈值 0.50 来自 B2 标定（w4_episodes.csv: disaster median=0.58, normal p90=0.47）
        if rule == "semantic_v3" and getattr(self, "_semantic_degraded", False):
            rule = "nearest_to_agent"
        scores = []
        details = []
        for c, cost in zip(cands, costs):
            p = np.asarray(c["xz"], dtype=float)
            e_goal = float(np.linalg.norm(p - gx)) if gx is not None else float("nan")
            e_agent = float(np.linalg.norm(p - ax))
            detail = {
                "semantic_multiplier": 1.0,
                "semantic_lift": 1.0,
                "semantic_n_near": 0,
            }
            if rule == "euclid_to_goal":
                s = e_goal
            elif rule == "nearest_to_agent":
                # **以 frontier point 为准**（PI 2026-07-29）：用部分图上到该 frontier
                # 的**路径距离**，而不是直线欧氏距离。理由有二：
                #   ① 机器人真要走过去，付的是路径代价，不是直线距离——这才是 FBE 的标准表述；
                #   ② 证据包展示的就是这个量，规则与展示统一后，"看起来没遵守自己的规则"
                #      那类误导（旧实现里 12% 的决策）从根上消失。
                s = float(cost)
            elif rule == "semantic":
                # D8：FBE 的路径代价 × 语义系数。
                #   系数 < 1 ⇒ 该方向的观测（衣柜/床头柜…）提示目标就在那边 ⇒ 更容易被选中；
                #   系数 > 1 ⇒ 观测（马桶/洗手池…）说明这儿不是目标该在的功能区。
                # 语义只**重排**候选，不改变可达性——走过去仍然是部分图上的 A*。
                mult, _dbg = self.semantic_scorer.frontier_multiplier(
                    p, self.seen_objects)
                s = float(cost) * float(mult)
                detail.update({
                    "semantic_multiplier": float(mult),
                    "semantic_lift": float(_dbg.get("lift", 1.0)),
                    "semantic_n_near": int(_dbg.get("n_near", 0)),
                })
            elif rule == "semantic_v3":
                # v3（D9/D10 结案）：语义系数 + 几何门控（①）。
                #   ① penalty > semantic_gate_m 时禁止语义改写 FBE 的选择：
                #      semantic 选的 frontier 的 partial_cost 比 FBE 选的贵超过门控阈值
                #      → 语义证据不够强，不值得绕路 → 退回 FBE。
                #   ④ 齐次性已在 SemanticScorerV3.frontier_multiplier 里打掉。
                mult, _dbg = self.semantic_scorer.frontier_multiplier(
                    p, self.seen_objects)
                s = float(cost) * float(mult)
                detail.update({
                    "semantic_multiplier": float(mult),
                    "semantic_lift": float(_dbg.get("lift", 1.0)),
                    "semantic_n_near": int(_dbg.get("n_near", 0)),
                    "semantic_aggregation": str(_dbg.get("aggregation", "max")),
                })
            elif rule == "info_gain":
                # 第二档参考策略：**每米换来多少未知面积**（PONI/SemExp 的 area-potential 家族）。
                # 普查(EXP-029)点名 FBE 的机制性缺陷 = 只看距离不看信息增益：
                # 最优 frontier 通常更远(+4.0m)、更大(+167%)。这条规则把几何这层错误消掉，
                # 之后的残差才是"语义该起作用"的地方。
                s = -float(c["n_cells"]) / (1.0 + float(cost))
            else:                      # cost_plus_euclid（消融用，非冻结默认）
                s = float(cost) + e_goal
            scores.append(s)
            details.append(detail)
        j = int(np.argmin(scores))
        # v3 ① 几何门控：penalty > semantic_gate_m 时禁止语义改写 FBE 的选择
        # penalty = 被选中候选的 partial_cost_m − 全部有限候选中的 min(partial_cost_m)
        _gating_applied = False
        if rule == "semantic_v3" and len(costs) >= 2:
            fbe_j = int(np.argmin(np.asarray(costs, dtype=float)))
            if j != fbe_j:
                min_cost = float(np.min(np.asarray(costs, dtype=float)))
                chosen_cost = float(costs[j])
                penalty = chosen_cost - min_cost
                if penalty > self.semantic_gate_m:
                    j = fbe_j
                    _gating_applied = True
        # 留给决策日志：W4 的处理组必须证明"真的被处理了"，不能只看最终指标。
        # 这些量全部来自策略当时可见的信息，不含 oracle。
        self._last_choice_details = details
        self._last_fbe_index = int(np.argmin(np.asarray(costs, dtype=float)))
        self._last_gating_applied = _gating_applied   # v3 ①：门控是否介入
        return j, scores

    # ---------------- 主循环 ----------------
    def rollout(self, start, goal, detector=None, semantic_sensor=None):
        """从 start 出发。返回 grounded 执行结果（**唯一的失败真值来源**）。

        * pointnav : `goal` 是已知坐标，选择规则可用它。
        * objectnav: `goal` **只给评分器用**，执行体不得据以决策；是否"看见/找到"
          完全由 `detector(pos) -> {"found":bool, "seen_xz":(x,z)|None}` 决定。
          未看见之前 → 目标位置未知 → 选择规则退化为最近 frontier。

        返回里**没有** path_ratio —— 它需要 oracle 测地距离，属评分器职责，
        见模块末尾的 score_episode()。执行体拿不到 oracle，这是刻意的模块边界。
        """
        pos = np.asarray(start, dtype=np.float32).copy()
        goal = np.asarray(goal, dtype=np.float32)
        true_goal_xz = (float(goal[0]), float(goal[2]))
        objectnav = (self.task == "objectnav")
        if objectnav and detector is None:
            raise ValueError("objectnav 需要 detector（否则执行体会偷看目标坐标）")
        if self.selection in ("semantic", "semantic_v3") and semantic_sensor is None:
            raise ValueError(
                "selection='%s' 需要 semantic_sensor —— 没有观测通道，"
                "语义规则会退化成纯 FBE 而不报错（D8 要消除的正是这种假语义）"
                % self.selection)
        self.seen_objects = []      # 每条 episode 重置，不许跨 episode 记忆
        # v3 ③ 退化检测：重规划率过高时回退 FBE
        self._semantic_degraded = False
        self._degradation_step = None
        # 执行体**当前所知**的目标位置：pointnav 一开始就知道；objectnav 要靠看见
        goal_xz = None if objectnav else true_goal_xz
        seen_step = None

        gate = ObservationGate(self.pf, sensor_range=self.sensor_range)
        pmap = PartialMap((float(pos[0]), float(pos[2])),
                          cell=self.map_cell, half_extent=self.half_extent)

        traj = [pos.copy()]
        visited = {}                      # 粗栅格 -> 首次到访步号（回溯统计）
        decisions = []                    # E3：完整决策日志
        path_len = 0.0
        n_backtrack = 0
        n_stuck_events = 0
        n_replans = 0
        n_steps_total = 0   # 2026-08-03：独立步计数器，不依赖 keep_trajectory
        reached = False
        exhausted_frontiers = False
        stuck = False

        cur_path = []                     # 待跟随的世界折线 (x,z)
        cur_target = None                 # 当前 frontier 目标 {"xz":..,"kind":..}
        cur_seg_steps = 0
        steps_since_decision = 0
        zero_run = 0

        def mark_visit(p, t):
            key = (int(np.floor(p[0] / VISIT_CELL)), int(np.floor(p[2] / VISIT_CELL)))
            prev = visited.get(key)
            if prev is None:
                visited[key] = t
                return False
            return (t - prev) >= REVISIT_GAP

        def close_decision(outcome):
            if decisions:
                decisions[-1]["outcome"] = outcome
                decisions[-1]["n_steps"] = cur_seg_steps

        pmap.integrate_scan(gate, pos, n_rays=self.n_rays, sensor_range=self.sensor_range)
        mark_visit(pos, 0)

        def sense_goal(t):
            """objectnav：问检测器有没有看见/够到目标。返回 True 表示任务完成。"""
            nonlocal goal_xz, seen_step
            if not objectnav:
                return False
            r = detector(pos)
            if r.get("seen_xz") is not None and goal_xz is None:
                goal_xz = (float(r["seen_xz"][0]), float(r["seen_xz"][1]))
                seen_step = t
            return bool(r.get("found"))

        def sense_semantics():
            """D8：把当前位置能看见的**非目标**物体累积进 self.seen_objects。

            与 detector 一样，这是执行体的**观测**通道，受同样的量程/视线限制；
            它给的是"我看见了什么"，不是"目标在哪"——目标只走 detector。
            """
            if semantic_sensor is None:
                return
            for g, xz in (semantic_sensor(pos) or []):
                self.seen_objects.append((g, (float(xz[0]), float(xz[1]))))

        sense_semantics()
        if sense_goal(0):
            reached = True

        for t in range(self.max_steps):
            n_steps_total += 1  # 每步 +1，与 keep_trajectory 无关
            # ---- 到达判定 ----
            if reached:
                close_decision("goal_reached")
                break
            if not objectnav and float(np.hypot(goal[0] - pos[0], goal[2] - pos[2])) <= self.success_radius:
                reached = True
                close_decision("goal_reached")
                break

            need_decision = (
                not cur_path
                or cur_target is None
                or steps_since_decision >= self.redecide_every
            )
            if need_decision:
                d, pred, nid = pmap.distance_field(pmap.cell_of((pos[0], pos[2])))
                n_replans += 1
                # v3 ③ 退化检测：卡停率过高 → 回退 FBE
                # 信号从 n_replans/t 换成 n_stuck_events/t（执行卡 7 T3）：
                #   旧信号 n_replans/t > 0.55 在最坏两条 episode 上未触发
                #   （00878: 138/400=0.345, 00680: 125/400=0.313，均远低于 0.55）。
                #   T2 定向重跑确认：卡停集中在单一点（EXP-041 补图循环），
                #   低重规划率 + 高空转率 → 需要换信号。
                #   新信号 τ=0.02/t_min=40：n_stuck_events/t > 0.02，
                #   标定：触发率 ~1-2%（target 1-3%），stuck>10 召回 100%，
                #   00878 触发于 ~t=168，00680 触发于 ~t=193（均远早于 budget 耗尽）。
                if (self.selection == "semantic_v3" and not self._semantic_degraded
                        and t >= 40
                        and n_stuck_events / max(t, 1) > 0.02):
                    self._semantic_degraded = True
                    self._degradation_step = t
                if d is None:
                    # 部分图上自身都不在已知自由区（罕见）：重扫一次再试
                    pmap.integrate_scan(gate, pos, n_rays=self.n_rays,
                                        sensor_range=self.sensor_range)
                    d, pred, nid = pmap.distance_field(pmap.cell_of((pos[0], pos[2])))
                if d is None:
                    stuck = True
                    close_decision("planner_no_source")
                    break

                # ① 目标已进入已知自由区且可达 → 直接奔目标（真实栈的行为）
                #    objectnav 下 goal_xz 在"看见"之前是 None → 直接跳过本分支
                gcell = pmap.cell_of(goal_xz) if goal_xz is not None else None
                goal_known = (gcell is not None and pmap.inside(*gcell) and nid[gcell] >= 0
                              and np.isfinite(d[int(nid[gcell])]))
                if goal_known:
                    newpath = pmap.path_to(d, pred, nid, gcell)
                    if len(newpath) >= 1:
                        if cur_target is not None and cur_target.get("kind") != "goal":
                            close_decision("switched_to_goal")
                        cur_path = newpath
                        cur_target = {"xz": goal_xz, "kind": "goal"}
                        decisions.append({"step": t, "kind": "goal",
                                          "agent_xz": [float(pos[0]), float(pos[2])],
                                          "n_candidates": 0, "outcome": "running",
                                          "n_steps": 0})
                        cur_seg_steps = 0
                        steps_since_decision = 0
                    else:
                        goal_known = False

                # ② 否则：提取 frontier → 贪心选择
                if not goal_known:
                    cands = pmap.frontiers(min_cells=self.min_frontier_cells)
                    keep, costs = [], []
                    for c in cands:
                        j = nid[c["cell"]]
                        if j < 0 or not np.isfinite(d[int(j)]):
                            continue          # 在部分图上还够不着 → 不是可选项
                        keep.append(c)
                        costs.append(float(d[int(j)]))
                    if not keep:
                        exhausted_frontiers = True
                        close_decision("no_frontier_left")
                        break

                    k, scores = self._choose(keep, (pos[0], pos[2]), goal_xz, costs)
                    chosen = keep[k]
                    choice_details = getattr(
                        self, "_last_choice_details",
                        [{"semantic_multiplier": 1.0, "semantic_lift": 1.0,
                          "semantic_n_near": 0} for _ in keep])
                    fbe_k = int(getattr(
                        self, "_last_fbe_index",
                        np.argmin(np.asarray(costs, dtype=float))))
                    nontrivial = sum(
                        abs(float(x.get("semantic_multiplier", 1.0)) - 1.0) > 1e-9
                        for x in choice_details)
                    switched = (cur_target is not None
                                and float(np.linalg.norm(np.asarray(chosen["xz"])
                                                         - np.asarray(cur_target["xz"])))
                                > self.frontier_reach)
                    if switched:
                        close_decision("abandoned")     # ← wasted_steps 的来源
                    newpath = pmap.path_to(d, pred, nid, chosen["cell"])
                    if len(newpath) < 1:
                        exhausted_frontiers = True
                        close_decision("unreachable_frontier")
                        break
                    cur_path = newpath
                    cur_target = {"xz": (float(chosen["xz"][0]), float(chosen["xz"][1])),
                                  "kind": "frontier"}
                    decisions.append({
                        "step": t, "kind": "frontier",
                        "agent_xz": [float(pos[0]), float(pos[2])],
                        "agent_y": float(pos[1]),
                        "n_candidates": len(keep),
                        "chosen_xz": [float(chosen["xz"][0]), float(chosen["xz"][1])],
                        "chosen_score": float(scores[k]),
                        "chosen_partial_cost_m": float(costs[k]),
                        "semantic_nontrivial_candidates": int(nontrivial),
                        "semantic_changed_vs_fbe": bool(k != fbe_k),
                        # v3 ①：几何门控是否在这次决策中介入
                        "semantic_gating_applied": bool(
                            getattr(self, "_last_gating_applied", False)),
                        "n_seen_semantic_objects": int(len(set(self.seen_objects))),
                        # objectnav 未看见目标时，"到目标的欧氏距离"对执行体不存在
                        "chosen_euclid_to_goal_m": (
                            float(np.linalg.norm(np.asarray(chosen["xz"])
                                                 - np.asarray(goal_xz)))
                            if goal_xz is not None else float("nan")),
                        "goal_known_to_agent": bool(goal_xz is not None),
                        # 候选集全量落盘：C1 诊断"为什么选错"的原料
                        "candidates": [
                            {"xz": [float(c["xz"][0]), float(c["xz"][1])],
                             "euclid_to_goal_m": (float(np.linalg.norm(
                                 np.asarray(c["xz"]) - np.asarray(goal_xz)))
                                 if goal_xz is not None else float("nan")),
                             "partial_cost_m": float(cst),
                             "score": float(s), "n_cells": int(c["n_cells"]),
                             "semantic_multiplier": float(
                                 det.get("semantic_multiplier", 1.0)),
                             "semantic_lift": float(det.get("semantic_lift", 1.0)),
                             "semantic_n_near": int(det.get("semantic_n_near", 0))}
                            for c, cst, s, det in zip(
                                keep, costs, scores, choice_details)],
                        "rule": self.selection,
                        "outcome": "running", "n_steps": 0,
                    })
                    cur_seg_steps = 0
                    steps_since_decision = 0

            # ---- 沿路径走一步 ----
            cur_path = self._trim_path(cur_path, pos)
            wp = self._next_waypoint(cur_path, pos, pmap=pmap)
            if wp is None:
                cur_path = []
                cur_target = None
                continue
            v = np.array([wp[0] - pos[0], 0.0, wp[1] - pos[2]], dtype=float)
            dn = float(np.linalg.norm(v))
            if dn < 1e-6:
                cur_path = cur_path[1:]
                continue
            target = pos + (v / dn * min(self.step_len, dn)).astype(np.float32)
            gate.set_pose(pos)
            newpos = gate.try_step(pos, target)

            moved = float(np.hypot(newpos[0] - pos[0], newpos[2] - pos[2]))
            path_len += moved
            pos = np.asarray(newpos, dtype=np.float32)
            if self.keep_trajectory:
                traj.append(pos.copy())
            cur_seg_steps += 1
            steps_since_decision += 1

            if mark_visit(pos, t):
                n_backtrack += 1

            # ---- 局部卡住：不是失败，是地图错了 → 标记障碍并重规划 ----
            if moved < STUCK_DISP:
                zero_run += 1
                if zero_run >= STUCK_WINDOW:
                    n_stuck_events += 1
                    zero_run = 0
                    # 把**整段走不通的位移**都记为碰撞证据，而不是只记终点那一格。
                    # 只标终点会漏掉真正卡住的那一格：门框横跨的格紧挨着本体（~0.05m），
                    # 而 target 在 0.25m 外，是另一格 —— 实测标错格导致 130 次卡停里
                    # 地图一格都没改对，规划器每次都重新撞同一堵墙。
                    own = pmap.cell_of((float(pos[0]), float(pos[2])))
                    seg = float(np.hypot(target[0] - pos[0], target[2] - pos[2]))
                    for s in np.arange(pmap.cell * 0.5, seg + 1e-9, pmap.cell * 0.5):
                        f = s / max(seg, 1e-9)
                        bc = pmap.cell_of((float(pos[0] + (target[0] - pos[0]) * f),
                                           float(pos[2] + (target[2] - pos[2]) * f)))
                        if bc != own:
                            pmap.set(bc[0], bc[1], BLOCKED, sticky=True)
                    pmap.integrate_scan(gate, pos, n_rays=self.n_rays,
                                        sensor_range=self.sensor_range)
                    cur_path = []
                    continue
            else:
                zero_run = 0

            # ---- 周期性观测 ----
            if (t + 1) % self.observe_every == 0:
                before = pmap.version
                pmap.integrate_scan(gate, pos, n_rays=self.n_rays,
                                    sensor_range=self.sensor_range)
                sense_semantics()          # D8：与占据图同频累积语义观测
                if sense_goal(t):
                    reached = True
                    continue
                if pmap.version != before and cur_path:
                    # 地图变了：若下一段路点已被证伪，则重规划
                    nxt = cur_path[min(3, len(cur_path) - 1)]
                    if pmap.get(*pmap.cell_of(nxt)) != FREE:
                        cur_path = []

            # ---- 到达当前 frontier ----
            if cur_target is not None and cur_target["kind"] == "frontier":
                if float(np.linalg.norm(np.asarray([pos[0], pos[2]])
                                        - np.asarray(cur_target["xz"]))) <= self.frontier_reach:
                    close_decision("arrived")
                    pmap.integrate_scan(gate, pos, n_rays=self.n_rays,
                                        sensor_range=self.sensor_range)
                    cur_path = []
                    cur_target = None
        else:
            close_decision("budget_exhausted")

        budget_exhausted = (not reached) and (not exhausted_frontiers) and (not stuck)

        n_steps = n_steps_total  # 2026-08-03：统一口径，不依赖 keep_trajectory

        wasted = sum(dd.get("n_steps", 0) for dd in decisions
                     if dd.get("outcome") == "abandoned")
        n_frontier_decisions = sum(1 for dd in decisions if dd["kind"] == "frontier")

        d0 = float(np.hypot(np.asarray(start)[0] - goal[0], np.asarray(start)[2] - goal[2]))
        dT = float(np.hypot(pos[0] - goal[0], pos[2] - goal[2]))

        out = {
            # --- 终局 ---
            "reached": bool(reached),
            "budget_exhausted": bool(budget_exhausted),
            "exhausted_frontiers": bool(exhausted_frontiers),
            "stuck": bool(stuck),
            # 兼容旧字段：卡停在 v7 里只是**执行体健康度 sanity 检查**，
            # 非零即 bug，不再是 π 的失败指标（idea.md §4.1）
            "stalled": bool(stuck),
            # --- 连续失败信号（v7 主指标）---
            "path_len": float(path_len),
            "n_steps": int(n_steps),
            "backtrack_steps": int(n_backtrack),
            "backtrack_rate": float(n_backtrack) / max(int(n_steps), 1),
            "wasted_steps": int(wasted),
            "wasted_rate": float(wasted) / max(int(n_steps), 1),
            "missed_detections": None,     # 需渲染基座，Stage B 再接（occlusion 旋钮）
            # --- 决策侧（E3，C1 诊断的原料）---
            "task": self.task,
            "goal_seen_step": seen_step,
            "goal_ever_seen": bool(seen_step is not None) if objectnav else True,
            "n_frontier_decisions": int(n_frontier_decisions),
            "n_replans": int(n_replans),
            "n_stuck_events": int(n_stuck_events),
            # v3 telemetry
            "semantic_degraded": bool(self._semantic_degraded),
            "degradation_step": self._degradation_step,
            "decisions": decisions,
            # --- 记账 ---
            "euclid_d0": d0,
            "euclid_dT": dT,
            "progress_ratio": float((d0 - dT) / d0) if d0 > 1e-6 else 0.0,
            "map": pmap.stats(),
            "n_world_queries": int(gate.n_queries),
            "n_step_queries": int(gate.n_steps_queried),
            "start": [float(x) for x in np.asarray(start)],
            "goal": [float(x) for x in goal],
            "end": [float(x) for x in pos],
        }
        if self.keep_trajectory:
            out["trajectory"] = np.asarray(traj, dtype=float).tolist()
        return out

    @staticmethod
    def _trim_path(path, pos, lookahead=3):
        """丢弃已走过的路点：取离当前位置最近的路点，其后才是"前方"。

        ⚠ 没有这一步会导致「原地爬行」——每步都瞄准同一个固定路点，
        到了之后位移趋于 0，预算被耗在原地（首版自测里 decoy 就是这样超预算的）。
        """
        if len(path) <= 1:
            return path
        p = np.asarray([pos[0], pos[2]], dtype=float)
        arr = np.asarray(path, dtype=float)
        j = int(np.argmin(np.linalg.norm(arr - p, axis=1)))
        return path[j:]

    @staticmethod
    def _next_waypoint(path, pos, pmap=None, lookahead=3):
        """取路径上略微前瞻的点，避免逐格抖动。

        ⚠ 前瞻必须**逐段做可见性检查**（2026-07-29 EXP-041）：
        规划出来的路点串是沿图的边走的（正确地绕过门框），但把第 3 个路点当成
        直线目标就等于抄近道 —— 在门口那一步恰好**横切过门框的墙**。本体于是
        每步都撞墙、位移 ~0.01m、卡停重规划、再撞同一处，130 次卡停净位移为 0。
        只在直线全程落在**已知自由**格上时才允许前瞻，否则退回相邻路点。
        """
        if not path:
            return None
        n = len(path)
        if n == 1:
            return path[0]
        k = 1
        if pmap is not None:
            p2 = (float(pos[0]), float(pos[2]))
            for kk in range(2, min(int(lookahead), n - 1) + 1):
                if pmap.segment_free(p2, path[kk]):
                    k = kk
                else:
                    break
        else:
            k = min(int(lookahead), n - 1)
        return path[k]

    def describe(self):
        return {
            "name": self.name, "version": self.version,
            "task": self.task, "selection_rule": self.selection,
            "plans_on_partial_map": self.plans_on_partial_map,
            "uses_global_planner_on_full_map": self.uses_global_planner_on_full_map,
            "exposes_frontier_choice": self.exposes_frontier_choice,
            "step_len": self.step_len, "max_steps": self.max_steps,
            "success_radius": self.success_radius,
            "map_cell": self.map_cell, "half_extent": self.half_extent,
            "sensor_range": self.sensor_range, "n_rays": self.n_rays,
            "observe_every": self.observe_every, "redecide_every": self.redecide_every,
            "frontier_reach": self.frontier_reach,
            "min_frontier_cells": self.min_frontier_cells,
        }


# ===========================================================================
# 评分器（**与执行体物理隔开**：只有这里能碰 oracle 测地距离）
# ===========================================================================
def decision_regrets(res, pf, goal_xyz, max_candidates=64, fast_geodesic=False):
    """**每次 frontier 决策的 oracle regret**（D6 的核心度量）。

        cost(f_i) = geodesic(agent → f_i) + geodesic(f_i → goal)     ← 全图 oracle
        regret    = cost(选中的 f) − min_i cost(f_i)

    为什么这是对的度量（对比 episode 级 path_ratio）：
      * 同一决策点、同一候选集**内部**比较 → **天然约掉"这栋房子有多大"**。
        a2 里 `n_steps` 的 AUC 0.838 却 ρ(测地)=+0.95，就是被房子尺度带的；
        决策级 regret 没有这个病。
      * 单位是"这一次选择亏了多少米"，可直接聚合、可归因到具体候选。

    ⚠ 这是**评分器**：全程用全图 oracle，执行体接触不到。
    """
    goal = np.asarray(goal_xyz, dtype=np.float32)
    out = []
    for d in res.get("decisions", []):
        if d.get("kind") != "frontier":
            continue
        cands = d.get("candidates") or []
        if len(cands) < 2:
            continue                      # 只有一个候选 = 没得选，不是决策
        y = float(d.get("agent_y", goal[1]))
        agent3 = pf.snap_point(np.array([d["agent_xz"][0], y, d["agent_xz"][1]],
                                        dtype=np.float32))
        rows, costs = [], []
        n_true = len(cands)                      # **真实**候选数（截断前）
        for c in cands[:max_candidates]:
            p3 = pf.snap_point(np.array([c["xz"][0], y, c["xz"][1]], dtype=np.float32))
            if fast_geodesic:
                # 无向图（_build_csr 显式对称化）⇒ d(f,goal)≡d(goal,f)；
                # 把源换成 goal ⇒ 整条 episode 只需 1 次 Dijkstra。折线本就被丢弃。
                d1, _ = pf.geodesic(agent3, p3, want_path=False)
                d2, _ = pf.geodesic(goal, p3, want_path=False)
            else:
                d1, _ = pf.geodesic(agent3, p3)
                d2, _ = pf.geodesic(p3, goal)
            cost = float(d1 + d2)
            costs.append(cost)
            rows.append({"xz": c["xz"], "oracle_cost_m": cost,
                         "euclid_to_goal_m": c.get("euclid_to_goal_m"),
                         "partial_cost_m": c.get("partial_cost_m"),
                         "selection_score": c.get("score"),
                         "semantic_multiplier": c.get("semantic_multiplier", 1.0),
                         "semantic_lift": c.get("semantic_lift", 1.0),
                         "semantic_n_near": c.get("semantic_n_near", 0),
                         "euclid_to_agent_m": float(np.linalg.norm(
                             np.asarray(c["xz"], dtype=float)
                             - np.asarray(d["agent_xz"], dtype=float))),
                         "n_cells": c.get("n_cells")})
        finite = [c for c in costs if np.isfinite(c)]
        if len(finite) < 2:
            continue
        chosen_xz = np.asarray(d["chosen_xz"], dtype=float)
        j = int(np.argmin([float(np.linalg.norm(np.asarray(c["xz"]) - chosen_xz))
                           for c in rows]))
        best = float(np.min(finite))
        chosen_cost = costs[j]
        if not np.isfinite(chosen_cost):
            continue
        out.append({
            "step": d.get("step"),
            "agent_xz": d.get("agent_xz"),
            "n_candidates": int(n_true),
            "n_candidates_recorded": len(rows),
            "chosen_index": j,
            "chosen_cost_m": chosen_cost,
            "best_cost_m": best,
            "regret_m": float(chosen_cost - best),
            "regret_ratio": float(chosen_cost / best) if best > 1e-6 else float("nan"),
            # **尺度无关**的决策质量：这次选择放弃了"当时可得区间"的多大比例。
            # 0 = 选到最优，1 = 选到最差。
            # 为什么必须有它（2026-07-29 实测）：`regret_m` 以米计，与决策的局部尺度
            # 机械耦合——Spearman(chosen_path_distance_m, regret_m)=+0.235。于是任何
            # 含"距离 < X"的签名都会自动选到低 regret，AUC 机械地掉到 0.5 以下
            # （首两轮 6 条机制全部如此）。regret_fraction 没有这个耦合。
            "regret_fraction": (float((chosen_cost - best) / (np.max(finite) - best))
                                if (np.max(finite) - best) > 1e-6 else 0.0),
            "was_optimal": bool(abs(chosen_cost - best) < 1e-6),
            "spread_m": float(np.max(finite) - best),   # 这次选择"最多能亏多少"
            "candidates": rows,
            "rule": d.get("rule"),
            "outcome": d.get("outcome"),
            # W4 处理强度审计：语义臂是否真的重排了候选。
            "semantic_nontrivial_candidates": int(
                d.get("semantic_nontrivial_candidates", 0)),
            "semantic_changed_vs_fbe": bool(
                d.get("semantic_changed_vs_fbe", False)),
            "semantic_gating_applied": bool(
                d.get("semantic_gating_applied", False)),
            "n_seen_semantic_objects": int(
                d.get("n_seen_semantic_objects", 0)),
        })
    return out


def summarize_regrets(dr):
    """把一条 episode 的决策 regret 汇总成可统计的标量。"""
    if not dr:
        return {"n_decisions": 0, "total_regret_m": 0.0, "mean_regret_m": float("nan"),
                "max_regret_m": float("nan"), "frac_suboptimal": float("nan"),
                "mean_spread_m": float("nan"), "n_consequential": 0,
                "n_semantic_decisions": 0, "n_semantic_candidates": 0,
                "n_semantic_nontrivial_candidates": 0,
                "n_semantic_nontrivial_decisions": 0,
                "n_semantic_changed_decisions": 0,
                "n_semantic_gated_decisions": 0,      # v3 ①
                "semantic_gating_applied_rate": float("nan"),   # v3 ①
                "semantic_nontrivial_candidate_rate": float("nan"),
                "semantic_nontrivial_decision_rate": float("nan"),
                "semantic_changed_decision_rate": float("nan")}
    r = np.array([x["regret_m"] for x in dr], dtype=float)
    sp = np.array([x["spread_m"] for x in dr], dtype=float)
    # "有分量的决策" = 候选之间真的有差别（否则选谁都一样，不该计入分母）
    cons = sp >= 1.0
    sem = [x for x in dr if x.get("rule") in ("semantic", "semantic_v3")]
    n_sem_cand = sum(int(x.get("n_candidates_recorded", 0)) for x in sem)
    n_sem_nontriv_cand = sum(
        sum(abs(float(c.get("semantic_multiplier", 1.0)) - 1.0) > 1e-9
            for c in x.get("candidates", []))
        for x in sem)
    n_sem_nontriv_dec = sum(
        int(x.get("semantic_nontrivial_candidates", 0)) > 0 for x in sem)
    n_sem_changed = sum(
        bool(x.get("semantic_changed_vs_fbe", False)) for x in sem)
    n_sem_gated = sum(                                  # v3 ①
        bool(x.get("semantic_gating_applied", False)) for x in sem)
    return {
        "n_decisions": len(dr),
        "n_consequential": int(cons.sum()),
        "total_regret_m": float(np.nansum(r)),
        "mean_regret_m": float(np.nanmean(r)),
        "max_regret_m": float(np.nanmax(r)),
        "frac_suboptimal": float(np.mean(r > 1e-6)),
        "frac_suboptimal_consequential": (float(np.mean(r[cons] > 1e-6))
                                          if cons.any() else float("nan")),
        "mean_spread_m": float(np.nanmean(sp)),
        "n_semantic_decisions": int(len(sem)),
        "n_semantic_candidates": int(n_sem_cand),
        "n_semantic_nontrivial_candidates": int(n_sem_nontriv_cand),
        "n_semantic_nontrivial_decisions": int(n_sem_nontriv_dec),
        "n_semantic_changed_decisions": int(n_sem_changed),
        "n_semantic_gated_decisions": int(n_sem_gated),    # v3 ①
        "semantic_nontrivial_candidate_rate": (
            float(n_sem_nontriv_cand) / n_sem_cand if n_sem_cand else float("nan")),
        "semantic_nontrivial_decision_rate": (
            float(n_sem_nontriv_dec) / len(sem) if sem else float("nan")),
        "semantic_changed_decision_rate": (
            float(n_sem_changed) / len(sem) if sem else float("nan")),
        "semantic_gating_applied_rate": (                  # v3 ①
            float(n_sem_gated) / len(sem) if sem else float("nan")),
    }


def score_episode(res, geodesic_d0):
    """把一条 rollout 结果 + oracle 测地最短路 → v7 主指标。

    ⚠ 这是**评分器**，不是执行体的一部分。geodesic_d0 由调用方用全局 pathfinder
    算出（构造样本时本来就要算），执行体全程接触不到它。
    """
    g = float(geodesic_d0)
    out = dict(res)
    out["geodesic_d0"] = g
    out["path_ratio"] = (float(res["path_len"]) / g) if g > 1e-6 else float("nan")
    # SPL 的单条 episode 版本（成功才计）
    out["spl"] = (g / max(float(res["path_len"]), g)) if res["reached"] and g > 1e-6 else 0.0
    # SoftSPL：未成功也给部分分（按剩余距离折算进度）
    d0 = float(res.get("euclid_d0", 0.0))
    dT = float(res.get("euclid_dT", 0.0))
    prog = (d0 - dT) / d0 if d0 > 1e-6 else 0.0
    out["soft_spl"] = max(0.0, prog) * (g / max(float(res["path_len"]), g)) if g > 1e-6 else 0.0
    return out


# ===========================================================================
# 契约断言
# ===========================================================================
def assert_executor_contract(body, strict_source_scan=True):
    """E1/E2/E3 三条硬断言 + rollout 源码扫描。任何不合格执行体不得进入 B 段。"""
    if getattr(body, "plans_on_partial_map", False) is not True:
        raise AssertionError(
            "E1 VIOLATION: 执行体不会规划。不会规划的执行体测的是「会不会撞墙」——"
            "低层避障是已解决问题（A*/FMM），EXP-023 已判定卡停 100% 是执行体的产物。")
    if getattr(body, "uses_global_planner_on_full_map", True) is not False:
        raise AssertionError(
            "E2 VIOLATION: 执行体对**完整地图**规划 = 全知 oracle，"
            "「失败」退化成「目标不可达」的同义反复（首版 Stage A 的错误，AUDIT §3）。")
    if getattr(body, "exposes_frontier_choice", False) is not True:
        raise AssertionError(
            "E3 VIOLATION: 执行体不暴露 frontier 决策，失败无法归因到「选错了哪个 frontier」。")

    if strict_source_scan:
        try:
            src = inspect.getsource(type(body).rollout)
        except (OSError, TypeError):
            src = ""
        for tok in ("find_path", "ShortestPath", ".geodesic("):
            if tok in src:
                raise AssertionError(
                    "E2 VIOLATION（源码扫描）: rollout() 里出现全局规划调用 `%s`。" % tok)
    return True


def assert_observation_limited(body):
    """兼容旧调用点；语义已升级为完整的三条契约。

    ⚠ 旧名字容易被误读成"参考体不许规划"——那正是重写版 BlindGreedyBody 的错误。
    受限的是**观测**，不是**能力**。
    """
    return assert_executor_contract(body)


# ===========================================================================
# 已作废：BlindGreedyBody（仅保留供溯源与对照实验，**不得用于 B 段**）
# ===========================================================================
class BlindGreedyBody(object):
    """⛔ 作废（PI 2026-07-28 / D5）。朝目标直着走、撞墙贴墙滑、连续挪不动=卡停。

    EXP-023：同 570 对起止点，本体卡停 69%/到达 26%，FrontierBody 类的会规划执行体
    卡停 0%/到达 74%（8/8 场景）→ 它测的是稻草人策略的无能，不是世界的性质。

    保留原因**仅有两个**：① 溯源；② 作为「不会规划」的对照臂复现 EXP-023。
    `assert_executor_contract()` 会拒绝它（E1 不满足），因此它进不了 B 段。
    """

    name = "blind_greedy_slide__DEPRECATED"
    version = 1
    uses_global_planner = False
    uses_global_planner_on_full_map = False
    plans_on_partial_map = False          # ← E1 不满足，会被契约断言拒绝
    exposes_frontier_choice = False       # ← E3 不满足

    def __init__(self, pf, step_len=0.25, stall_window=4, stall_net_disp=0.10,
                 max_steps=60, success_radius=0.4):
        self.pf = pf
        self.step_len = float(step_len)
        self.stall_window = int(stall_window)
        self.stall_net_disp = float(stall_net_disp)
        self.max_steps = int(max_steps)
        self.success_radius = float(success_radius)

    def rollout(self, start, goal):
        pos = np.asarray(start, dtype=np.float32).copy()
        goal = np.asarray(goal, dtype=np.float32)
        traj = [pos.copy()]
        stalled = reached = False
        stall_at = None
        for t in range(self.max_steps):
            v = goal - pos
            v[1] = 0.0
            d = float(np.linalg.norm(v))
            if d <= self.success_radius:
                reached = True
                break
            target = pos + v / d * self.step_len
            pos = np.asarray(self.pf.try_step(pos, target), dtype=np.float32)
            traj.append(pos.copy())
            if len(traj) > self.stall_window:
                net = float(np.linalg.norm(traj[-1][[0, 2]] - traj[-1 - self.stall_window][[0, 2]]))
                if net < self.stall_net_disp:
                    stalled, stall_at = True, t
                    break
        traj = np.asarray(traj, dtype=float)
        d0 = float(np.linalg.norm(np.asarray(start)[[0, 2]] - goal[[0, 2]]))
        dT = float(np.linalg.norm(traj[-1][[0, 2]] - goal[[0, 2]]))
        path_len = float(np.linalg.norm(np.diff(traj[:, [0, 2]], axis=0), axis=1).sum()) if len(traj) > 1 else 0.0
        return {"stalled": bool(stalled), "reached": bool(reached),
                "n_steps": int(len(traj) - 1), "stall_step": stall_at,
                "euclid_d0": d0, "euclid_dT": dT,
                "progress_ratio": float((d0 - dT) / d0) if d0 > 1e-6 else 0.0,
                "path_len": path_len,
                "start": [float(x) for x in np.asarray(start)],
                "goal": [float(x) for x in goal],
                "end": [float(x) for x in traj[-1]]}

    def describe(self):
        return {"name": self.name, "version": self.version, "DEPRECATED": True,
                "reason": "EXP-023: 卡停 100% 是本执行体的产物，非世界性质"}
