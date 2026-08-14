# phase1_floorplans/generators.py — NavForge Phase 1 · 参数化户型生成器(Route B)
#
# 每个旋钮一个 plan(factory_seed, level) -> Infinigen PredefinedFloorPlanSolver 的 floor_plan dict:
#   {"rooms": {name: {"shape": shapely.Polygon}}, "doors": {...LineString}, "opens": {...LineString}}
#
# 核心原则(见 PHASE1_WORKFLOW.md §5·T3):
#   * 拓扑由代码控制流*保证*（口袋房必只 1 门、枢纽必接 N 门、shortcut 必成环…）；
#   * 几何由 factory_seed 随机（房间尺寸/位置抖动），保证同旋钮出「结构相同、长相不同」的多样本；
#   * 房间 key 必须是 <合法语义>_<层>/<编号>（room/base.py:116 -> Semantics(name.split("_")[0])），
#     合法前缀: kitchen bedroom living-room closet hallway bathroom garage balcony dining-room utility staircase-room
#
# gin 用法（每档一个可调用对象，供 Solver.floor_plan="tools.phase1_floorplans.generators.deadend_mid"）：
#   deadend_low/mid/high, hub_low/mid/high, narrow_low/mid/high, shortcut_low/mid/high, occlusion_low/mid/high
#
from functools import partial
import numpy as np
import shapely
from shapely import Polygon, LineString, box

LEVELS = ("low", "mid", "high")
# 与结构裁判 phase1_structure_qc.py 对齐的物理量（判据在 cm，本文件在 m）
AGENT_RADIUS_M = 0.17
NARROW_BAND_M = (2 * AGENT_RADIUS_M, 2 * AGENT_RADIUS_M + 0.15)  # [0.34, 0.49] m 门净宽带


def _rng(seed):
    return np.random.default_rng(int(seed) if seed is not None else 0)


class _Namer:
    """合法房间 key 分配器：`<语义>_0/<该类型的0基序号>`（单层→level 恒为 0）。
       ⚠ level 槽必须是 0：`room/base.py::room_level` 从名字第 1 段解析 story,非 0 会被
       PredefinedFloorPlanSolver 当成上层楼 -> 跨层 solidify -> KeyError（T3a 实测踩过）。"""
    def __init__(self):
        self._c = {}

    def __call__(self, prefix):
        n = self._c.get(prefix, 0)
        self._c[prefix] = n + 1
        return f"{prefix}_0/{n}"


def _jit(rng, lo, hi):
    return float(rng.uniform(lo, hi))


# ------------------------------------------------------------------ dead_end
def _deadend(factory_seed, level="mid"):
    """主厅 + K 个『只有一扇门』的口袋房。level 控制口袋数 K。
       拓扑保证：每个口袋房恰好 1 条 door，且不与其它口袋相连 -> 度=1 叶子。"""
    rng = _rng(factory_seed); nm = _Namer()
    K = {"low": 1, "mid": 2, "high": 3}[level]
    W = _jit(rng, 6.0, 8.0); H = _jit(rng, 4.5, 6.0)
    rooms = {nm("living-room"): {"shape": box(0, 0, W, H)}}   # 主厅
    doors = {}
    # 口袋房挂在主厅右侧墙(x=W)不同高度，各自一扇门
    slots = np.linspace(0.6, H - 1.8, K)
    for i, y0 in enumerate(slots):
        pw = _jit(rng, 2.0, 3.0); ph = _jit(rng, 1.4, 1.8)
        y0 = float(np.clip(y0 + _jit(rng, -0.2, 0.2), 0.3, H - ph - 0.3))
        name = nm("closet" if i % 2 == 0 else "bedroom")
        rooms[name] = {"shape": box(W, y0, W + pw, y0 + ph)}
        # 门开在共享墙 x=W 上，落在两房重叠的 y 区间内（净宽 0.8-1.0m，正常门）
        dw = _jit(rng, 0.8, 1.0); dc = y0 + ph / 2
        doors[f"door_de_{i+1}"] = {"shape": LineString([(W, dc - dw / 2), (W, dc + dw / 2)])}
    return {"rooms": rooms, "doors": doors, "opens": {}}


# ------------------------------------------------------------------ hub
def _hub(factory_seed, level="mid"):
    """中心厅 + N 个外围房，每个*紧贴中心墙*并用 1 门接中心 -> 中心度=N。level 控制 N(4/5/6)。
       拓扑保证：外围房贴着中心墙（共享墙段），门开在共享段上 -> 真连通、solidifier 不会丢。"""
    rng = _rng(factory_seed); nm = _Namer()
    N = {"low": 4, "mid": 5, "high": 6}[level]
    cs = _jit(rng, 3.5, 4.5)                      # 中心厅边长
    center = box(0, 0, cs, cs)
    rooms = {nm("living-room"): {"shape": center}}
    doors = {}
    # 4 面墙：bottom(y=0,外向-y)/top(y=cs,+y)/left(x=0,-x)/right(x=cs,+x)
    walls = ["bottom", "top", "left", "right"]
    # 把 N 个房间轮流分到 4 面墙
    assign = {w: [] for w in walls}
    for i in range(N):
        assign[walls[i % 4]].append(i)
    for w, idxs in assign.items():
        k = len(idxs)
        if k == 0:
            continue
        # 沿该墙把 k 个房间等分排布（留 10% 边距）
        span_lo, span_hi = 0.12 * cs, 0.88 * cs
        centers = np.linspace(span_lo, span_hi, k) if k > 1 else [cs / 2]
        seg = (span_hi - span_lo) / max(k, 1)
        for j, i in enumerate(idxs):
            depth = _jit(rng, 2.2, 3.0)                       # 外围房进深
            half = min(_jit(rng, 0.9, 1.3), seg / 2 * 0.9)    # 沿墙半宽（不超相邻间距）
            c = float(centers[j])
            dw = min(_jit(rng, 0.8, 1.0), 2 * half * 0.8)     # 门净宽
            name = nm("bedroom")
            if w == "bottom":
                rooms[name] = {"shape": box(c - half, -depth, c + half, 0)}
                doors[f"door_hub_{i+1}"] = {"shape": LineString([(c - dw / 2, 0), (c + dw / 2, 0)])}
            elif w == "top":
                rooms[name] = {"shape": box(c - half, cs, c + half, cs + depth)}
                doors[f"door_hub_{i+1}"] = {"shape": LineString([(c - dw / 2, cs), (c + dw / 2, cs)])}
            elif w == "left":
                rooms[name] = {"shape": box(-depth, c - half, 0, c + half)}
                doors[f"door_hub_{i+1}"] = {"shape": LineString([(0, c - dw / 2), (0, c + dw / 2)])}
            else:  # right
                rooms[name] = {"shape": box(cs, c - half, cs + depth, c + half)}
                doors[f"door_hub_{i+1}"] = {"shape": LineString([(cs, c - dw / 2), (cs, c + dw / 2)])}
    return {"rooms": rooms, "doors": doors, "opens": {}}


# ------------------------------------------------------------------ narrow
def _narrow(factory_seed, level="mid"):
    """两房 + 一扇门，门净宽落在 narrow band [0.34,0.49]m（刚够单体通过）。
       level 控制 band 内偏紧/中/松。拓扑保证：恰好 2 房 1 门。"""
    rng = _rng(factory_seed); nm = _Namer()
    lo, hi = NARROW_BAND_M
    frac = {"low": 0.12, "mid": 0.5, "high": 0.88}[level]   # low=偏紧
    dw = float(lo + frac * (hi - lo)) + _jit(rng, -0.01, 0.01)
    dw = float(np.clip(dw, lo, hi))
    W1 = _jit(rng, 3.0, 4.0); H = _jit(rng, 3.0, 4.0); W2 = _jit(rng, 3.0, 4.0)
    a = box(0, 0, W1, H)
    b = box(W1, 0, W1 + W2, H)                    # 共享墙 x=W1
    dc = _jit(rng, H * 0.4, H * 0.6)              # 门中心高度
    rooms = {nm("living-room"): {"shape": a}, nm("bedroom"): {"shape": b}}
    doors = {"door_narrow": {"shape": LineString([(W1, dc - dw / 2), (W1, dc + dw / 2)])}}
    return {"rooms": rooms, "doors": doors, "opens": {}}


# ------------------------------------------------------------------ shortcut
def _shortcut(factory_seed, level="mid"):
    """两房 A/B 相邻(直连 open=近路) + 一条长走廊 hallway 绕连(远路) -> 成环。
       level 控制目标 detour 比(1.8/2.5/3.5×)：靠调走廊下探深度 d。"""
    rng = _rng(factory_seed); nm = _Namer()
    d = {"low": 2.0, "mid": 4.5, "high": 8.0}[level] + _jit(rng, -0.3, 0.3)
    s = _jit(rng, 2.8, 3.4)                       # 房间边长
    a = box(0, 0, s, s)                           # A
    b = box(s, 0, 2 * s, s)                       # B，共享墙 x=s
    hall = box(0, -d - 1.0, 2 * s, -d)            # 走廊在下方，横跨 A、B 底部外侧
    # 两条竖廊把 A、B 接到下方横廊 -> A-lc-hall-rc-B 远路
    lc = box(0, -d, s, 0)                          # A 下方竖廊
    rc = box(s, -d, 2 * s, 0)                      # B 下方竖廊
    rooms = {
        nm("living-room"): {"shape": a},
        nm("bedroom"): {"shape": b},
        nm("hallway"): {"shape": lc},
        nm("hallway"): {"shape": rc},
        nm("hallway"): {"shape": hall},
    }
    dw = _jit(rng, 0.8, 1.0)
    # 近路：A-B 直连 open（共享墙 x=s）
    oc = _jit(rng, s * 0.4, s * 0.6)
    opens = {"open_short": {"shape": LineString([(s, oc - dw / 2), (s, oc + dw / 2)])}}
    # 远路：A-lc(墙y=0), lc-hall(墙y=-d), hall-rc(墙y=-d), rc-B(墙y=0)
    doors = {
        "door_a_lc": {"shape": LineString([(s * 0.5 - dw / 2, 0), (s * 0.5 + dw / 2, 0)])},
        "door_lc_hall": {"shape": LineString([(s * 0.5 - dw / 2, -d), (s * 0.5 + dw / 2, -d)])},
        "door_hall_rc": {"shape": LineString([(s * 1.5 - dw / 2, -d), (s * 1.5 + dw / 2, -d)])},
        "door_rc_b": {"shape": LineString([(s * 1.5 - dw / 2, 0), (s * 1.5 + dw / 2, 0)])},
    }
    return {"rooms": rooms, "doors": doors, "opens": opens}


# ------------------------------------------------------------------ occlusion (best-effort)
def _occlusion(factory_seed, level="mid"):
    """直路 + 目标室。occlusion 本身来自家具多 seed 事后筛选（见 workflow §4.5），
       户型只提供『一条通往目标的直路』；level 控制走廊长度（越长越易被家具遮挡）。"""
    rng = _rng(factory_seed); nm = _Namer()
    L = {"low": 5.0, "mid": 7.0, "high": 9.0}[level] + _jit(rng, -0.3, 0.3)
    cw = _jit(rng, 1.6, 2.2)                       # 走廊宽
    start = box(0, 0, 3.0, 3.0)
    corr = box(3.0, (3.0 - cw) / 2, 3.0 + L, (3.0 + cw) / 2)
    target = box(3.0 + L, 0, 3.0 + L + 3.0, 3.0)
    dw = _jit(rng, 0.9, 1.1); mid = 1.5
    rooms = {
        nm("living-room"): {"shape": start},
        nm("hallway"): {"shape": corr},
        nm("bedroom"): {"shape": target},
    }
    doors = {
        "door_s_c": {"shape": LineString([(3.0, mid - dw / 2), (3.0, mid + dw / 2)])},
        "door_c_t": {"shape": LineString([(3.0 + L, mid - dw / 2), (3.0 + L, mid + dw / 2)])},
    }
    return {"rooms": rooms, "doors": doors, "opens": {}}


# ------------------------------------------------------------------ 注册（gin 用点分路径取）
_BASE = {"deadend": _deadend, "hub": _hub, "narrow": _narrow,
         "shortcut": _shortcut, "occlusion": _occlusion}


def plan(knob, factory_seed, level="mid"):
    return _BASE[knob](factory_seed, level)


# 每旋钮×每档一个 module 级可调用对象（Solver.floor_plan 直接指到它）
for _k, _fn in _BASE.items():
    for _lv in LEVELS:
        globals()[f"{_k}_{_lv}"] = partial(_fn, level=_lv)
