#!/usr/bin/env python3
# stage_a/reference_body.py — B 段「参考执行体」（observation-limited reference executor）
#
# idea.md §2·C3 对 B 段设了三条防线，本文件是防线①②的实现处：
#   ① 参考体独立于被课程训练的 π  → 这里是**冻结的确定性代码**，无学习、无参数、无 agent
#   ② 参考体须观测受限，非全知 oracle → **只允许调 try_step**（局部滑动），
#      **禁止调 geodesic/find_path**（全局路径 oracle）
#   ③ 留出真实场景验证 → 由 calibrate.py 的 held-out split 负责
#
# ⚠ 旧 stage_a_hm3d_deadend.py 的致命错误（AUDIT §3）：它的 step_toward_nav 内部调用
#   nav.find_path()，等于给参考体一张**全局最优路径图**——那已经不是「执行体」，而是
#   pathfinder 可达性的同义反复；于是「stall」≡「目标点不在 navmesh 上」，
#   与 EXP-013 被证伪的那类同义反复完全同构。
#
# 本执行体语义 = Phase 0/Phase 1 的 euclid 意图探针（step_toward）：
#   只知道目标方向 → 直线迈一步 → 撞墙就贴墙滑 → 连续挪不动 = 卡停（硬失败）。

import numpy as np

STEP_LEN = 0.25          # m/步
STALL_WINDOW = 4         # 连续多少步统计一次净位移
STALL_NET_DISP = 0.10    # m，窗口内净位移低于此 = 卡停
MAX_STEPS = 60
SUCCESS_RADIUS = 0.4     # m，到目标此距离内视为到达


class BlindGreedyBody(object):
    """冻结的观测受限参考执行体：直线趋向目标 + 贴墙滑动，无全局规划。"""

    name = "blind_greedy_slide"
    version = 1
    uses_global_planner = False   # ← 防线②的机器可读声明，calibrate 会断言它为 False

    def __init__(self, pf, step_len=STEP_LEN, stall_window=STALL_WINDOW,
                 stall_net_disp=STALL_NET_DISP, max_steps=MAX_STEPS,
                 success_radius=SUCCESS_RADIUS):
        self.pf = pf
        self.step_len = float(step_len)
        self.stall_window = int(stall_window)
        self.stall_net_disp = float(stall_net_disp)
        self.max_steps = int(max_steps)
        self.success_radius = float(success_radius)

    def rollout(self, start, goal):
        """从 start 朝 goal 走，返回 grounded 执行结果（**唯一的失败真值来源**）。"""
        pos = np.asarray(start, dtype=np.float32).copy()
        goal = np.asarray(goal, dtype=np.float32)
        traj = [pos.copy()]
        stalled = False
        reached = False
        stall_at = None

        for t in range(self.max_steps):
            v = goal - pos
            v[1] = 0.0
            d = float(np.linalg.norm(v))
            if d <= self.success_radius:
                reached = True
                break
            target = pos + v / d * self.step_len
            # ★ 唯一允许的世界交互：局部滑动
            pos = self.pf.try_step(pos, target)
            traj.append(np.asarray(pos, dtype=np.float32).copy())

            if len(traj) > self.stall_window:
                net = float(np.linalg.norm(traj[-1][[0, 2]] - traj[-1 - self.stall_window][[0, 2]]))
                if net < self.stall_net_disp:
                    stalled = True
                    stall_at = t
                    break

        traj = np.asarray(traj, dtype=float)
        d0 = float(np.linalg.norm((np.asarray(start)[[0, 2]] - goal[[0, 2]])))
        dT = float(np.linalg.norm((traj[-1][[0, 2]] - goal[[0, 2]])))
        path_len = float(np.linalg.norm(np.diff(traj[:, [0, 2]], axis=0), axis=1).sum()) if len(traj) > 1 else 0.0
        return {
            "stalled": bool(stalled),
            "reached": bool(reached),
            "n_steps": int(len(traj) - 1),
            "stall_step": stall_at,
            "euclid_d0": d0,
            "euclid_dT": dT,
            "progress_ratio": float((d0 - dT) / d0) if d0 > 1e-6 else 0.0,
            "path_len": path_len,
            "start": [float(x) for x in np.asarray(start)],
            "goal": [float(x) for x in goal],
            "end": [float(x) for x in traj[-1]],
        }

    def describe(self):
        return {
            "name": self.name,
            "version": self.version,
            "uses_global_planner": self.uses_global_planner,
            "step_len": self.step_len,
            "stall_window": self.stall_window,
            "stall_net_disp": self.stall_net_disp,
            "max_steps": self.max_steps,
            "success_radius": self.success_radius,
        }


def assert_observation_limited(body):
    """防线②的硬断言：任何声称使用全局规划器的执行体都不得进入 B 段。"""
    if getattr(body, "uses_global_planner", True):
        raise AssertionError(
            "REFERENCE BODY VIOLATION: 参考执行体使用了全局路径 oracle，"
            "B 段行为接地失效（这是旧 stage_a_hm3d_deadend.py 的错误，见 AUDIT §3）。")
    return True
