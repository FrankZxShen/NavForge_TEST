#!/usr/bin/env python3
# stage_a/synth_worlds.py — 合成栅格户型（**仅供 --selftest**）
#
# 作用：在没有 habitat 的机器上（如 mac）验证「建图 → 判据 → 参考执行体 → A+B 统计」
# 整条链的**数学正确性**。GT 已知（度=1 的房间数由构造决定），所以能直接判对错。
#
# 构造约定（保证 GT 无歧义）：
#   * 墙厚 0.4m（远大于 NavGrid 的闭运算跨度 2*cell=0.16m，不会被误连）
#   * 门净宽 0.8m（< 2*R_CORE=0.9m，保证核心腐蚀阶段一定被切开 → 成为图的边）
#   * 房间最小 3.0×3.0m（保证核心存活）
#
# ⚠ 这不是科学结论的来源。真实结论必须在 HM3D 上跑（--stage a2/a3）。

import numpy as np
from .pathfinder_api import GridPathfinder

CELL = 0.05
WALL = 0.4
DOOR = 0.8


class Plan(object):
    def __init__(self, w_m, h_m, cell=CELL):
        self.cell = cell
        self.g = np.zeros((int(w_m / cell), int(h_m / cell)), dtype=bool)

    def room(self, x0, z0, x1, z1):
        c = self.cell
        self.g[int(x0 / c):int(x1 / c), int(z0 / c):int(z1 / c)] = True
        return self

    def door_v(self, x0, x1, zc):
        """竖直墙上的门（沿 x 打通），门中心 z=zc，净宽 DOOR。"""
        return self.room(x0, zc - DOOR / 2.0, x1, zc + DOOR / 2.0)

    def door_h(self, z0, z1, xc):
        """水平墙上的门（沿 z 打通），门中心 x=xc，净宽 DOOR。"""
        return self.room(xc - DOOR / 2.0, z0, xc + DOOR / 2.0, z1)

    def pf(self, seed=0):
        return GridPathfinder(self.g, cell=self.cell, seed=seed)


def world_linear():
    """长走廊 + 5 个侧房 + 1 个尽头房。GT: 6 个度=1 区域（走廊 deg=6）。"""
    p = Plan(17.0, 12.0)
    p.room(1.0, 5.0, 13.0, 6.4)                      # 走廊 (1.4m)
    ups = [(1.0, 4.6), (5.0, 8.6), (9.0, 12.6)]
    for x0, x1 in ups:
        p.room(x0, 1.0, x1, 4.6)
        p.door_h(4.6, 5.0, (x0 + x1) / 2.0)          # 上排房 → 走廊
    for x0, x1 in [(1.0, 4.6), (5.0, 8.6)]:
        p.room(x0, 6.8, x1, 10.4)
        p.door_h(6.4, 6.8, (x0 + x1) / 2.0)          # 下排房 → 走廊
    p.room(13.4, 4.0, 16.0, 7.4)                     # 尽头房
    p.door_v(13.0, 13.4, 5.7)
    return p.pf(seed=1), {"expected_deadends": 6}


def world_star():
    """中心厅 + 4 个外围房。GT: 4 个度=1 区域（中心厅 deg=4）。"""
    p = Plan(20.0, 20.0)
    p.room(7.5, 7.5, 12.5, 12.5)                     # hub 5x5
    p.room(8.0, 2.0, 12.0, 7.1);  p.door_h(7.1, 7.5, 10.0)     # 北
    p.room(8.0, 12.9, 12.0, 18.0); p.door_h(12.5, 12.9, 10.0)  # 南
    p.room(2.0, 8.0, 7.1, 12.0);  p.door_v(7.1, 7.5, 10.0)     # 西
    p.room(12.9, 8.0, 18.0, 12.0); p.door_v(12.5, 12.9, 10.0)  # 东
    return p.pf(seed=2), {"expected_deadends": 4}


def world_cycle():
    """4 个房间首尾相连成环 + 1 个口袋房。GT: 1 个度=1 区域（环上房间 deg>=2）。"""
    p = Plan(20.0, 20.0)
    p.room(2.0, 2.0, 8.0, 8.0)      # R1 左上
    p.room(8.4, 2.0, 14.4, 8.0)     # R2 右上
    p.room(8.4, 8.4, 14.4, 14.4)    # R3 右下
    p.room(2.0, 8.4, 8.0, 14.4)     # R4 左下
    p.door_v(8.0, 8.4, 5.0)         # R1-R2
    p.door_h(8.0, 8.4, 11.4)        # R2-R3
    p.door_v(8.0, 8.4, 11.4)        # R4-R3
    p.door_h(8.0, 8.4, 5.0)         # R1-R4
    p.room(15.0, 4.0, 18.0, 7.0)    # 口袋房，只挂在 R2 上
    p.door_v(14.4, 15.0, 5.5)
    return p.pf(seed=3), {"expected_deadends": 1}


def world_open():
    """全开放单空间。GT: 0 个度=1 区域 —— 阴性场景，防止判据到处乱报。"""
    p = Plan(16.0, 16.0)
    p.room(2.0, 2.0, 14.0, 14.0)
    return p.pf(seed=4), {"expected_deadends": 0}


ALL = [("synth_linear", world_linear),
       ("synth_star", world_star),
       ("synth_cycle", world_cycle),
       ("synth_open", world_open)]


def build_all():
    return [(name, fn()[0], fn()[1]) for name, fn in ALL]
