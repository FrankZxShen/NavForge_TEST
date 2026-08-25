# NavForge Stage A (idea.md v6 §9.2) — 判据自扩展最小验证
#
# 模块分工：
#   navgrid.py        可导航点云 → 区域邻接图 G（sim-agnostic 拓扑层）
#   pathfinder_api.py habitat pathfinder 适配 + 合成栅格 stub（离线自测用）
#   reference_body.py 观测受限参考执行体（B 段防线②的实现处）
#   criteria.py       判据注册表 / 几何特征 / 冻结机制
#   calibrate.py      C3 的 A+B grounded 反标定引擎
#   hm3d_scenes.py    HM3D 场景发现与加载（唯一 import habitat_sim 的文件）
#   synth_worlds.py   合成户型（仅 --selftest）
#   run_stage_a.py    唯一入口
__all__ = ["navgrid", "pathfinder_api", "reference_body", "criteria",
           "calibrate", "hm3d_scenes", "synth_worlds"]
