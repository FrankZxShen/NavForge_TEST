#!/usr/bin/env python3
# stage_a/hm3d_scenes.py — HM3D 场景发现与加载（唯一依赖 habitat_sim 的文件）
#
# 路径全部走环境变量（env.sh 已导出 HM3D_ROOT），不再硬编码 /workdir/szx/...

import os
import glob

HM3D_ROOT = os.environ.get(
    "HM3D_ROOT", "/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2")
SPLIT = os.environ.get("HM3D_SPLIT", "val")


def _roots():
    """候选场景目录：val/ 与 val_glb/ 都支持。"""
    out = []
    for sub in (SPLIT, "%s_glb" % SPLIT):
        d = os.path.join(HM3D_ROOT, sub)
        if os.path.isdir(d):
            out.append(d)
    return out


def find_dataset_config():
    """找 scene_dataset_config：优先 Stage A 专用，其次 HM3D 官方 basis 配置。"""
    cands = []
    for d in _roots() + [HM3D_ROOT]:
        cands += sorted(glob.glob(os.path.join(d, "*.scene_dataset_config.json")))
    for c in cands:
        if "stage_a" in os.path.basename(c):
            return c
    return cands[0] if cands else None


def list_scenes(limit=None):
    """返回 [(scene_name, glb_path)]，按名字排序，跨 val/val_glb 去重。"""
    seen, out = set(), []
    for root in _roots():
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d) or name in seen:
                continue
            glbs = ([f for f in sorted(os.listdir(d)) if f.endswith(".basis.glb")]
                    or [f for f in sorted(os.listdir(d)) if f.endswith(".glb")])
            if not glbs:
                continue
            seen.add(name)
            out.append((name, os.path.join(d, glbs[0])))
    out.sort(key=lambda x: x[0])
    return out[:limit] if limit else out


def load_pathfinder(glb_path, dataset_config=None, gpu_device_id=0):
    """打开一个 HM3D 场景，返回 (sim, PathfinderAdapter)。调用方负责 sim.close()。"""
    import habitat_sim
    from .pathfinder_api import PathfinderAdapter

    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb_path
    cfg.enable_physics = False
    cfg.gpu_device_id = int(gpu_device_id)
    dc = dataset_config or find_dataset_config()
    if dc and os.path.isfile(dc):
        cfg.scene_dataset_config_file = dc
    sim = habitat_sim.Simulator(
        habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration()]))
    if not sim.pathfinder.is_loaded:
        sim.close()
        raise RuntimeError("navmesh not loaded for %s" % glb_path)
    return sim, PathfinderAdapter(sim.pathfinder)
