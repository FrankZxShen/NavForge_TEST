#!/usr/bin/env python3
# stage_a/hm3d_scenes.py — HM3D 场景发现与加载（唯一依赖 habitat_sim 的文件）
#
# 路径全部走环境变量（env.sh 已导出 HM3D_ROOT），不再硬编码 /workdir/szx/...
#
# ---------------------------------------------------------------------------
# 三条加载路线（按"要多少数据"从轻到重排；Stage A 只需要 navmesh，不需要渲染）
# ---------------------------------------------------------------------------
#   ① navmesh-only  ：`*.navmesh` → habitat_sim.nav.PathFinder().load_nav_mesh()
#                     无 Simulator / 无 GLB / 无渲染器 / 无 GPU。**最轻，mac 首选。**
#                     PathFinder 自带 Stage A 需要的全部能力：
#                       is_navigable / try_step / find_path / snap_point /
#                       get_random_navigable_point / navigable_area
#   ② glb-no-render ：`*.glb` → create_renderer=False 的 Simulator → 用 GLB 自带
#                     或重算的 navmesh。mac 实测可行（GltfImporter/BasisImporter 已内置）。
#   ③ glb-render    ：完整 Simulator（Stage A 用不到；渲染类判据才需要，属 Stage B）
#
# ⚠ mac 安装（按 SAGE README 的 pin，habitat-sim=0.2.5；该版本只有 osx-64 构建，
#   Apple Silicon 走 Rosetta）：
#     CONDA_SUBDIR=osx-64 conda create -n sagenav-mac -c conda-forge -c aihabitat \
#         python=3.9 habitat-sim=0.2.5 numpy scipy networkx -y
#   （SAGE README 里的 `headless` 是 linux-only 的 EGL 包，mac 上无此包也不需要——
#     Stage A 不渲染。torch/pytorch3d/faiss 是 SAGE 感知栈的依赖，Stage A 同样不需要。）

import os
import glob

HM3D_ROOT = os.environ.get(
    "HM3D_ROOT", "/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2")
SPLIT = os.environ.get("HM3D_SPLIT", "val")

# Stage A 从不渲染；关掉渲染器让 mac（无 EGL headless 包）也能跑。
CREATE_RENDERER = os.environ.get("STAGE_A_CREATE_RENDERER", "0") not in ("0", "false", "False")


def _roots():
    """候选场景目录：val/ 、val_glb/ 、以及轻量 navmesh 包目录都支持。

    `HM3D_SPLIT` 支持逗号分隔（如 `train,val`）——全量 L1 普查要跨两个 split 才够
    181 栋带标注建筑（train 145 / val 36）。
    """
    out = []
    subs = []
    for sp in str(SPLIT).split(","):
        sp = sp.strip()
        if sp:
            subs += [sp, "%s_glb" % sp, "%s_navmesh" % sp]
    for sub in subs + ["navmesh"]:
        d = os.path.join(HM3D_ROOT, sub)
        if os.path.isdir(d):
            out.append(d)
    if os.path.isdir(HM3D_ROOT):
        out.append(HM3D_ROOT)
    return out


def find_dataset_config():
    """找 scene_dataset_config：优先 Stage A 专用，其次 HM3D 官方 basis 配置。"""
    cands = []
    for d in _roots():
        cands += sorted(glob.glob(os.path.join(d, "*.scene_dataset_config.json")))
    for c in cands:
        if "stage_a" in os.path.basename(c):
            return c
    return cands[0] if cands else None


def list_scenes(limit=None, prefer="navmesh", annotated_only=False):
    """返回 [(scene_name, path, kind)]，kind ∈ {"navmesh","glb"}，按名字排序去重。

    同一场景同时有 .navmesh 与 .glb 时，按 `prefer` 取其一（默认 navmesh —— 最轻）。
    既支持 HM3D 官方目录结构（每场景一个子目录），也支持"一堆 .navmesh 平铺"的轻量包。

    `annotated_only=True` 只保留带 `*.semantic.txt` 的场景（HM3D-Semantics v0.2 只标了
    181/900 栋）——L1 语义普查必须先过这道筛，否则 3/4 的场景会在 extract 阶段抛错。
    """
    found = {}   # name -> {"navmesh": path, "glb": path, "dir": 场景目录}

    def note(name, path, kind):
        rec = found.setdefault(name, {})
        rec.setdefault(kind, path)
        # 场景目录 = 该文件所在目录。官方结构下就是 <root>/<split>/<scene>/，
        # 平铺包下就是 root 本身。语义标注(semantic.txt/glb)只能在这里找到——
        # 调用方**不要**自己用 os.path.join(HM3D_ROOT, name) 拼，那会漏掉 split 段。
        rec.setdefault("dir", os.path.dirname(path))

    for root in _roots():
        if not os.path.isdir(root):
            continue
        # (a) 平铺的 *.navmesh / *.glb
        for f in sorted(os.listdir(root)):
            p = os.path.join(root, f)
            if os.path.isfile(p) and f.endswith(".navmesh"):
                note(_scene_name(f), p, "navmesh")
            elif os.path.isfile(p) and f.endswith(".glb"):
                note(_scene_name(f), p, "glb")
        # (b) HM3D 官方：每场景一个子目录
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            navs = sorted(glob.glob(os.path.join(d, "*.navmesh")))
            if navs:
                note(name, navs[0], "navmesh")
            glbs = ([f for f in sorted(os.listdir(d)) if f.endswith(".basis.glb")]
                    or [f for f in sorted(os.listdir(d)) if f.endswith(".glb")])
            if glbs:
                note(name, os.path.join(d, glbs[0]), "glb")

    order = ("navmesh", "glb") if prefer == "navmesh" else ("glb", "navmesh")
    out = []
    _DIRS.clear()
    for name in sorted(found):
        d = found[name].get("dir")
        if annotated_only and not glob.glob(os.path.join(d or "", "*.semantic.txt")):
            continue
        for kind in order:
            if kind in found[name]:
                _DIRS[name] = d
                out.append((name, found[name][kind], kind))
                break
    return out[:limit] if limit else out


_DIRS = {}   # scene_name -> 场景目录，由最近一次 list_scenes() 填充


def resolve_scene_dir(name):
    """scene_name → 该场景的目录（语义标注所在处）。

    优先用最近一次 `list_scenes()` 记下的真实目录；没有记录时再退回扫描。
    **这是取语义标注目录的唯一正确方式**——`os.path.join(HM3D_ROOT, name)` 在官方
    目录结构下是错的（少了 train/ 或 val/ 这一段）。
    """
    if name in _DIRS and _DIRS[name]:
        return _DIRS[name]
    for root in _roots():
        d = os.path.join(root, name)
        if os.path.isdir(d):
            return d
    return os.path.join(HM3D_ROOT, name)


def _scene_name(filename):
    """00800-TEEsavR23oF.basis.navmesh → 00800-TEEsavR23oF"""
    base = os.path.basename(filename)
    for suf in (".basis.navmesh", ".navmesh", ".basis.glb", ".glb"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return base


# ---------------------------------------------------------------------------
# ① 最轻路线：只要一个 .navmesh
# ---------------------------------------------------------------------------
def load_pathfinder_from_navmesh(navmesh_path):
    """`.navmesh` → (None, PathfinderAdapter)。无 Simulator、无渲染、无 GPU。

    Stage A 的全部世界交互（栅格化 / 执行体 try_step / 评分器 geodesic）都只用
    PathFinder，因此这条路线**在科学上与 Ubuntu 完全等价**——同一份 Recast navmesh，
    同一套 API 语义。
    """
    import habitat_sim
    from .pathfinder_api import PathfinderAdapter
    pf = habitat_sim.nav.PathFinder()
    if not pf.load_nav_mesh(navmesh_path):
        raise RuntimeError("failed to load navmesh: %s" % navmesh_path)
    if not pf.is_loaded:
        raise RuntimeError("navmesh loaded but PathFinder reports not loaded: %s" % navmesh_path)
    return None, PathfinderAdapter(pf)


# ---------------------------------------------------------------------------
# ② GLB 路线（无渲染器）
# ---------------------------------------------------------------------------
def load_pathfinder(glb_path, dataset_config=None, gpu_device_id=0,
                    create_renderer=None, recompute_if_missing=True):
    """打开一个 HM3D 场景，返回 (sim, PathfinderAdapter)。调用方负责 sim.close()。

    默认 create_renderer=False —— Stage A 从不渲染，关掉后 mac 也能跑
    （mac 的 habitat-sim 没有 linux 那个 `headless`/EGL 包）。
    """
    import habitat_sim
    from .pathfinder_api import PathfinderAdapter

    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb_path
    cfg.enable_physics = False
    cfg.gpu_device_id = int(gpu_device_id)
    cfg.create_renderer = bool(CREATE_RENDERER if create_renderer is None else create_renderer)
    dc = dataset_config or find_dataset_config()
    if dc and os.path.isfile(dc):
        cfg.scene_dataset_config_file = dc
    sim = habitat_sim.Simulator(
        habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration()]))

    if not sim.pathfinder.is_loaded and recompute_if_missing:
        # 场景没带 navmesh：用默认 agent 参数现算一份（与 Ubuntu 侧一致的 Recast 设置）
        ns = habitat_sim.NavMeshSettings()
        ns.set_defaults()
        sim.recompute_navmesh(sim.pathfinder, ns)

    if not sim.pathfinder.is_loaded:
        sim.close()
        raise RuntimeError("navmesh not loaded for %s" % glb_path)
    return sim, PathfinderAdapter(sim.pathfinder)


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def open_scene(path, kind=None, **kw):
    """按后缀自动选路线，返回 (sim_or_None, PathfinderAdapter)。"""
    k = kind or ("navmesh" if str(path).endswith(".navmesh") else "glb")
    if k == "navmesh":
        return load_pathfinder_from_navmesh(path)
    return load_pathfinder(path, **kw)


def describe_env():
    """打印本机可用的加载能力，便于冷启动时一眼看清缺什么。"""
    info = {"HM3D_ROOT": HM3D_ROOT, "split": SPLIT, "create_renderer": CREATE_RENDERER}
    try:
        import habitat_sim
        info["habitat_sim"] = habitat_sim.__version__
    except Exception as e:
        info["habitat_sim"] = "MISSING (%s)" % type(e).__name__
    scenes = []
    try:
        scenes = list_scenes()
    except Exception:
        pass
    info["n_scenes"] = len(scenes)
    info["kinds"] = sorted(set(k for _, _, k in scenes))
    return info


if __name__ == "__main__":
    import json
    print(json.dumps(describe_env(), indent=2, ensure_ascii=False))
    for name, path, kind in list_scenes(limit=20):
        print("  %-28s %-8s %s" % (name, kind, path))
