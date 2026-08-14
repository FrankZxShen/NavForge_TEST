"""
inspect_and_open_doors.py — 让 Infinigen 多房间 house 在 navmesh 上互通的第一步。

问题：Infinigen 生成的 house 房门常是关闭的实体几何 → UE build NavMesh 后房间不连通。
策略：导出 USD 前，在 Blender 里把门扇移除(导航不需要真实门，开口即可)。

本脚本两段式，默认只清点(安全)：
  1. INSPECT(默认)：列出所有"门相关" object 的命名/类型/世界包围盒/层级，便于确认门的表示。
  2. OPEN(--open delete)：移除匹配的门 object；仅在 --export 给出时才落盘重导 USD。

用法(Ubuntu headless)，两种 Blender 装法均可：
  # A) 独立 Blender(有 blender 命令)：场景由命令行加载
  blender /path/scene.blend --background --python inspect_and_open_doors.py

  # B) bpy pip 模块(新版 Infinigen，无 blender 命令)：脚本自己开 .blend
  python inspect_and_open_doors.py -- --blend /path/scene.blend

  # 旋转开门(不删除)并重导 USD —— 只转 10 个 Factory 门扇，门框保留
  ... -- --blend /path/scene.blend --open rotate --export /path/scene_open.usdc
  # (可选)先 dry-run 看会转哪些： ... --open rotate --dry-run

参数(放在 `--` 之后)：
  --blend PATH    主动打开该 .blend(装法 B 必需；装法 A 可省，命令行已加载)。
  --pattern STR   门匹配正则(大小写不敏感)，默认 "door"。先按清点结果收窄，避免误删。
  --open MODE     MODE=delete 时移除匹配 object；缺省不改动。
  --export PATH   给出则把(可能已改的)场景导出为 USD(.usdc/.usd)。
  --dry-run       OPEN 模式下只打印将删除什么，不真正删除。
"""

from __future__ import annotations

import argparse
import math
import re
import sys

import bpy
from mathutils import Matrix, Vector


def _parse_args() -> argparse.Namespace:
    # Blender 把脚本参数放在 "--" 之后
    argv = sys.argv
    my_argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blend", default=None,
                   help="主动打开该 .blend(bpy pip 模块装法必需)")
    p.add_argument("--audit", action="store_true",
                   help="场景体检 + 分桶(KEEP/REGEN)：成分统计 + terrain/空场景标记")
    p.add_argument("--strip-terrain", dest="strip_terrain", action="store_true",
                   help="删除 terrain-like 物体(KEEP 场景去 terrain 侵入，配 --export 重导)")
    p.add_argument("--pattern", default="door",
                   help="门匹配正则(大小写不敏感)，默认 'door'")
    p.add_argument("--open", dest="open_mode", default=None,
                   choices=["delete", "rotate"],
                   help="delete=移除门扇；rotate=绕铰链转开门扇；缺省只清点")
    p.add_argument("--leaf-pattern", default="Factory.*spawn_asset",
                   help="rotate 模式下只对名字匹配此正则的门扇下手，默认门资产，"
                        "保护门框(door.00X)")
    p.add_argument("--angle", type=float, default=90.0,
                   help="rotate 开门角度(度)，默认 90")
    p.add_argument("--export", default=None, help="导出 USD 的目标路径(.usdc/.usd)")
    p.add_argument("--dry-run", action="store_true",
                   help="OPEN 模式下只打印将删除什么")
    return p.parse_args(my_argv)


def _world_bbox_dims(obj) -> tuple[float, float, float]:
    """object 的世界坐标轴对齐包围盒尺寸 (dx, dy, dz)。"""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _looks_like_leaf(dims: tuple[float, float, float]) -> bool:
    """启发式：门扇通常是一个"薄而高"的板(某一水平维很小、竖直维较大)。"""
    dx, dy, dz = dims
    thin = min(dx, dy)
    wide = max(dx, dy)
    return dz > 1.2 and thin < 0.15 and wide > 0.4


def _name_prefix(name: str) -> str:
    """剥掉 '(123)' 与 '.001' 等后缀，得到工厂/类别前缀。"""
    return re.split(r"[(.]", name, maxsplit=1)[0]


def audit_scene() -> dict:
    """场景体检：成分统计 + terrain 侵入/空场景标记。不依赖房间命名，可批量跑。

    返回一个 verdict dict(便于后续接成 verifier 的 pass/fail)。
    """
    from collections import Counter

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    print(f"\n===== SCENE AUDIT (objects={len(bpy.data.objects)}, meshes={len(meshes)}) =====")

    cnt = Counter(_name_prefix(o.name) for o in meshes)
    print("\n[composition] mesh 前缀 Top:")
    for pre, c in cnt.most_common(40):
        print(f"  {c:4d}  {pre}")

    corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    extent = {}
    if corners:
        xs = [p.x for p in corners]; ys = [p.y for p in corners]; zs = [p.z for p in corners]
        extent = {"x": (min(xs), max(xs)), "y": (min(ys), max(ys)), "z": (min(zs), max(zs))}
        print(f"\n[extent] x[{min(xs):.1f},{max(xs):.1f}] "
              f"y[{min(ys):.1f},{max(ys):.1f}] z[{min(zs):.1f},{max(zs):.1f}]")

    rxn = re.compile(r"terrain|ground|landtile|landscape|atmosphere", re.IGNORECASE)
    terr = [o for o in meshes if rxn.search(o.name)]
    print(f"\n[terrain-like] {len(terr)} objects:")
    for o in terr[:20]:
        zc = [(o.matrix_world @ Vector(c)).z for c in o.bound_box]
        dx, dy, dz = _world_bbox_dims(o)
        print(f"  {o.name[:50]:<50} dx{dx:7.1f} dy{dy:7.1f} z[{min(zc):.1f},{max(zc):.1f}]")

    # 三步分桶的核心：结构坏(mesh 太少)→必须重生成；否则保留(terrain 只删不重生成)
    structural_broken = len(meshes) < 50      # 阈值待 audit 分布标定
    triage = "REGEN" if structural_broken else "KEEP"
    flags = []
    if structural_broken:
        flags.append(f"LOW_MESH_COUNT({len(meshes)})→真·缺结构")
    if terr:
        flags.append(f"TERRAIN_PRESENT({len(terr)})→KEEP 时用 --strip-terrain 删掉")
    print(f"\n[flags] {('; '.join(flags)) if flags else 'none'}")
    print(f"[triage] {triage}\n")
    return {"triage": triage, "n_mesh": len(meshes), "n_terrain": len(terr),
            "flags": flags, "extent": extent}


def find_door_objects(pattern: str) -> list:
    rx = re.compile(pattern, re.IGNORECASE)
    return [o for o in bpy.data.objects if rx.search(o.name)]


def inspect(doors: list) -> None:
    print(f"\n===== DOOR INSPECT (total scene objects: {len(bpy.data.objects)}) =====")
    print(f"matched door-like objects: {len(doors)}\n")
    print(f"{'name':<48} {'type':<8} {'dx':>5} {'dy':>5} {'dz':>5} {'leaf?':>6} parent")
    for o in sorted(doors, key=lambda x: x.name):
        dx, dy, dz = _world_bbox_dims(o)
        leaf = "YES" if (o.type == "MESH" and _looks_like_leaf((dx, dy, dz))) else ""
        parent = o.parent.name if o.parent else "-"
        print(f"{o.name[:48]:<48} {o.type:<8} {dx:5.2f} {dy:5.2f} {dz:5.2f} {leaf:>6} {parent}")
    n_leaf = sum(1 for o in doors
                 if o.type == "MESH" and _looks_like_leaf(_world_bbox_dims(o)))
    print(f"\n[summary] door-like={len(doors)}  likely-leaf(MESH,薄高)={n_leaf}")
    print("提示：先按上面命名收窄 --pattern，再用 --open delete 移除，避免误删柜门/结构件。\n")


def open_doors(doors: list, dry_run: bool) -> int:
    removed = 0
    for o in list(doors):
        if dry_run:
            print(f"[dry-run] would remove: {o.name}")
            removed += 1
            continue
        print(f"[remove] {o.name}")
        bpy.data.objects.remove(o, do_unlink=True)
        removed += 1
    print(f"\n[open] {'(dry-run) ' if dry_run else ''}removed {removed} door objects.")
    return removed


def _local_vertical_axis(o) -> int:
    """局部哪个轴在世界里最接近竖直(world up)。门可能有任意 yaw，但都是直立的。"""
    m3 = o.matrix_world.to_3x3()
    up = Vector((0.0, 0.0, 1.0))
    basis = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]
    return max(range(3), key=lambda i: abs((m3 @ basis[i]).normalized().dot(up)))


def _hinge_pivot_and_axis(o):
    """在局部 bbox 上定铰链：竖直轴=最接近 world up 的局部轴；宽度轴=另两轴里较大的；
    铰链=宽度轴一端的竖直边(thickness 居中)。返回(世界铰链点, 世界旋转轴=竖直方向)。"""
    corners = [Vector(c) for c in o.bound_box]
    mins = Vector((min(c[i] for c in corners) for i in range(3)))
    maxs = Vector((max(c[i] for c in corners) for i in range(3)))
    dims = maxs - mins
    vax = _local_vertical_axis(o)
    horiz = [i for i in range(3) if i != vax]
    wax = horiz[0] if dims[horiz[0]] >= dims[horiz[1]] else horiz[1]
    hinge_local = (mins + maxs) / 2.0
    hinge_local[wax] = mins[wax]          # 铰链落在宽度轴一端
    hinge_world = o.matrix_world @ hinge_local
    axis_basis = Vector([1.0 if i == vax else 0.0 for i in range(3)])
    axis_world = (o.matrix_world.to_3x3() @ axis_basis).normalized()
    return hinge_world, axis_world


def rotate_open(doors: list, leaf_pattern: str, angle_deg: float, dry_run: bool) -> int:
    rx = re.compile(leaf_pattern, re.IGNORECASE)
    leaves = [o for o in doors if o.type == "MESH" and rx.search(o.name)]
    print(f"\n[rotate] leaf-pattern='{leaf_pattern}' → {len(leaves)} 个门扇待转 {angle_deg}°")
    n = 0
    for o in leaves:
        if dry_run:
            print(f"[dry-run] would rotate: {o.name}")
            n += 1
            continue
        try:
            pivot, axis = _hinge_pivot_and_axis(o)
            M = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(angle_deg), 4, axis) \
                @ Matrix.Translation(-pivot)
            o.matrix_world = M @ o.matrix_world
            print(f"[rotate] {o.name}")
            n += 1
        except Exception as e:
            print(f"[rotate][skip] {o.name}: {e}")
    print(f"[open] {'(dry-run) ' if dry_run else ''}rotated {n} door leaves.")
    return n


def strip_terrain(dry_run: bool) -> int:
    """删除 terrain-like 物体(室内导航不需要)。结构完好但被 terrain 侵入的场景，
    删 terrain + 重导即可，无需重生成。无 terrain 时是空操作。"""
    rxn = re.compile(r"terrain|ground|landtile|landscape|atmosphere", re.IGNORECASE)
    terr = [o for o in bpy.data.objects if o.type == "MESH" and rxn.search(o.name)]
    print(f"\n[strip-terrain] {len(terr)} terrain-like objects")
    n = 0
    for o in list(terr):
        if dry_run:
            print(f"[dry-run] would remove: {o.name}")
            n += 1
            continue
        print(f"[remove] {o.name}")
        bpy.data.objects.remove(o, do_unlink=True)
        n += 1
    print(f"[strip-terrain] {'(dry-run) ' if dry_run else ''}removed {n}")
    return n


def export_usd(path: str) -> None:
    print(f"[export] writing USD → {path}")
    try:
        bpy.ops.wm.usd_export(filepath=path, selected_objects_only=False,
                              export_textures=True)
        print("[export] done.")
    except Exception as e:  # Blender 版本差异时给出可读报错
        print(f"[export][ERROR] usd_export failed: {e}")
        print("  注意：完整 Infinigen 材质/实例化建议仍用 `infinigen.tools.export`；"
              "此处仅为快速连通性测试导出几何。")


def main() -> None:
    args = _parse_args()
    if args.blend:
        print(f"[load] opening {args.blend}")
        bpy.ops.wm.open_mainfile(filepath=args.blend)
    if args.audit:
        audit_scene()
        if not (args.open_mode or args.export or args.strip_terrain):
            return
    if args.strip_terrain:
        strip_terrain(dry_run=args.dry_run)
    if args.open_mode:
        doors = find_door_objects(args.pattern)
        inspect(doors)
        if args.open_mode == "delete":
            open_doors(doors, dry_run=args.dry_run)
        elif args.open_mode == "rotate":
            rotate_open(doors, args.leaf_pattern, args.angle, dry_run=args.dry_run)
    if args.export:
        export_usd(args.export)


if __name__ == "__main__":
    main()
