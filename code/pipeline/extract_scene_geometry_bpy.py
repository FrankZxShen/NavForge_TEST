#!/usr/bin/env python3
"""
extract_scene_geometry_bpy.py — bpy-based replacement for extract_scene_geometry.py.
Works WITHOUT pxr (uses Blender's built-in USD importer).

Reads an Infinigen USD, classifies every Mesh object into floor/wall/furniture/decor,
computes world-space bboxes, and writes 2D footprints (UE cm = USD m * 100).

Usage (infinigen env):
  python extract_scene_geometry_bpy.py <usd> <out_geom_csv> [tag]
"""
import os, sys, json
import numpy as np

# Flat decor that should NOT be drawn as solid obstacles
FLAT_DECOR = ("rug", "carpet", "wallart", "curtain", "blanket", "towel", "window", "painting", "mat", "cloth")
# Vertical barriers
WALLISH = ("wall", "door", "staircase", "beam", "pillar", "column", "railing")

SCALE = 100.0  # USD m → UE cm


def classify(name):
    low = name.lower()
    if "factory" in low:
        return "decor" if any(k in low for k in FLAT_DECOR) else "furniture"
    if "floor" in low:
        return "floor"
    if any(k in low for k in WALLISH):
        return "wall"
    if "ceiling" in low or "roof" in low:
        return "other"
    # Default: furniture if it looks like a placed object
    return "furniture"


def main():
    usd_path = sys.argv[1]
    out_csv = sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "scene"

    import bpy

    # Clear scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Import USD
    print(f"[extract_bpy] Importing USD: {usd_path}")
    bpy.ops.wm.usd_import(filepath=usd_path)
    print(f"[extract_bpy] Import complete. {len(bpy.data.objects)} objects in scene.")

    rows = []
    n_floor = n_wall = n_furniture = n_decor = n_other = 0

    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue

        name = obj.name
        cls = classify(name)

        # Get world-space bbox
        from mathutils import Vector
        bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        bbox = np.array([list(v) for v in bbox_corners])
        x_min, y_min, z_min = bbox.min(axis=0)
        x_max, y_max, z_max = bbox.max(axis=0)

        # UE coordinates: UE_X = USD_X * 100, UE_Y = -USD_Y * 100, UE_Z = USD_Z * 100
        # (Infinigen: USD uses Y-up; UE uses Z-up)
        cx = (x_min + x_max) / 2 * SCALE
        cy = -(y_min + y_max) / 2 * SCALE  # Y flip
        dx = (x_max - x_min) * SCALE
        dy = (y_max - y_min) * SCALE
        z0 = z_min * SCALE
        z1 = z_max * SCALE

        rows.append({
            "name": name, "class": cls,
            "cx": cx, "cy": cy, "dx": dx, "dy": dy,
            "zmin": z0, "zmax": z1,
        })

        if cls == "floor":
            n_floor += 1
        elif cls == "wall":
            n_wall += 1
        elif cls == "furniture":
            n_furniture += 1
        elif cls == "decor":
            n_decor += 1
        else:
            n_other += 1

    # Write CSV (must match get_semantic_objects expected format: class,cx,cy,cz,dx,dy,dz,name)
    with open(out_csv, "w") as f:
        f.write("class,cx,cy,cz,dx,dy,dz,name\n")
        for r in rows:
            f.write(f"{r['class']},{r['cx']:.1f},{r['cy']:.1f},{(r['zmin']+r['zmax'])/2:.1f},{r['dx']:.1f},{r['dy']:.1f},{(r['zmax']-r['zmin']):.1f},{r['name']}\n")

    print(f"[extract_bpy] {tag}: {len(rows)} meshes ({n_floor} floor, {n_wall} wall, "
          f"{n_furniture} furniture, {n_decor} decor, {n_other} other)")
    print(f"[extract_bpy] -> {out_csv}")

    # Footprint check
    if n_floor > 0:
        floors = [r for r in rows if r["class"] == "floor"]
        fx = [r["cx"] for r in floors]
        fy = [r["cy"] for r in floors]
        span_x = (max(fx) - min(fx)) / SCALE
        span_y = (max(fy) - min(fy)) / SCALE
        print(f"[extract_bpy] floor footprint: {span_x:.1f} x {span_y:.1f} m")
        if span_x > 1e20 or span_y > 1e20:
            print(f"[extract_bpy] ⚠ DEGENERATE footprint — scene may be corrupt! "
                  f"({span_x:.2e} x {span_y:.2e} m)")


if __name__ == "__main__":
    main()
