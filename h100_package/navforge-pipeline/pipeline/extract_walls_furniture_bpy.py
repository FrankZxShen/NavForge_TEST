#!/usr/bin/env python3
"""
extract_walls_furniture_bpy.py — bpy-based replacement for extract_walls.py + extract_furniture.py.
Works WITHOUT pxr. Reads USD via Blender's built-in importer.

Outputs:
  wall_boxes_<tag>.csv       — thin wall boxes (axis-aligned, UE cm)
  furniture_obst_<tag>.csv   — solid floor furniture footprints (UE cm)

Usage (infinigen env):
  python extract_walls_furniture_bpy.py <usd> <tag> <out_dir>
"""
import os, sys
import numpy as np

SCALE = 100.0  # USD m → UE cm
WALL_THICKNESS = 22.0  # cm (>Recast voxel 19cm)
WALL_MIN_H = 50.0  # cm (walls must be at least this tall)
WALL_CELL = 8.0  # cm rasterization cell

# Floor-contacting furniture: bottom is near ground, top is >20cm above ground
FURN_MIN_HEIGHT = 20.0  # cm
FURN_MAX_BASE = 40.0  # cm (bottom must be below this to be "floor" furniture)

# Flat decor to exclude from furniture obstacles
FLAT_DECOR = ("rug", "carpet", "wallart", "curtain", "blanket", "towel", "window", "painting", "mat", "cloth")
WALLISH = ("wall", "door", "staircase", "beam", "pillar", "column", "railing")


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
    return "furniture"


def main():
    usd_path = sys.argv[1]
    tag = sys.argv[2]
    out_dir = sys.argv[3]

    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

    print(f"[extract_bpy] Importing USD: {usd_path}")
    bpy.ops.wm.usd_import(filepath=usd_path)
    print(f"[extract_bpy] Import complete. {len(bpy.data.objects)} objects.")

    wall_boxes = []
    furniture_boxes = []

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

        dx_local = x_max - x_min
        dy_local = y_max - y_min
        dz_local = z_max - z_min

        # UE coordinates: UE_X = USD_X*100, UE_Y = -USD_Y*100, UE_Z = USD_Z*100
        cx = (x_min + x_max) / 2 * SCALE
        cy = -(y_min + y_max) / 2 * SCALE
        z0 = z_min * SCALE
        z1 = z_max * SCALE

        if cls == "wall" and dz_local * SCALE >= WALL_MIN_H:
            # Use the axis-aligned bbox dimensions directly
            wx = dx_local * SCALE
            wy = dy_local * SCALE
            # Ensure minimum wall thickness
            wx = max(wx, WALL_THICKNESS)
            wy = max(wy, WALL_THICKNESS)
            # Wall extends from floor to near ceiling
            wall_z0 = 5.0  # slight offset from floor
            wall_z1 = min(z1, 400.0)  # cap at ~4m
            wall_boxes.append({
                "cx": cx, "cy": cy,
                "dx": wx, "dy": wy,
                "zmin": wall_z0, "zmax": wall_z1,
            })

        elif cls == "furniture":
            # Only include floor-contacting solid furniture
            if z0 <= FURN_MAX_BASE and dz_local * SCALE >= FURN_MIN_HEIGHT:
                fx = dx_local * SCALE
                fy = dy_local * SCALE
                if fx > 5.0 and fy > 5.0:  # filter tiny debris
                    furniture_boxes.append({
                        "cx": cx, "cy": cy,
                        "dx": fx, "dy": fy,
                        "zmin": z0, "zmax": z1,
                    })

    # Write wall_boxes CSV
    wall_csv = os.path.join(out_dir, f"wall_boxes_{tag}.csv")
    with open(wall_csv, "w") as f:
        f.write("cx,cy,dx,dy,zmin,zmax\n")
        for w in wall_boxes:
            f.write(f"{w['cx']:.1f},{w['cy']:.1f},{w['dx']:.1f},{w['dy']:.1f},{w['zmin']:.1f},{w['zmax']:.1f}\n")
    print(f"[extract_bpy] {len(wall_boxes)} wall boxes -> {wall_csv}")

    # Write furniture_obst CSV
    furn_csv = os.path.join(out_dir, f"furniture_obst_{tag}.csv")
    with open(furn_csv, "w") as f:
        f.write("cx,cy,dx,dy,zmin,zmax\n")
        for fb in furniture_boxes:
            f.write(f"{fb['cx']:.1f},{fb['cy']:.1f},{fb['dx']:.1f},{fb['dy']:.1f},{fb['zmin']:.1f},{fb['zmax']:.1f}\n")
    print(f"[extract_bpy] {len(furniture_boxes)} furniture obstacles -> {furn_csv}")


if __name__ == "__main__":
    main()
