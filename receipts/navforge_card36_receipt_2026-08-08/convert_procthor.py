#!/usr/bin/env python3
"""Convert ProcTHOR-10k house format to THOR-compatible format."""
import json, sys, os, copy

DEFAULT_COLOR = {"r": 0.5, "g": 0.5, "b": 0.5}

def fix_material(val):
    """Convert string material to THOR dict format."""
    if isinstance(val, dict):
        return val  # already OK
    if isinstance(val, str) and val:
        return {"name": val}
    return {"name": "default"}

def fix_color(val):
    """Ensure color is a dict."""
    if isinstance(val, dict):
        return val
    return dict(DEFAULT_COLOR)

def convert(house):
    """In-place conversion of ProcTHOR-10k house to THOR-compatible format."""
    # Fix proceduralParameters
    pp = house.get("proceduralParameters", {})
    if isinstance(pp, dict):
        for key in list(pp.keys()):
            if key == "skyboxId":
                continue  # skyboxId must remain a plain string
            if "material" in key.lower():
                pp[key] = fix_material(pp[key])
            elif "color" in key.lower() or "Color" in key:
                pp[key] = fix_color(pp[key])
        # Add missing ceilingColor if ceilingMaterial exists but no ceilingColor
        if "ceilingMaterial" in pp and "ceilingColor" not in pp:
            pp["ceilingColor"] = dict(DEFAULT_COLOR)
        # Add missing wallColor
        if "wallColor" not in pp:
            pp["wallColor"] = dict(DEFAULT_COLOR)
        # Add missing floorColor
        if "floorColor" not in pp:
            pp["floorColor"] = dict(DEFAULT_COLOR)

    # Fix schema version (ProcTHOR-10k has 0.0.1, THOR needs 1.0.0)
    md = house.get("metadata", {})
    if isinstance(md, dict):
        old_schema = md.get("schema", "")
        if str(old_schema) == "0.0.1":
            md["schema"] = "1.0.0"

    # Fix proceduralParameters special cases
    pp = house.get("proceduralParameters", {})
    if isinstance(pp, dict):
        # skyboxId must remain a plain string (not nested material)
        if "skyboxId" in pp and isinstance(pp["skyboxId"], str):
            pass  # keep as string
        # Fix lights - ensure position has all needed fields
        for light in pp.get("lights", []):
            if isinstance(light, dict):
                pos = light.get("position", {})
                if isinstance(pos, dict):
                    for axis in ["x", "y", "z"]:
                        if axis not in pos:
                            pos[axis] = 0.0

    # Fix room materials
    for room in house.get("rooms", []):
        for key in list(room.keys()):
            if "material" in key.lower():
                room[key] = fix_material(room[key])
            elif "color" in key.lower():
                room[key] = fix_color(room[key])
        # Add missing wallMaterial if only floorMaterial exists
        if "floorMaterial" in room and "wallMaterial" not in room:
            room["wallMaterial"] = {"name": "Drywall", "color": {"r": 0.9, "g": 0.9, "b": 0.9}}

    # Fix wall materials
    for wall in house.get("walls", []):
        if isinstance(wall, dict):
            for key in list(wall.keys()):
                if "material" in key.lower():
                    wall[key] = fix_material(wall[key])
                elif "color" in key.lower():
                    wall[key] = fix_color(wall[key])

    # Fix object materials
    for obj in house.get("objects", []):
        if isinstance(obj, dict):
            for key in list(obj.keys()):
                if "material" in key.lower():
                    obj[key] = fix_material(obj[key])
                elif "color" in key.lower():
                    obj[key] = fix_color(obj[key])

    # Fix window materials + holePolygon
    for win in house.get("windows", []):
        if isinstance(win, dict):
            for key in list(win.keys()):
                if "material" in key.lower():
                    win[key] = fix_material(win[key])
            # Generate holePolygon from boundingBox if missing
            if "holePolygon" not in win or not isinstance(win.get("holePolygon"), list) or len(win.get("holePolygon", [])) < 2:
                bb = win.get("boundingBox", {})
                bbmin = bb.get("min", {"x": 0, "y": 0, "z": 0})
                bbmax = bb.get("max", {"x": 0, "y": 0, "z": 0})
                win["holePolygon"] = [
                    {"x": float(bbmin.get("x", 0)), "y": float(bbmin.get("y", 0)), "z": float(bbmin.get("z", 0))},
                    {"x": float(bbmax.get("x", 0)), "y": float(bbmax.get("y", 0)), "z": float(bbmax.get("z", 0))}
                ]

    # Fix door materials + holePolygon
    for door in house.get("doors", []):
        if isinstance(door, dict):
            for key in list(door.keys()):
                if "material" in key.lower():
                    door[key] = fix_material(door[key])
            # Generate holePolygon from boundingBox if missing
            if "holePolygon" not in door or not isinstance(door.get("holePolygon"), list) or len(door.get("holePolygon", [])) < 2:
                bb = door.get("boundingBox", {})
                bbmin = bb.get("min", {"x": 0, "y": 0, "z": 0})
                bbmax = bb.get("max", {"x": 0, "y": 0, "z": 0})
                door["holePolygon"] = [
                    {"x": float(bbmin.get("x", 0)), "y": float(bbmin.get("y", 0)), "z": float(bbmin.get("z", 0))},
                    {"x": float(bbmax.get("x", 0)), "y": float(bbmax.get("y", 0)), "z": float(bbmax.get("z", 0))}
                ]

    return house


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python convert_procthor.py <input.json> <output.json>")
        sys.exit(1)

    with open(sys.argv[1]) as fh:
        d = json.load(fh)
    d = convert(d)
    with open(sys.argv[2], "w") as fh:
        json.dump(d, fh, indent=1)
    print(f"Converted: {sys.argv[1]} -> {sys.argv[2]}")
    print(f"  Rooms: {len(d.get('rooms',[]))}, Objects: {len(d.get('objects',[]))}")
    pp = d.get('proceduralParameters', {})
    print(f"  ceilingMaterial: {pp.get('ceilingMaterial','?')}")
    if d.get('rooms'):
        print(f"  room[0].floorMaterial: {d['rooms'][0].get('floorMaterial','?')}")
