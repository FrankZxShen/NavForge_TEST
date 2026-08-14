#
# Lane B gap#2 (navigable): bake an Infinigen USD into a UE Level that HAS working navigation
# bootstrap, so a SPEAR game instance can build a navmesh on the Infinigen geometry.
#
# Strategy: a fresh new_level never bootstraps nav data (RecastNavMesh is auto-removed at load and
# runtime Build() won't spawn it). So we DUPLICATE a known-good SPEAR scene (debug_0000: already
# ships a registered NavMeshBoundsVolume + RecastNavMesh + WorldSettings), strip its debug geometry,
# drop in the Infinigen geometry, and resize the existing (already-registered) nav bounds volume.
#
# Run via: tools/run_editor_script.py --launch-mode full --render-offscreen --script <abs>
#
import sys
import unreal


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


USD_PATH = _arg("--usd", "/PATH/TO/infinigen/outputs/<scene>/export_scene.blend/export_scene.usdc")
TEMPLATE = "/Game/SPEAR/Scenes/debug_0000/Maps/debug_0000"
LEVEL_PATH = _arg("--level", "/Game/Maps/InfinigenM1")
DEST = _arg("--dest", "/Game/Infinigen/M1_level")
WALLS_CSV = _arg("--walls", "")  # wall_boxes_<tag>.csv (UE cm) from extract_walls.py; "" -> no walls
FURN_CSV = _arg("--furniture", "")  # furniture_obst_<tag>.csv (UE cm) of SOLID furniture footprints
LIGHT_LM = float(_arg("--lightlm", "1200"))  # per-room ceiling-light intensity (lumens, realistic bulb)
HIDE_CEILING = "--hide-ceiling" in sys.argv  # default OFF: keep ceilings SEALED for embodied realism;
#                                              render_topdown hides them transiently for the bird's-eye

log = unreal.log
logw = unreal.log_warning
loge = unreal.log_error


def hdr(s):
    log("================ %s ================" % s)


eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)

# ---- 1. the map (a duplicate of debug_0000) is already loaded via --map at startup ----
hdr("1. edit level loaded via --map")
try:
    w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    log("  current world: %s" % (w.get_name() if w else None))
except Exception as e:
    logw("  world read failed: %s" % e)

# ---- 1b. neutralize the template's debug geometry (deleting SPEAR actors trips a StableName
#          assertion, so instead disable collision + nav-relevance and shove them far away, so ONLY
#          the Infinigen geometry contributes to the navmesh) ----
hdr("1b. neutralize template geometry (no delete)")
neutralized = 0
for a in list(eas.get_all_level_actors()):
    if a.get_class().get_name() != "StaticMeshActor":
        continue
    try:
        for c in a.get_components_by_class(unreal.StaticMeshComponent):
            c.set_editor_property("can_ever_affect_navigation", False)
            c.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        a.set_actor_location(unreal.Vector(0.0, 0.0, -50000.0), False, False)
        neutralized += 1
    except Exception as e:
        logw("  neutralize failed: %s" % e)
log("  neutralized %d template StaticMeshActors (nav-off, collision-off, moved to z=-50000)" % neutralized)
kept = {}
for a in eas.get_all_level_actors():
    cn = a.get_class().get_name()
    kept[cn] = kept.get(cn, 0) + 1
log("  actors by class: %s" % dict(sorted(kept.items(), key=lambda x: -x[1])))

# ---- 2. import USD as ACTORS into this level ----
hdr("2. import USD as actors")
task = unreal.AssetImportTask()
task.set_editor_property("filename", USD_PATH)
task.set_editor_property("destination_path", DEST)
task.set_editor_property("automated", True)
task.set_editor_property("replace_existing", True)
task.set_editor_property("save", True)
# UE 5.5: UsdStageImportOptions removed (USDImporter deprecated).
# Try to get options via Interchange or fall back to no explicit options.
try:
    # UE 5.5+ Interchange-based import
    opt = None
    if hasattr(unreal, "InterchangeImportAssetTask"):
        # Use the Interchange pipeline (UE 5.5+)
        log("  using InterchangeImportAssetTask")
        task = unreal.InterchangeImportAssetTask()
        task.set_editor_property("filename", USD_PATH)
        task.set_editor_property("destination_path", DEST)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
    elif hasattr(unreal, "UsdStageImportOptions"):
        opt = unreal.UsdStageImportOptions()
        for attr, val in [("import_actors", True), ("import_geometry", True),
                          ("import_materials", True), ("import_at_specific_time_code", False)]:
            if hasattr(opt, attr):
                try: opt.set_editor_property(attr, val)
                except Exception as e: logw("   opt.%s set: %s" % (attr, e))
        task.set_editor_property("options", opt)
except Exception as e:
    logw("  options setup: %s" % e)
try:
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    log("  import_asset_tasks returned")
except Exception as e:
    loge("  import raised: %s" % e)

# Classify sm-carrying actors: Infinigen geometry imports under a 'World' root and uses SM_*Factory*
# mesh names; debug_0000's leftover props (Cube/Sphere/MaterialSphere) and camera actors are generic
# AActors too (so the StaticMeshActor filter missed them) and MUST be neutralized or they pollute the
# navmesh. Keep only Infinigen; disable collision+nav on everything else and park it at z=-50000.
def _mesh_names(comps):
    ns = []
    for c in comps:
        try:
            sm = c.get_editor_property("static_mesh")
            if sm:
                ns.append(sm.get_name())
        except Exception:
            pass
    return ns


def _is_infinigen(names):
    return any(n.startswith("SM_") and "Factory" in n for n in names)


sm_actors = []
junk = 0
for a in eas.get_all_level_actors():
    if a.get_class().get_name() == "StaticMeshActor":
        continue
    comps = a.get_components_by_class(unreal.StaticMeshComponent)
    if not comps or len(comps) == 0:
        continue
    names = _mesh_names(comps)
    if _is_infinigen(names):
        sm_actors.append((a, comps))
    else:
        for c in comps:
            try:
                c.set_editor_property("can_ever_affect_navigation", False)
                c.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            except Exception:
                pass
        try:
            a.set_actor_location(unreal.Vector(0.0, 0.0, -50000.0), False, False)
        except Exception:
            pass
        junk += 1
log("  Infinigen actors=%d  neutralized non-Infinigen sm-actors=%d" % (len(sm_actors), junk))

# ---- 3. collision so furniture becomes a real navmesh obstacle ----
# Probe finding: USD-imported meshes have nav_collision=None AND empty agg_geom -> invisible to Recast
# (complex-as-simple contributes nothing without a NavCollision). Fix: generate SIMPLE convex-hull
# collision on compact FURNITURE meshes (SM_*Factory) so the nav builder exports them as obstacles.
# Room-shell meshes (bedroom_*_wall/floor/ceiling) are thin shells whose convex hull would fill the
# whole room, so we skip them (the ground slab supplies the floor; walls-as-separators is future work).
hdr("3. collision setup (convex furniture obstacles)")
sme = None
for getter in (lambda: unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem),):
    try:
        sme = getter()
        break
    except Exception:
        pass

FLAT = ("floor", "rug", "carpet", "wallart", "curtain", "blanket", "towel", "ceiling", "window", "painting")
n_comp = 0
n_ceiling_hidden = 0
meshes_done = set()
furniture_meshes = []
furniture_boxes = []  # (cx,cy,cz,dx,dy,dz) world-space footprints for visualization
for a, comps in sm_actors:
    for c in comps:
        n_comp += 1
        try:
            c.set_editor_property("can_ever_affect_navigation", True)
            c.set_collision_enabled(unreal.CollisionEnabled.QUERY_AND_PHYSICS)
            c.set_collision_profile_name("BlockAll")
        except Exception:
            pass
        try:
            sm = c.get_editor_property("static_mesh")
            if not sm:
                continue
            nm = sm.get_name()
            low = nm.lower()
            # ceilings stay SEALED by default (embodied ego needs real closed rooms). We TAG every
            # ceiling actor "sp_ceiling" so render_topdown.py can hide them transiently for the
            # bird's-eye capture; only --hide-ceiling hides them in the persisted level. (Bug 2)
            if ("ceiling" in low or "roof" in low) and "factory" not in low:
                # tag the COMPONENT (the USD scene is one actor with many components, so tagging the
                # actor would flag everything). render_topdown hides only sp_ceiling components.
                try:
                    ctags = [str(t) for t in c.get_editor_property("component_tags")]
                    if "sp_ceiling" not in ctags:
                        c.set_editor_property("component_tags", ctags + ["sp_ceiling"])
                except Exception:
                    pass
                if HIDE_CEILING:
                    for pn in ("visible", "hidden_in_game"):
                        try:
                            c.set_editor_property(pn, False if pn == "visible" else True)
                        except Exception:
                            pass
                    n_ceiling_hidden += 1
            is_furniture = ("factory" in low) and not any(k in low for k in FLAT)
            if is_furniture:
                # record this placed instance's world footprint (loc + local bbox size)
                try:
                    loc = c.get_world_location()
                    bb = sm.get_bounding_box()
                    dx = bb.max.x - bb.min.x
                    dy = bb.max.y - bb.min.y
                    dz = bb.max.z - bb.min.z
                    furniture_boxes.append((loc.x, loc.y, loc.z, dx, dy, dz))
                except Exception:
                    pass
            if nm in meshes_done:
                continue
            meshes_done.add(nm)
            if is_furniture:
                furniture_meshes.append(sm)
            else:
                bs = sm.get_editor_property("body_setup")
                if bs:
                    bs.set_editor_property("collision_trace_flag",
                                           unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        except Exception:
            pass

# bulk convex decomposition -> simple collision Recast exports as obstacles
made = 0
if sme is not None and furniture_meshes:
    for sm in furniture_meshes:
        try:
            sme.set_convex_decomposition_collisions(sm, 8, 24, 100000)  # hull_count, max_verts, precision
            bs = sm.get_editor_property("body_setup")
            if bs:
                bs.set_editor_property("collision_trace_flag",
                                       unreal.CollisionTraceFlag.CTF_USE_SIMPLE_AND_COMPLEX)
            made += 1
        except Exception as e:
            if made < 3:
                logw("  convex decomp failed on %s: %s" % (sm.get_name(), e))
log("  %d SM comps; furniture meshes=%d convex-collided=%d; shells=%d; footprints=%d; ceilings_hidden=%d" %
    (n_comp, len(furniture_meshes), made, len(meshes_done) - len(furniture_meshes), len(furniture_boxes), n_ceiling_hidden))
# dump furniture footprints for the local visualization overlay
try:
    tag = DEST.rstrip("/").split("/")[-1]
    fpath = (os.environ.get("NAVFORGE_OUT","/tmp/navforge_out")+"/furniture_%s.csv") % tag
    import os as _os
    _os.makedirs(_os.path.dirname(fpath), exist_ok=True)
    with open(fpath, "w") as f:
        f.write("cx,cy,cz,dx,dy,dz\n")
        for b in furniture_boxes:
            f.write("%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n" % b)
    log("  wrote furniture footprints -> %s" % fpath)
except Exception as e:
    logw("  furniture csv failed: %s" % e)

# ---- 4. scene bounds from per-COMPONENT world locations (get_actor_bounds unions km-scale stray
#         prims in multi-room USDs). Component pivots are clean point samples; percentile rejects
#         outliers; the floor components give the true ground z. ----
hdr("4. scene bounds (component locations, floor-anchored)")


def pct(vals, p):
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


xs, ys, zs, floor_zs = [], [], [], []
floor_boxes = []  # (cx,cy,cz,dx,dy) UE-world footprints of the actual room-floor meshes
for a, comps in sm_actors:
    for c in comps:
        try:
            loc = c.get_world_location()
        except Exception:
            continue
        xs.append(loc.x)
        ys.append(loc.y)
        zs.append(loc.z)
        try:
            sm = c.get_editor_property("static_mesh")
            nm = sm.get_name().lower() if sm else ""
            # true room floor: name has 'floor' but is NOT a placed asset (e.g. FloorLampFactory)
            if sm and "floor" in nm and "factory" not in nm:
                floor_zs.append(loc.z)
                bb = sm.get_bounding_box()
                floor_boxes.append((loc.x, loc.y, loc.z,
                                    bb.max.x - bb.min.x, bb.max.y - bb.min.y))
        except Exception:
            pass
log("  sampled %d component locations, %d floor components" % (len(xs), len(floor_zs)))
if not xs:
    xs, ys, zs = [0.0], [0.0], [0.0]

# robust XY footprint (5th..95th pct), floor z from the floor components (fallback: low percentile)
sxmn, sxmx = pct(xs, 0.05), pct(xs, 0.95)
symn, symx = pct(ys, 0.05), pct(ys, 0.95)
if floor_zs:
    floor_z = pct(floor_zs, 0.5)  # median floor height
else:
    floor_z = pct(zs, 0.10)
log("  robust XY x[%.0f,%.0f] y[%.0f,%.0f]  floor_z=%.1f" % (sxmn, sxmx, symn, symx, floor_z))

# nav volume: room footprint + generous pad; z from just below floor up through a room's worth of height
pad = 250.0        # component pivots sit inside meshes -> pad out to real walls
# Nav volume height: keep it BELOW the wall/furniture box tops (~240-280cm) so Recast doesn't mesh
# their flat tops as unreachable walkable islands. ~1.8m clears the agent while excluding box tops.
ROOM_H = 180.0
mn = [sxmn - pad, symn - pad, floor_z - 40.0]
mx = [sxmx + pad, symx + pad, floor_z + ROOM_H]
center = [(mn[i] + mx[i]) / 2.0 for i in range(3)]
size = [max(mx[i] - mn[i], 200.0) for i in range(3)]
log("  NAV bounds min=%s max=%s" % ([round(v, 1) for v in mn], [round(v, 1) for v in mx]))
log("  NAV center=%s size=%s (cm)" % ([round(v, 1) for v in center], [round(v, 1) for v in size]))

# ---- 4b. guaranteed nav-ground: ONE thin collision slab PER room-floor mesh ----
# USD-imported render meshes don't expose usable complex-collision to Recast, so the Infinigen floor
# alone yields an empty navmesh. A single big padded slab (earlier approach) worked but placed ~80% of
# the navmesh in an empty border OUTSIDE the house. Instead we drop one thin slab per actual floor mesh,
# sized to that floor's footprint (+ small pad to bridge wall thickness). This confines the navmesh to
# the real room floors so furniture obstacles carve into a faithful, grounded per-room navmesh.
hdr("4b. per-floor ground collision slabs")
cube = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cube.Cube")
FPAD = 40.0  # cm, bridge wall thickness / doorways between adjacent room floors
n_slab = 0
if not floor_boxes:
    # fallback: single slab over the sampled footprint (keeps old behavior if no floor meshes found)
    floor_boxes = [((mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, floor_z,
                    mx[0] - mn[0], mx[1] - mn[1])]
for (fcx, fcy, fcz, fdx, fdy) in floor_boxes:
    try:
        gsx = max(fdx + 2 * FPAD, 50.0) / 100.0   # engine cube is 100uu
        gsy = max(fdy + 2 * FPAD, 50.0) / 100.0
        slab = eas.spawn_actor_from_object(cube, unreal.Vector(fcx, fcy, floor_z - 5.0))
        slab.set_actor_scale3d(unreal.Vector(gsx, gsy, 0.1))  # 10cm thick
        smc = slab.get_component_by_class(unreal.StaticMeshComponent)
        if smc:
            smc.set_editor_property("can_ever_affect_navigation", True)
            smc.set_collision_enabled(unreal.CollisionEnabled.QUERY_AND_PHYSICS)
            smc.set_collision_profile_name("BlockAll")
        n_slab += 1
    except Exception as e:
        loge("  floor slab failed at (%.0f,%.0f): %s" % (fcx, fcy, e))
log("  spawned %d per-floor slabs at z=%.1f (pad=%.0fcm)" % (n_slab, floor_z - 5.0, FPAD))

# ---- 4c. wall separators: tall thin box colliders rasterized from the real wall meshes ----
# extract_walls.py rasterizes wall-mesh triangles into an XY occupancy grid and merges it into thin
# boxes, so DOOR openings survive as gaps (a convex hull of the shell would fill them). We spawn each
# box as a floor-to-ceiling barrier that blocks navigation; the door gaps stay walkable -> rooms become
# separated but connected through doorways (rooms-by-doors).
hdr("4c. wall separators (rooms-by-doors)")
n_wall = 0
if WALLS_CSV:
    try:
        import os as _os2
        if _os2.path.exists(WALLS_CSV):
            with open(WALLS_CSV) as _wf:
                _hdr = _wf.readline()
                for line in _wf:
                    p = line.strip().split(",")
                    if len(p) < 6:
                        continue
                    wcx, wcy, wdx, wdy, wzmin, wzmax = map(float, p[:6])
                    H = max(wzmax - wzmin, 240.0)  # floor->ceiling barrier
                    try:
                        # enforce >=22cm thickness so Recast voxelization (cell ~19cm) can't leak
                        # through a thin wall; doors are ~80cm gaps so this won't close them.
                        wb = eas.spawn_actor_from_object(cube, unreal.Vector(wcx, wcy, floor_z + H / 2.0))
                        wb.set_actor_scale3d(unreal.Vector(max(wdx, 22.0) / 100.0, max(wdy, 22.0) / 100.0, H / 100.0))
                        wc = wb.get_component_by_class(unreal.StaticMeshComponent)
                        if wc:
                            wc.set_editor_property("can_ever_affect_navigation", True)
                            wc.set_collision_enabled(unreal.CollisionEnabled.QUERY_AND_PHYSICS)
                            wc.set_collision_profile_name("BlockAll")
                        n_wall += 1
                    except Exception as e:
                        if n_wall < 3:
                            logw("  wall box failed: %s" % e)
            log("  spawned %d wall-separator boxes from %s" % (n_wall, WALLS_CSV))
        else:
            logw("  WALLS_CSV not found: %s" % WALLS_CSV)
    except Exception as e:
        loge("  wall separators failed: %s" % e)
else:
    log("  no --walls given; skipping wall separators")

# ---- 4d. SOLID furniture obstacles (Bug 1 fix) ----
# The per-mesh convex DECOMPOSITION (section 3) preserves the concave gap UNDER beds/desks, so Recast
# (which lets an agent pass beneath an overhang with floor clearance) meshed the floor under furniture
# and A* routed straight through it. Here we spawn ONE SOLID box per floor-contacting furniture item,
# spanning floor -> item top with NO gap, so Recast carves the full footprint. Flat, walkable items
# (rugs/mats/blankets) and elevated decor are excluded upstream by furniture_obst_<tag>.csv.
hdr("4d. solid furniture obstacles (Bug 1)")
n_furn = 0
if FURN_CSV:
    try:
        import os as _os3
        if _os3.path.exists(FURN_CSV):
            with open(FURN_CSV) as _ff:
                _ff.readline()
                for line in _ff:
                    p = line.strip().split(",")
                    if len(p) < 6:
                        continue
                    fcx, fcy, fdx, fdy, fzmin, fzmax = map(float, p[:6])
                    # span floor -> ABOVE the nav volume top (floor+ROOM_H) so Recast never meshes the
                    # box's flat top as a walkable island (same fix as the wall boxes). The box is
                    # invisible; only its floor-contacting footprint carves the navmesh.
                    H = ROOM_H + 60.0
                    try:
                        # bottom is pushed 40cm BELOW the floor slab so the box definitively OCCLUDES the
                        # floor voxels (a box whose bottom merely meets the slab top can be read by Recast
                        # as "standing on" the floor, leaving it walkable). Top stays above the nav volume.
                        fb = eas.spawn_actor_from_object(cube, unreal.Vector(fcx, fcy, floor_z - 40.0 + H / 2.0))
                        fb.set_actor_scale3d(unreal.Vector(max(fdx, 10.0) / 100.0, max(fdy, 10.0) / 100.0, H / 100.0))
                        fc = fb.get_component_by_class(unreal.StaticMeshComponent)
                        if fc:
                            # NB: visible=False silently strips nav-relevance from the box (verified:
                            # walls carve, visible=False furniture didn't). only_owner_see is a pure
                            # RENDER filter (no owner -> invisible to every camera/scene-capture) that
                            # leaves collision + navigation intact. Set nav-relevance LAST.
                            fc.set_editor_property("only_owner_see", True)
                            fc.set_collision_enabled(unreal.CollisionEnabled.QUERY_AND_PHYSICS)
                            fc.set_collision_profile_name("BlockAll")
                            fc.set_editor_property("can_ever_affect_navigation", True)
                        n_furn += 1
                    except Exception as e:
                        if n_furn < 3:
                            logw("  furniture box failed: %s" % e)
            log("  spawned %d solid furniture obstacle boxes from %s" % (n_furn, FURN_CSV))
        else:
            logw("  FURN_CSV not found: %s" % FURN_CSV)
    except Exception as e:
        loge("  furniture obstacles failed: %s" % e)
else:
    log("  no --furniture given; skipping furniture obstacles")

# ---- 4e. interior lighting (Bug 2: realistic, not flat/over-bright) ----
# The project renders with Lumen GI + ray-traced reflections (DefaultEngine.ini), so realism comes
# from SHADOW-casting lights + GI bounce, NOT from cranking intensity. Two earlier defects:
#   * flat/"cartoonish" look  <- cast_shadows=False gave shadowless, depth-less lighting;
#   * over-bright/blown floor  <- excessive lumens (2600) directly above a light floor.
# Fix: one SOFT, SHADOW-casting ceiling light per room at a realistic ~1200 lm and warm-white color
# temperature, plus a real-time-capture sky light for ambient fill so shadows aren't crushed to black.
# The ceiling MESH and its (opaque Infinigen) MATERIAL are left completely untouched — no
# transparent/reflective ceiling trick; the top-down camera is simply positioned below the ceiling.
hdr("4e. interior lighting")
n_light = 0
for (fcx, fcy, fcz, fdx, fdy) in floor_boxes:
    try:
        lz = floor_z + ROOM_H + 70.0                       # near the ceiling, ABOVE the top-down camera
        la = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.PointLight, unreal.Vector(fcx, fcy, lz))
        lc = la.get_component_by_class(unreal.PointLightComponent)
        if lc:
            lc.set_editor_property("intensity_units", unreal.LightUnits.LUMENS)
            lc.set_editor_property("intensity", LIGHT_LM)
            lc.set_editor_property("attenuation_radius", max(fdx, fdy) * 1.4 + 500.0)
            for pn, pv in (("source_radius", 30.0), ("soft_source_radius", 30.0),   # soft area-like light
                           ("use_temperature", True), ("temperature", 5000.0),      # warm-white indoor
                           ("cast_shadows", True)):                                 # realistic depth (Lumen)
                try:
                    lc.set_editor_property(pn, pv)
                except Exception:
                    pass
        n_light += 1
    except Exception as e:
        if n_light < 3:
            logw("  point light failed: %s" % e)
# sky light: ambient fill (real-time capture of the scene) so shadowed corners aren't pure black
try:
    sky = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(fcx, fcy, floor_z + ROOM_H))
    skc = sky.get_component_by_class(unreal.SkyLightComponent)
    if skc:
        for pn, pv in (("real_time_capture", True), ("intensity", 1.5)):
            try:
                skc.set_editor_property(pn, pv)
            except Exception:
                pass
except Exception as e:
    logw("  skylight failed: %s" % e)
log("  spawned %d room point lights (shadowed, %.0flm, 5000K) + 1 skylight" % (n_light, LIGHT_LM))

# ---- 5. resize the EXISTING (registered) NavMeshBoundsVolume to cover the Infinigen scene ----
hdr("5. resize template NavMeshBoundsVolume")
navvols = [a for a in eas.get_all_level_actors() if a.get_class().get_name() == "NavMeshBoundsVolume"]
recasts = [a for a in eas.get_all_level_actors() if a.get_class().get_name() == "RecastNavMesh"]
log("  template NavMeshBoundsVolume=%d  RecastNavMesh=%d" % (len(navvols), len(recasts)))
# The template's baked navmesh is Static -> runtime Build() is a 0.00s no-op and we'd only be reading
# debug_0000's STALE baked tiles. Force Dynamic so the game-side Build() actually regenerates tiles
# from the *current* (Infinigen) collision geometry.
for rc in recasts:
    try:
        rc.set_editor_property("runtime_generation", unreal.RuntimeGenerationType.DYNAMIC)
        log("  set RecastNavMesh %s runtime_generation=DYNAMIC" % rc.get_name())
    except Exception as e:
        logw("  set runtime_generation failed: %s" % e)
    # (cell_size is protected in UE5.5; wall boxes are inflated to >=22cm so default voxels can't leak)
for i, nvol in enumerate(navvols):
    try:
        o, e = nvol.get_actor_bounds(only_colliding_components=False)
        base = [max(e.x, 1.0), max(e.y, 1.0), max(e.z, 1.0)]  # current half-extents
        # current scale so we can compute target scale = target_half_ext / (half_ext / current_scale)
        sc = nvol.get_actor_scale3d()
        unit_half = [base[0] / max(sc.x, 1e-3), base[1] / max(sc.y, 1e-3), base[2] / max(sc.z, 1e-3)]
        target_scale = [size[0] / 2.0 / unit_half[0], size[1] / 2.0 / unit_half[1], size[2] / 2.0 / unit_half[2]]
        if i == 0:
            nvol.set_actor_location(unreal.Vector(center[0], center[1], center[2]), False, False)
            nvol.set_actor_scale3d(unreal.Vector(*target_scale))
            o2, e2 = nvol.get_actor_bounds(only_colliding_components=False)
            log("  resized vol#0 -> origin=(%.0f,%.0f,%.0f) ext=(%.0f,%.0f,%.0f)" %
                (o2.x, o2.y, o2.z, e2.x, e2.y, e2.z))
        else:
            # extra template nav volumes (from debug shapes) -> shrink out of the way
            nvol.set_actor_scale3d(unreal.Vector(0.01, 0.01, 0.01))
    except Exception as ex:
        logw("  vol#%d resize failed: %s" % (i, ex))

# ---- 6. save ----
hdr("6. save level + content")
try:
    unreal.EditorLoadingAndSavingUtils.save_current_level()
except Exception as e:
    logw("  save_current_level failed: %s" % e)
try:
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
    log("  save_dirty_packages(map+content) OK")
except Exception as e:
    loge("  save_dirty_packages failed: %s" % e)

hdr("BUILD LEVEL DONE")
log("LEVEL_PATH=%s  sm_actors=%d  sm_comps=%d  navvols=%d  recasts=%d" %
    (LEVEL_PATH, len(sm_actors), n_comp, len(navvols), len(recasts)))
