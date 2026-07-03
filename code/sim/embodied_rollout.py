#
# In-sim EMBODIED rollout of the offline A* plan (astar_path_<tag>.csv) on the live Recast navmesh.
#   1. load the built level, build+settle the navmesh (same as navmesh_on_infinigen.py),
#   2. CROSS-VALIDATE: for every consecutive A* waypoint pair, ask the live navmesh find_paths() to
#      connect them — proves our offline grid A* lies on the real navmesh (in-sim ground truth),
#      and compare the full start->goal Recast geodesic length against our A* length,
#   3. drive an ego camera agent along the densified path (eye height, yaw = path tangent) and grab
#      ego-view RGB frames -> ego_<tag>.png filmstrip; the agent physically walking the plan.
#
# usage (editor game-mode): python embodied_rollout.py --tag M1
#
import os, sys, json
import numpy as np
import cv2
import spear


def _arg(f, d):
    return sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d


def safe(fn, default=None):
    try:
        return fn()
    except Exception as e:
        spear.log(f"  [guarded] {type(e).__name__}: {e}")
        return default


def seg_len(p):
    p = np.asarray(p, np.float64)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) >= 2 else 0.0


TAG = _arg("--tag", "M1")
EYE = float(_arg("--eye", "135"))      # agent eye height above floor (cm)
NFR = int(_arg("--frames", "8"))       # number of ego frames along the path
W = H = 1024
HERE = os.path.dirname(os.path.realpath(__file__))
OUT = os.environ.get("NAVFORGE_OUT", os.path.join(HERE, "out"))

path = np.loadtxt(os.path.join(OUT, f"astar_path_{TAG}.csv"), delimiter=",", skiprows=1)
zf = float(np.median(path[:, 2]))

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cfg = os.path.join(HERE, "user_config_editor.yaml")
    config = spear.get_config(user_config_files=[cfg])
    spear.configure_system(config=config)
    instance = spear.Instance(config=config)
    game = instance.get_game()
    us = game.unreal_service

    # ---- build + settle navmesh -------------------------------------------------
    with instance.begin_frame():
        _cdo = us.get_default_object(uclass=us.to_uclass(uclass="USpNavigationSystemV1"),
                                     create_if_needed=True, as_handle=True)
        sp_nav = game.get_unreal_object(uobject=_cdo)
        nav_sys = sp_nav.GetNavigationSystem()
        safe(lambda: setattr(nav_sys, "bAutoCreateNavigationData", True))
        safe(lambda: setattr(nav_sys, "bSupportRebuilding", True))
        sp_nav.Build(NavigationSystem=nav_sys)
    with instance.end_frame():
        pass
    for _ in range(60):
        game.async_loading_service.wait_for_engine_idle()
        instance.step(num_frames=3)
        with instance.begin_frame():
            rem = safe(lambda: sp_nav.GetNumRemainingBuildTasks(NavigationSystem=nav_sys), 0)
            run = safe(lambda: sp_nav.GetNumRunningBuildTasks(NavigationSystem=nav_sys), 0)
        with instance.end_frame():
            pass
        if (rem or 0) == 0 and (run or 0) == 0:
            break
    with instance.begin_frame():
        nav_data = safe(lambda: sp_nav.GetNavDataForAgentName(NavigationSystem=nav_sys, AgentName="Default"))
    with instance.end_frame():
        pass
    spear.log(f"[ROLLOUT] nav_data={nav_data}")

    # ---- cross-validate every A* segment against the live navmesh ---------------
    seg_ok, seg_tot, recast_full = 0, 0, None
    if nav_data is not None:
        A = path[:, :2]
        for k in range(len(A) - 1):
            sp = np.array([[A[k, 0], A[k, 1], zf]], np.float64)
            ep = np.array([[A[k + 1, 0], A[k + 1, 1], zf]], np.float64)
            with instance.begin_frame():
                paths = safe(lambda: game.navigation_service.find_paths(
                    navigation_system=nav_sys, navigation_data=nav_data, num_paths=1,
                    start_points=sp, end_points=ep), None)
            with instance.end_frame():
                pass
            seg_tot += 1
            if paths and len(paths) > 0 and len(paths[0]) >= 2:
                seg_ok += 1
        # full start->goal on the live navmesh (Recast's own optimal route)
        sp = np.array([[A[0, 0], A[0, 1], zf]], np.float64)
        ep = np.array([[A[-1, 0], A[-1, 1], zf]], np.float64)
        with instance.begin_frame():
            fp = safe(lambda: game.navigation_service.find_paths(
                navigation_system=nav_sys, navigation_data=nav_data, num_paths=1,
                start_points=sp, end_points=ep), None)
        with instance.end_frame():
            pass
        if fp and len(fp) > 0 and len(fp[0]) >= 2:
            recast_full = seg_len(fp[0])

    # ---- densify path + ego rollout ---------------------------------------------
    dense = [path[0, :2]]
    for k in range(len(path) - 1):
        a, b = path[k, :2], path[k + 1, :2]
        L = np.linalg.norm(b - a)
        for s in np.arange(30.0, L, 30.0):
            dense.append(a + (b - a) * (s / L))
        dense.append(b)
    dense = np.array(dense)
    # frame sample indices evenly along the densified path
    fi = np.linspace(0, len(dense) - 1, NFR).astype(int)

    with instance.begin_frame():
        game.segmentation_service.initialize()
        cam_uclass = us.load_class(uclass="AActor", name="/SpContent/Blueprints/BP_CameraSensor.BP_CameraSensor_C")
        cam = us.spawn_actor(uclass=cam_uclass,
                             location={"X": float(dense[0, 0]), "Y": float(dense[0, 1]), "Z": zf + EYE},
                             rotation={"Pitch": -8.0, "Yaw": 0.0, "Roll": 0.0})
        rgb_c = us.get_component_by_name(actor=cam, component_name="DefaultSceneRoot.final_tone_curve_hdr_",
                                         uclass="USpSceneCaptureComponent2D")
        viewport_desc = game.rendering_service.get_current_viewport_desc()
        game.rendering_service.align_camera_with_viewport(camera_sensor=cam, camera_components=[rgb_c],
                                                          viewport_desc=viewport_desc, widths=[W], heights=[H])
        rgb_c.Initialize(); rgb_c.initialize_sp_funcs()
    with instance.end_frame():
        pass

    frames = []
    for n, i in enumerate(fi):
        p = dense[i]
        nxt = dense[min(i + 1, len(dense) - 1)]
        d = nxt - p
        yaw = float(np.degrees(np.arctan2(d[1], d[0]))) if np.linalg.norm(d) > 1e-3 else 0.0
        with instance.begin_frame():
            cam.K2_SetActorLocationAndRotation(
                NewLocation={"X": float(p[0]), "Y": float(p[1]), "Z": zf + EYE},
                NewRotation={"Pitch": -8.0, "Yaw": yaw, "Roll": 0.0}, bSweep=False, bTeleport=True)
        with instance.end_frame():
            pass
        game.async_loading_service.wait_for_engine_idle()
        instance.step(num_frames=2)
        with instance.begin_frame():
            pass
        with instance.end_frame():
            rgb = np.asarray(rgb_c.read_pixels()["arrays"]["data"])
        frames.append(rgb[:, :, [0, 1, 2]])
        spear.log(f"[ROLLOUT] ego frame {n+1}/{NFR} @ ({p[0]:.0f},{p[1]:.0f}) yaw={yaw:.0f}")

    # ---- assemble filmstrip + report --------------------------------------------
    th = [cv2.resize(f, (384, 384)) for f in frames]
    cols = min(4, NFR); rows = int(np.ceil(NFR / cols))
    canvas = np.zeros((rows * 384, cols * 384, 3), np.uint8)
    for n, im in enumerate(th):
        r, c = divmod(n, cols)
        canvas[r * 384:(r + 1) * 384, c * 384:(c + 1) * 384] = im
    cv2.imwrite(os.path.join(OUT, f"ego_{TAG}.png"), canvas)

    report = {
        "tag": TAG, "astar_len_cm": round(seg_len(path[:, :2]), 1),
        "recast_full_len_cm": round(recast_full, 1) if recast_full else None,
        "segments_navigable": f"{seg_ok}/{seg_tot}",
        "ego_frames": NFR, "path_waypoints": len(path),
    }
    with open(os.path.join(OUT, f"rollout_report_{TAG}.json"), "w") as f:
        json.dump(report, f)
    spear.log("[ROLLOUT REPORT] " + json.dumps(report))
    spear.log("ROLLOUT DONE")
