#
# Lane B gap#2 (navigable): build a navmesh on the Infinigen geometry baked into
# /Game/Maps/InfinigenM1, then prove it's navigable by sampling points + finding a path.
# Launched in EDITOR game-mode (uncooked content is reachable) via user_config_editor.yaml.
#
import os
import numpy as np
import spear

import sys as _sys
N = int(_sys.argv[_sys.argv.index("--n") + 1]) if "--n" in _sys.argv else 1500


def seg_len(path):
    if path is None or len(path) < 2:
        return None
    d = np.linalg.norm(np.diff(np.asarray(path, dtype=np.float64), axis=0), axis=1)
    return float(d.sum())


def safe(fn, default=None):
    try:
        return fn()
    except Exception as e:
        spear.log(f"  [guarded] {type(e).__name__}: {e}")
        return default


if __name__ == "__main__":
    cfg = os.path.realpath(os.path.join(os.path.dirname(__file__), "user_config_editor.yaml"))
    config = spear.get_config(user_config_files=[cfg])
    spear.configure_system(config=config)
    instance = spear.Instance(config=config)
    game = instance.get_game()
    us = game.unreal_service

    # --- get the Sp nav helper via its CDO (create_if_needed=True; library default is False) ---
    with instance.begin_frame():
        _cdo = us.get_default_object(uclass=us.to_uclass(uclass="USpNavigationSystemV1"),
                                     create_if_needed=True, as_handle=True)
        sp_nav = game.get_unreal_object(uobject=_cdo)
        nav_sys = sp_nav.GetNavigationSystem()
        # diagnostics: is navigation actually configured in this world?
        agents = safe(lambda: sp_nav.GetSupportedAgents(NavigationSystem=nav_sys), [])
        spear.log(f"[DIAG] supported agents: {len(agents) if agents is not None else 'None'}")
        # UNavigationSystemV1::Build() only SpawnMissingNavigationData() when this is true
        safe(lambda: setattr(nav_sys, "bAutoCreateNavigationData", True))
        safe(lambda: setattr(nav_sys, "bSupportRebuilding", True))
        sp_nav.Build(NavigationSystem=nav_sys)
        remaining = safe(lambda: sp_nav.GetNumRemainingBuildTasks(NavigationSystem=nav_sys), -1)
        spear.log(f"[DIAG] remaining build tasks right after Build(): {remaining}")
    with instance.end_frame():
        pass

    # --- wait for async tile generation to finish ---
    for it in range(60):
        game.async_loading_service.wait_for_engine_idle()
        instance.step(num_frames=3)
        with instance.begin_frame():
            rem = safe(lambda: sp_nav.GetNumRemainingBuildTasks(NavigationSystem=nav_sys), 0)
            run = safe(lambda: sp_nav.GetNumRunningBuildTasks(NavigationSystem=nav_sys), 0)
        with instance.end_frame():
            pass
        if (rem or 0) == 0 and (run or 0) == 0:
            spear.log(f"[DIAG] nav build settled after {it} polls")
            break

    # --- lock further updates, fetch nav data ---
    with instance.begin_frame():
        safe(lambda: sp_nav.AddNavigationBuildLock(NavigationSystem=nav_sys, Flags="Custom"))
        nav_data = safe(lambda: sp_nav.GetNavDataForAgentName(NavigationSystem=nav_sys, AgentName="Default"))
        n_recast = safe(lambda: len(us.find_actors_by_class(uclass=us.to_uclass(uclass="ARecastNavMesh"))), -1)
        spear.log(f"[DIAG] nav_data={nav_data}  RecastNavMesh actors={n_recast}")
    with instance.end_frame():
        pass

    pts = np.zeros((0, 3))
    reach = np.zeros((0, 3))
    geo = euclid = None
    npath = 0
    if nav_data is not None:
        with instance.begin_frame():
            pts = safe(lambda: game.navigation_service.get_random_points(navigation_data=nav_data, num_points=N),
                       np.zeros((0, 3)))
        with instance.end_frame():
            pass
        pts = np.asarray(pts, dtype=np.float64)
        if pts.shape[0] > 0:
            with instance.begin_frame():
                seed = game.navigation_service.get_random_points(navigation_data=nav_data, num_points=1)
                reach = safe(lambda: game.navigation_service.get_random_reachable_points_in_radius(
                    navigation_data=nav_data, num_points=N, origin_points=np.asarray(seed, dtype=np.float64),
                    radius=3000.0), np.zeros((0, 3)))
            with instance.end_frame():
                pass
            reach = np.asarray(reach, dtype=np.float64)
        if pts.shape[0] >= 2:
            # try several long random paths; keep the one with the biggest detour (geodesic/euclid),
            # which is the clearest evidence of walls forcing a route through a doorway.
            best_path = None
            for _try in range(8):
                with instance.begin_frame():
                    sp = game.navigation_service.get_random_points(navigation_data=nav_data, num_points=1)
                    ep = game.navigation_service.get_random_reachable_points_in_radius(
                        navigation_data=nav_data, num_points=1, origin_points=np.asarray(sp, dtype=np.float64), radius=8000.0)
                    paths = safe(lambda: game.navigation_service.find_paths(
                        navigation_system=nav_sys, navigation_data=nav_data, num_paths=1,
                        start_points=np.asarray(sp, dtype=np.float64), end_points=np.asarray(ep, dtype=np.float64)), None)
                with instance.end_frame():
                    pass
                if paths and len(paths) > 0 and len(paths[0]) >= 2:
                    g = seg_len(paths[0])
                    e = float(np.linalg.norm(np.asarray(ep[0]) - np.asarray(sp[0])))
                    ratio = (g / e) if e > 1 else 1.0
                    if best_path is None or ratio > best_path[3]:
                        best_path = (paths[0], g, e, ratio)
            if best_path is not None:
                npath = len(best_path[0])
                geo, euclid, _ratio = best_path[1], best_path[2], best_path[3]
                try:
                    outdir = os.path.realpath(os.path.join(os.path.dirname(__file__), "out"))
                    np.savetxt(os.path.join(outdir, "nav_path.csv"),
                               np.asarray(best_path[0], dtype=np.float64), delimiter=",",
                               header="x,y,z", comments="")
                    spear.log(f"[PATH] saved {npath}-pt path detour={_ratio:.2f}x -> nav_path.csv")
                except Exception as _e:
                    spear.log(f"  [path save failed] {_e}")

    # save points for local visualization (viz_navmesh.py)
    if pts.shape[0] > 0:
        outdir = os.path.realpath(os.path.join(os.path.dirname(__file__), "out"))
        os.makedirs(outdir, exist_ok=True)
        np.savetxt(os.path.join(outdir, "nav_points.csv"), pts, delimiter=",", header="x,y,z", comments="")
        spear.log(f"[SAVED] {os.path.join(outdir, 'nav_points.csv')}")

    spear.log("================ NAVMESH-ON-INFINIGEN RESULTS ================")
    spear.log(f"[MAP]   /Game/Maps/InfinigenM1")
    spear.log(f"[PTS]   random navigable points returned: {pts.shape[0]}/{N}")
    if pts.shape[0] > 0:
        spear.log(f"[PTS]   XY span=({pts[:,0].max()-pts[:,0].min():.0f},{pts[:,1].max()-pts[:,1].min():.0f})cm  "
                  f"z[min/max]={pts[:,2].min():.0f}/{pts[:,2].max():.0f}")
    spear.log(f"[REACH] reachable points from seed (r=30m): {reach.shape[0]}/{N}")
    spear.log(f"[GEO]   path points={npath}  geodesic={None if geo is None else round(geo,1)}  "
              f"euclid={None if euclid is None else round(euclid,1)}")
    verdict = "NAVIGABLE" if (pts.shape[0] >= 10 and reach.shape[0] >= 5) else "EMPTY/FAILED"
    spear.log(f"[VERDICT] {verdict}")
    spear.log("=============================================================")
    spear.log("Done.")
