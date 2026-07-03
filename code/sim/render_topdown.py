#
# Top-down RGB + depth capture of the built Infinigen level (Steps 2/6). A top-down orthographic-ish
# camera makes world XY -> pixel a simple linear map, so navmesh/path overlay is exact. Saves
# rgb_<tag>.png, depth_<tag>.npy/.png, and camera_<tag>.json (center + coverage) for the overlay step.
#
# usage: python render_topdown.py --tag M1 --cx .. --cy .. --zf .. --halt .. [--fov 90]
#
import os, json, sys
import numpy as np
import cv2
import spear


def _arg(f, d):
    return sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d


TAG = _arg("--tag", "scene")
CX = float(_arg("--cx", "0")); CY = float(_arg("--cy", "0")); ZF = float(_arg("--zf", "0"))
HALT = float(_arg("--halt", "1000")); FOV = float(_arg("--fov", "90"))
W = H = 1024
OUT = os.environ.get(
    "NAVFORGE_OUT",
    os.path.realpath(os.path.join(os.path.dirname(__file__), "out")),
)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cfg = os.path.realpath(os.path.join(os.path.dirname(__file__), "user_config_editor.yaml"))
    config = spear.get_config(user_config_files=[cfg])
    spear.configure_system(config=config)
    instance = spear.Instance(config=config)
    game = instance.get_game()
    us = game.unreal_service

    # Ceilings are SEALED in the level (embodied realism). Rather than hide them (a runtime toggle that
    # corrupts the SPEAR frame protocol), place the ORTHOGRAPHIC camera JUST BELOW the ceiling: anything
    # above a down-looking ortho camera is behind it and not rendered, so the roof drops out for free
    # while floor+furniture+lower walls are captured. Ceilings sit at ~268cm(M1)/290cm(Multi) above the
    # floor; CEIL_CLEAR keeps us under the lowest of them.
    CEIL_CLEAR = float(_arg("--camz", "240"))
    cam_z = ZF + CEIL_CLEAR
    with instance.begin_frame():
        game.segmentation_service.initialize()
        cam_uclass = us.load_class(uclass="AActor", name="/SpContent/Blueprints/BP_CameraSensor.BP_CameraSensor_C")
        cam = us.spawn_actor(uclass=cam_uclass,
                             location={"X": CX, "Y": CY, "Z": cam_z},
                             rotation={"Pitch": -90.0, "Yaw": 0.0, "Roll": 0.0})
        rgb_c = us.get_component_by_name(actor=cam, component_name="DefaultSceneRoot.final_tone_curve_hdr_", uclass="USpSceneCaptureComponent2D")
        depth_c = us.get_component_by_name(actor=cam, component_name="DefaultSceneRoot.sp_depth_meters_", uclass="USpSceneCaptureComponent2D")
        comps = [rgb_c, depth_c]
        viewport_desc = game.rendering_service.get_current_viewport_desc()
        game.rendering_service.align_camera_with_viewport(camera_sensor=cam, camera_components=comps,
                                                          viewport_desc=viewport_desc, widths=[W, W], heights=[H, H])
        # ORTHOGRAPHIC top-down: world XY -> pixel is exactly linear with coverage = ortho_width,
        # independent of camera height/FOV (fixes the perspective scale ambiguity). No `unreal` module
        # in game mode -> set via attribute proxy; ProjectionType enum: 0=Perspective, 1=Orthographic.
        ow = 2.0 * HALT
        for c in comps:
            try:
                c.ProjectionType = "Orthographic"   # enum NAME (numeric 1 fails SPEAR's json import)
                c.OrthoWidth = ow
            except Exception as _e:
                spear.log(f"  [ortho set failed] {_e}")
        for c in comps:
            c.Initialize(); c.initialize_sp_funcs()
        # re-assert top-down pose AFTER align (align matched the viewport camera)
        try:
            cam.K2_SetActorLocationAndRotation(NewLocation={"X": CX, "Y": CY, "Z": cam_z},
                                               NewRotation={"Pitch": -90.0, "Yaw": 0.0, "Roll": 0.0},
                                               bSweep=False, bTeleport=True)
        except Exception as e:
            spear.log(f"  [pose reset failed] {e}")
    with instance.end_frame():
        pass

    game.async_loading_service.wait_for_engine_idle()
    instance.step(num_frames=4)

    with instance.begin_frame():
        pass
    with instance.end_frame():
        rgb = np.asarray(rgb_c.read_pixels()["arrays"]["data"])
        depth = np.asarray(depth_c.read_pixels()["arrays"]["data"])

    depth_ch = depth[:, :, 0].astype(np.float64)
    cv2.imwrite(os.path.join(OUT, f"rgb_{TAG}.png"), rgb[:, :, [0, 1, 2]])
    np.save(os.path.join(OUT, f"depth_{TAG}.npy"), depth_ch)
    dfin = depth_ch[np.isfinite(depth_ch)]
    lo, hi = (np.percentile(dfin, 2), np.percentile(dfin, 98)) if dfin.size else (0, 1)
    dn = np.clip((depth_ch - lo) / max(hi - lo, 1e-6), 0, 1)
    cv2.imwrite(os.path.join(OUT, f"depth_{TAG}.png"), cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    # orthographic: coverage half-width == HALT (ortho_width/2), exact linear world->pixel
    half = HALT
    with open(os.path.join(OUT, f"camera_{TAG}.json"), "w") as f:
        json.dump({"cx": CX, "cy": CY, "zf": ZF, "cam_z": cam_z, "half_cm": half,
                   "W": W, "H": H, "fov": FOV}, f)

    spear.log("================ TOPDOWN RENDER ================")
    spear.log(f"[TAG]   {TAG}")
    spear.log(f"[RGB]   shape={rgb.shape} min/max/mean={rgb.min()}/{rgb.max()}/{rgb.mean():.1f}")
    spear.log(f"[DEPTH] finite_frac={np.isfinite(depth_ch).mean():.3f} m[{lo:.2f},{hi:.2f}] "
              f"cover_half={half:.0f}cm (world x[{CX-half:.0f},{CX+half:.0f}] y[{CY-half:.0f},{CY+half:.0f}])")
    spear.log(f"[SAVED] rgb_{TAG}.png depth_{TAG}.png/.npy camera_{TAG}.json")
    spear.log("RENDER DONE")
