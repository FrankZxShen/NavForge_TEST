#
# ue_bridge.py — UE5/SPEAR bridge implementing the ue-bridge-contract (2026-06-25) SimEnv surface,
# so the Exp-A analysis stack (sample_branches / probe_with_rollback / compute_* / analyze) can run
# on NavForge (Infinigen -> UE) worlds with the SAME method signatures as the Habitat sage_bridge.
#
# It wraps the primitives already validated in W26 (EXP-005*):
#   * Recast navmesh build + sampling + find_paths (grounded reachability / geodesic truth)
#   * BP_CameraSensor RGB + depth(meters) + object-id passes (+ segmentation_service descs)
#
# Frame convention (self-consistent; handedness absorbed here so external semantics stay stable):
#   positions : METERS, [x, y, z], UE world axes (x,y horizontal, z up).  UE native is cm -> /100 here.
#   angle     : RADIANS, yaw about +z, 0 = +x, increasing toward +y.  get_observation points the camera
#               along (cos a, sin a); step_toward derives new angle = atan2(dy, dx).  Consistent across
#               get_observation / step_toward / multiview.  Internally yaw_deg = degrees(angle).
#   depth     : METERS, forward positive (SPEAR sp_depth_meters_).
#   cam_pose  : 4x4 world matrix (meters).
#
# usage (spear-env, VK_ICD set, a built InfinigenM1 level loaded via user_config_editor.yaml):
#   python ue_bridge.py --tag M1            # runs the unit self-test (acceptance §4 of the contract)
#
import os, sys, json, math
import numpy as np
import spear

CM = 100.0                    # cm per meter
EYE = 1.35                    # agent eye height (m)
HERE = os.path.dirname(os.path.realpath(__file__))
_DEF_CFG = os.environ.get("SPEAR_USER_CONFIG",
                          "/PATH/TO/spear/examples/lane_b_validate/user_config_editor.yaml")
_DEF_OUT = os.environ.get("NAVFORGE_OUT",
                          "/PATH/TO/NAVFORGE_OUT")


def _guard(fn, default=None):
    try:
        return fn()
    except Exception as e:
        spear.log(f"  [guarded] {type(e).__name__}: {e}")
        return default


def _seg_len_cm(path_cm):
    p = np.asarray(path_cm, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) >= 2 else 0.0


class _Pathfinder:
    """Contract accesses env.pathfinder.get_random_navigable_point()."""
    def __init__(self, env):
        self._env = env

    def get_random_navigable_point(self):
        return self._env.sample_navigable_point()


class SimEnv:
    # ---------------------------------------------------------------- lifecycle
    def __init__(self, scene_id="M1", cfg=None):
        self.scene_id = scene_id
        cfg = cfg or {}
        self._cfg_path = cfg.get("user_config", _DEF_CFG)
        self._out = cfg.get("out_dir", _DEF_OUT)
        self._W = self._H = int(cfg.get("img_wh", 512))
        self._hfov = float(cfg.get("hfov_deg", 90.0))
        self._pool_n = int(cfg.get("nav_pool", 3000))

        config = spear.get_config(user_config_files=[self._cfg_path])
        spear.configure_system(config=config)
        self._instance = spear.Instance(config=config)
        self._game = self._instance.get_game()
        self._us = self._game.unreal_service

        self._build_navmesh()
        self._nav_pool = self._sample_pool(self._pool_n)             # (N,3) cm, for snap/sampling
        assert self._nav_pool.shape[0] > 0, "empty navmesh"
        self._floor_z_cm = float(np.median(self._nav_pool[:, 2]))
        self._spawn_camera()
        self.pathfinder = _Pathfinder(self)
        self._agent = (self.sample_navigable_point(), 0.0)          # (pos[m], angle[rad])
        self._sem_registry = None
        spear.log(f"[SimEnv] scene={scene_id} navpool={self._nav_pool.shape[0]} floor_z={self._floor_z_cm:.1f}cm")

    def _build_navmesh(self):
        us = self._us
        with self._instance.begin_frame():
            cdo = us.get_default_object(uclass=us.to_uclass(uclass="USpNavigationSystemV1"),
                                        create_if_needed=True, as_handle=True)
            self._sp_nav = self._game.get_unreal_object(uobject=cdo)
            self._nav_sys = self._sp_nav.GetNavigationSystem()
            _guard(lambda: setattr(self._nav_sys, "bAutoCreateNavigationData", True))
            _guard(lambda: setattr(self._nav_sys, "bSupportRebuilding", True))
            self._sp_nav.Build(NavigationSystem=self._nav_sys)
        with self._instance.end_frame():
            pass
        for _ in range(60):
            self._game.async_loading_service.wait_for_engine_idle()
            self._instance.step(num_frames=3)
            with self._instance.begin_frame():
                rem = _guard(lambda: self._sp_nav.GetNumRemainingBuildTasks(NavigationSystem=self._nav_sys), 0)
                run = _guard(lambda: self._sp_nav.GetNumRunningBuildTasks(NavigationSystem=self._nav_sys), 0)
            with self._instance.end_frame():
                pass
            if (rem or 0) == 0 and (run or 0) == 0:
                break
        with self._instance.begin_frame():
            _guard(lambda: self._sp_nav.AddNavigationBuildLock(NavigationSystem=self._nav_sys, Flags="Custom"))
            self._nav_data = _guard(lambda: self._sp_nav.GetNavDataForAgentName(
                NavigationSystem=self._nav_sys, AgentName="Default"))
        with self._instance.end_frame():
            pass
        assert self._nav_data is not None, "navmesh build failed (nav_data=None)"

    def _sample_pool(self, n):
        with self._instance.begin_frame():
            pts = _guard(lambda: self._game.navigation_service.get_random_points(
                navigation_data=self._nav_data, num_points=n), np.zeros((0, 3)))
        with self._instance.end_frame():
            pass
        return np.asarray(pts, dtype=np.float64)

    def _spawn_camera(self):
        us = self._us
        with self._instance.begin_frame():
            _guard(lambda: self._game.segmentation_service.initialize())   # same frame as spawn (works)
            uclass = us.load_class(uclass="AActor",
                                   name="/SpContent/Blueprints/BP_CameraSensor.BP_CameraSensor_C")
            self._cam = us.spawn_actor(uclass=uclass, location={"X": 0.0, "Y": 0.0, "Z": self._floor_z_cm + EYE * CM},
                                       rotation={"Pitch": 0.0, "Yaw": 0.0, "Roll": 0.0})
            self._rgb_c = us.get_component_by_name(actor=self._cam, uclass="USpSceneCaptureComponent2D",
                                                   component_name="DefaultSceneRoot.final_tone_curve_hdr_")
            self._dep_c = us.get_component_by_name(actor=self._cam, uclass="USpSceneCaptureComponent2D",
                                                   component_name="DefaultSceneRoot.sp_depth_meters_")
            self._seg_c = us.get_component_by_name(actor=self._cam, uclass="USpSceneCaptureComponent2D",
                                                   component_name="DefaultSceneRoot.sp_object_ids_uint8_")
            comps = [self._rgb_c, self._dep_c, self._seg_c]
            vp = self._game.rendering_service.get_current_viewport_desc()
            self._game.rendering_service.align_camera_with_viewport(
                camera_sensor=self._cam, camera_components=comps, viewport_desc=vp,
                widths=[self._W] * 3, heights=[self._H] * 3)
            for c in comps:
                c.Initialize(); c.initialize_sp_funcs()
        with self._instance.end_frame():
            pass

    def close(self):
        _guard(lambda: self._instance.close())

    # ---------------------------------------------------------------- navmesh (grounded truth)
    @property
    def floor_height(self):
        return self._floor_z_cm / CM

    def sample_navigable_point(self):
        p = self._nav_pool
        near = p[np.abs(p[:, 2] - self._floor_z_cm) < 80.0]      # current floor only
        pool = near if len(near) else p
        return (pool[np.random.randint(len(pool))] / CM).tolist()

    OFFNAV_CM = 60.0                                # endpoint farther than this from navmesh -> off-mesh

    def _nearest_idx(self, pos):                    # -> (pool index, distance in cm)
        q = np.asarray(pos, dtype=np.float64) * CM
        d = np.linalg.norm(self._nav_pool - q, axis=1)
        i = int(np.argmin(d))
        return i, float(d[i])

    def snap_point(self, pos):
        i, _ = self._nearest_idx(pos)
        return (self._nav_pool[i] / CM).tolist()

    def _recover_frame(self):
        # a server-side find_paths throw leaves the frame in an error state; clear it before more calls
        for _ in range(3):
            try:
                with self._instance.begin_frame():
                    pass
                with self._instance.end_frame():
                    pass
                return
            except Exception:
                _guard(lambda: self._instance.step(num_frames=1))

    def get_path_points(self, a, b):
        # find_paths THROWS (server-side) on off-navmesh endpoints and corrupts the frame, so guard with
        # the cached pool and snap both endpoints to exact on-navmesh points before querying.
        ia, da = self._nearest_idx(a)
        ib, db = self._nearest_idx(b)
        if da > self.OFFNAV_CM or db > self.OFFNAV_CM:
            return []
        A = self._nav_pool[ia][None, :].astype(np.float64)
        B = self._nav_pool[ib][None, :].astype(np.float64)
        try:
            with self._instance.begin_frame():
                paths = self._game.navigation_service.find_paths(
                    navigation_system=self._nav_sys, navigation_data=self._nav_data,
                    num_paths=1, start_points=A, end_points=B)
            with self._instance.end_frame():
                pass
        except Exception as e:
            spear.log(f"  [find_paths recover] {type(e).__name__}")
            self._recover_frame()
            return []
        if paths and len(paths) > 0 and len(paths[0]) >= 1:
            return (np.asarray(paths[0], dtype=np.float64) / CM).tolist()
        return []

    def geodesic_distance(self, a, b):
        pts = self.get_path_points(a, b)
        if len(pts) >= 2:
            return _seg_len_cm(np.asarray(pts) * CM) / CM
        ia, da = self._nearest_idx(a)
        ib, db = self._nearest_idx(b)
        if da <= self.OFFNAV_CM and db <= self.OFFNAV_CM and ia == ib:
            return 0.0                              # same navmesh cell
        return float("inf")                         # off-mesh or no path -> unreachable

    def sample_navigable_point_near(self, pos, min_dist=1.0, max_dist=8.0, tries=64):
        origin = np.asarray([np.asarray(pos) * CM], dtype=np.float64)
        with self._instance.begin_frame():
            cand = _guard(lambda: self._game.navigation_service.get_random_reachable_points_in_radius(
                navigation_data=self._nav_data, num_points=tries, origin_points=origin,
                radius=max_dist * CM), np.zeros((0, 3)))
        with self._instance.end_frame():
            pass
        cand = np.asarray(cand, dtype=np.float64)
        np.random.shuffle(cand)
        for c in cand:
            g = self.geodesic_distance(pos, (c / CM).tolist())
            if min_dist <= g <= max_dist:
                return (c / CM).tolist()
        return None

    def step_toward(self, pos, angle, wpt, step_len=0.25):
        pts = self.get_path_points(pos, wpt)
        if len(pts) < 2:
            return list(pos), angle, False
        P = np.asarray(pts, dtype=np.float64)
        # march step_len meters along the polyline
        remaining = step_len
        cur = P[0].copy()
        for nxt in P[1:]:
            seg = nxt - cur
            L = np.linalg.norm(seg)
            if L <= 1e-9:
                cur = nxt; continue
            if L >= remaining:
                cur = cur + seg * (remaining / L)
                remaining = 0.0
                break
            remaining -= L
            cur = nxt
        new_pos = cur.tolist()
        d = np.asarray(new_pos) - np.asarray(pos)
        new_angle = float(math.atan2(d[1], d[0])) if np.linalg.norm(d[:2]) > 1e-6 else angle
        reached = bool(np.linalg.norm(np.asarray(new_pos) - np.asarray(wpt)) < 0.3)
        return new_pos, new_angle, reached

    # ---------------------------------------------------------------- observation (UE render)
    def _capture(self, pos, angle, pitch_deg=0.0):
        x, y, z = float(pos[0]) * CM, float(pos[1]) * CM, float(pos[2]) * CM + EYE * CM
        yaw = math.degrees(angle)
        with self._instance.begin_frame():
            self._cam.K2_SetActorLocationAndRotation(
                NewLocation={"X": x, "Y": y, "Z": z},
                NewRotation={"Pitch": pitch_deg, "Yaw": yaw, "Roll": 0.0}, bSweep=False, bTeleport=True)
        with self._instance.end_frame():
            pass
        self._game.async_loading_service.wait_for_engine_idle()
        self._instance.step(num_frames=2)
        with self._instance.begin_frame():
            pass
        with self._instance.end_frame():
            rgb = np.asarray(self._rgb_c.read_pixels()["arrays"]["data"])[:, :, :3].astype(np.uint8)
            depth = np.asarray(self._dep_c.read_pixels()["arrays"]["data"])[:, :, 0].astype(np.float32)
            seg = np.asarray(self._seg_c.read_pixels()["arrays"]["data"])
        # object-id image -> int32 (uint8 rgba id-packed; take first channel as id)
        semantic = seg[:, :, 0].astype(np.int32) if seg.ndim == 3 else seg.astype(np.int32)
        return rgb, depth, semantic, self._cam_pose(pos, angle)

    def _cam_pose(self, pos, angle):
        # world matrix (meters): translation at eye + yaw about +z, camera forward = +x
        c, s = math.cos(angle), math.sin(angle)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T[:3, 3] = [float(pos[0]), float(pos[1]), float(pos[2]) + EYE]
        return T

    def get_observation(self, pos, angle):
        rgb, depth, semantic, cam_pose = self._capture(pos, angle)
        return {"rgb": rgb, "depth": depth, "semantic": semantic, "cam_pose": cam_pose}

    def get_multiview_observations(self, pos, base_angle, n_views=4, view_angle_deg=90.0):
        step = math.radians(view_angle_deg)
        return [self.get_observation(pos, base_angle + k * step) for k in range(n_views)]

    # ---------------------------------------------------------------- agent state (rollback)
    def get_agent_state(self):
        return {"pos": list(self._agent[0]), "angle": float(self._agent[1])}

    def set_agent_state(self, s):
        self._agent = (list(s["pos"]), float(s["angle"]))

    # ---------------------------------------------------------------- semantic registry
    def get_semantic_objects(self):
        if self._sem_registry is not None:
            return self._sem_registry
        reg = {}
        # geom_<tag>.csv (offline USD extraction) -> id/category/center; y-flip to UE meters
        gp = os.path.join(self._out, f"geom_{self.scene_id}.csv")
        if os.path.exists(gp):
            with open(gp) as f:
                next(f)
                for i, line in enumerate(f):
                    q = line.strip().split(",")
                    if len(q) < 8:
                        continue
                    cls = q[0]
                    cx, cy, cz = float(q[1]), -float(q[2]), float(q[3])   # UE_Y = -USD_Y, cm
                    name = q[7]
                    reg[i] = {"category": cls, "name": name,
                              "center": [cx / CM, cy / CM, cz / CM], "n_points": None}
        self._sem_registry = reg
        return reg

    def sample_target_object(self, from_pos, rng=None, min_dist=1.0, max_dist=12.0, tries=64):
        reg = self.get_semantic_objects()
        items = [v for v in reg.values() if v["category"] in ("furniture", "decor")]
        if not items:
            return None
        rng = rng or np.random
        order = rng.permutation(len(items))
        for k in order[:tries]:
            obj = items[int(k)]
            nav = self.snap_point(obj["center"])
            g = self.geodesic_distance(from_pos, nav)
            if min_dist <= g <= max_dist:
                return {"object_id": int(k), "category": obj["category"], "center": obj["center"],
                        "nav_point": nav, "geo_dist": g}
        return None


# ---------------------------------------------------------------- unit self-test (contract §4)
def _selftest(tag):
    env = SimEnv(scene_id=tag)
    ok = {}
    a = env.sample_navigable_point()
    b = env.sample_navigable_point_near(a, 1.0, 8.0) or env.sample_navigable_point()
    g = env.geodesic_distance(a, b)
    ok["geodesic_finite_on_path"] = math.isfinite(g) and g > 0
    # blocked query: a point far outside the house should be unreachable -> inf
    far = [a[0] + 500.0, a[1] + 500.0, a[2]]
    ok["geodesic_inf_when_blocked"] = not math.isfinite(env.geodesic_distance(a, far))
    snapped = env.snap_point([a[0] + 0.3, a[1] + 0.3, a[2]])
    ok["snap_on_navmesh"] = np.min(np.linalg.norm(env._nav_pool / CM - np.asarray(snapped), axis=1)) < 0.05
    obs = env.get_observation(a, 0.0)
    ok["rgb_nonzero"] = bool(obs["rgb"].max() > 0 and obs["rgb"].std() > 1)
    df = obs["depth"][np.isfinite(obs["depth"])]
    ok["depth_metric"] = bool(df.size > 0 and df.max() > 0.1)
    ok["semantic_multi_id"] = bool(np.unique(obs["semantic"]).size > 1)
    reg = env.get_semantic_objects()
    ok["semantic_registry"] = len(reg) > 0
    np_, na_, reached = env.step_toward(a, 0.0, b, 0.25)
    ok["step_toward_moves"] = np.linalg.norm(np.asarray(np_) - np.asarray(a)) > 0.05
    spear.log("================ SimEnv SELF-TEST ================")
    spear.log(f"[SCENE] {tag}  floor_height={env.floor_height:.2f}m  geodesic(a,b)={g:.2f}m  "
              f"|reg|={len(reg)}  rgb{obs['rgb'].shape} depth[{df.min():.2f},{df.max():.2f}]m "
              f"sem_ids={np.unique(obs['semantic']).size}")
    for k, v in ok.items():
        spear.log(f"  [{'PASS' if v else 'FAIL'}] {k}")
    spear.log(f"[VERDICT] {'ALL PASS' if all(ok.values()) else 'SOME FAIL'}  ({sum(ok.values())}/{len(ok)})")
    spear.log("SELFTEST DONE")
    env.close()


if __name__ == "__main__":
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "M1"
    _selftest(tag)
