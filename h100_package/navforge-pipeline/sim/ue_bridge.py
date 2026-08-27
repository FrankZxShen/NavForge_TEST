#
# ue_bridge.py — UE5/SPEAR bridge implementing the ue-bridge-contract (2026-06-25) SimEnv surface as a
# DROP-IN for exp_a.src.sage_bridge.SimEnv, so the Exp-A analysis stack (sample_branches /
# probe_with_rollback / compute_*) runs on NavForge (Infinigen -> UE) worlds with zero downstream change.
#
# Wraps the primitives validated in W26 (EXP-005*): Recast navmesh build + sampling + find_paths
# (grounded reachability / geodesic truth), and BP_CameraSensor RGB + depth(m) + object-id passes.
#
# Convention — EXTERNAL frame matches Habitat (so `pt[1]` is HEIGHT, downstream unchanged):
#   position : METERS, [x, y_up, z]  (index 1 = up).  Internally UE is z-up cm; converted at the boundary.
#   angle    : RADIANS, yaw about the up axis, 0 faces +x; get_observation points the camera that way,
#              step_toward derives angle = atan2(dz, dx).  Self-consistent across observe/step/multiview.
#   depth    : METERS, forward positive (SPEAR sp_depth_meters_).
#   cam_pose : 4x4 world matrix (meters, external frame).
#
# usage (spear-env, VK_ICD set, a built InfinigenM1 level loaded via user_config_editor.yaml):
#   python ue_bridge.py --tag M1            # runs the unit self-test (contract §4 acceptance)
#
import os, sys, json, math
import numpy as np
import spear

CM = 100.0                    # cm per meter
EYE = 1.5                     # agent eye height (m)
HERE = os.path.dirname(os.path.realpath(__file__))
_DEF_CFG = os.environ.get("SPEAR_USER_CONFIG",
                          "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/user_config_editor.yaml")
_DEF_OUT = os.environ.get("NAVFORGE_OUT",
                          "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")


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
    OFFNAV_CM = 60.0                               # endpoint farther than this from navmesh -> off-mesh

    # ---- external(Habitat y-up, m) <-> UE(z-up, cm) --------------------------
    @staticmethod
    def _ue_cm(p_ext):
        p = np.asarray(p_ext, dtype=np.float64)
        return np.array([p[0], p[2], p[1]]) * CM   # ext[1]=up -> UE z; ext[2] -> UE y

    @staticmethod
    def _ext_m(p_ue_cm):
        p = np.asarray(p_ue_cm, dtype=np.float64) / CM
        return np.array([p[0], p[2], p[1]])        # UE z(up) -> ext[1]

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

        self._spawn_blockers(cfg.get("blockers") or [])              # BEFORE navmesh build so it carves
        self._build_navmesh()
        self._nav_pool = self._sample_pool(self._pool_n)             # (N,3) UE cm
        assert self._nav_pool.shape[0] > 0, "empty navmesh"
        self._comp = self._label_components()                        # connected-component id per pool point
        self._bad_pairs = set()                                      # (i,j) pool pairs find_paths threw on
        self._floor_z_cm = float(np.median(self._nav_pool[:, 2]))    # UE up (z)
        self.floor_height = self._floor_z_cm / CM                    # external up value (== ext[1])
        self._spawn_camera()
        self.pathfinder = _Pathfinder(self)
        self._agent = (self.sample_navigable_point(), 0.0)
        self._sem_registry = None
        spear.log(f"[SimEnv] scene={scene_id} navpool={self._nav_pool.shape[0]} floor_height={self.floor_height:.2f}m")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _spawn_blockers(self, blockers):
        # Runtime "close a door": spawn opaque BlockAll cubes (UE cm boxes {cx,cy,dx,dy,z0,z1}) that
        # affect navigation, BEFORE the navmesh build, so Recast carves them like walls. No level
        # rebuild needed; the blocker is a plain grey solid (visible in RGB — never transparent).
        if not blockers:
            return
        us = self._us
        with self._instance.begin_frame():
            mesh = us.load_object(uclass="UStaticMesh", name="/Engine/BasicShapes/Cube.Cube")
            spac = self._game.get_unreal_object(uclass="USpActorComponent")
            for b in blockers:
                z0, z1 = float(b.get("z0", 0.0)), float(b.get("z1", 300.0))
                actor = us.spawn_actor(uclass="AStaticMeshActor",
                                       location={"X": float(b["cx"]), "Y": float(b["cy"]), "Z": (z0 + z1) / 2.0},
                                       rotation={"Pitch": 0.0, "Yaw": 0.0, "Roll": 0.0},
                                       spawn_parameters={"SpawnCollisionHandlingOverride": "AlwaysSpawn"})
                smc = us.get_component_by_class(actor=actor, uclass="UStaticMeshComponent")
                smc.SetMobility(NewMobility="Movable")
                smc.SetStaticMesh(NewMesh=mesh)
                smc.SetCollisionEnabled(NewType="QueryAndPhysics")
                smc.SetCollisionProfileName(InCollisionProfileName="BlockAll")
                spac.SetCanEverAffectNavigation(ActorComponent=smc, bCanEverAffectNavigation=True)
                actor.SetActorScale3D(NewScale3D={"X": max(float(b["dx"]), 22.0) / 100.0,
                                                  "Y": max(float(b["dy"]), 22.0) / 100.0,
                                                  "Z": (z1 - z0) / 100.0})
        with self._instance.end_frame():
            pass
        spear.log(f"[SimEnv] spawned {len(blockers)} blockers (closed doors)")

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

    def _reachable_from(self, ue_pt_cm, n=1500, radius_cm=8000.0):
        origin = np.asarray(ue_pt_cm, dtype=np.float64)[None, :]
        with self._instance.begin_frame():
            r = _guard(lambda: self._game.navigation_service.get_random_reachable_points_in_radius(
                navigation_data=self._nav_data, num_points=n, origin_points=origin, radius=radius_cm),
                np.zeros((0, 3)))
        with self._instance.end_frame():
            pass
        return np.asarray(r, dtype=np.float64)

    def _label_components(self):
        # Label connected components WITHOUT find_paths (which server-asserts on unreachable pairs and
        # corrupts the frame protocol). get_random_reachable_points_in_radius floods one component per
        # seed; flood points are matched to pool points (argmin within a 30cm cap: navmesh is inset from
        # walls by the agent radius, so cross-wall pool points are far apart and never capture).
        # UNION-FIND across floods: if a flood touches pool points already carrying another label, the
        # two labels are the SAME walkable component and get merged (the previous version OVERWROTE the
        # old label, splitting one true component into many -> spurious geodesic=inf "failures").
        # Pass 2 re-floods each surviving component's medoid to merge fragments missed by pass 1.
        # Unmatched pool points stay singletons (conservative: geodesic to them returns inf).
        P = self._nav_pool
        N = len(P)
        lab = -np.ones(N, dtype=int)
        parent = list(range(N + 1))                         # union-find over provisional labels

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        def flood_assign(seed_pt, comp):
            reach = self._reachable_from(seed_pt, n=2500)
            if not reach.size:
                return
            d = np.linalg.norm(P[:, None, :] - reach[None, :, :], axis=2)   # (N, R)
            hit = np.unique(np.argmin(d, axis=0)[d.min(axis=0) < 30.0])     # nearest pool pt within 30cm
            for j in hit:
                if lab[j] >= 0:
                    union(lab[j], comp)
                else:
                    lab[j] = comp

        comp = 0
        for i in range(N):
            if lab[i] >= 0:
                continue
            lab[i] = comp
            flood_assign(P[i], comp)
            comp += 1
            if comp > 400:                                   # safety
                break
        lab[lab >= 0] = [find(l) for l in lab[lab >= 0]]
        # pass 2: re-flood each surviving component's medoid to merge fragments pass 1 missed
        for c in np.unique(lab[lab >= 0]):
            idx = np.where(lab == c)[0]
            if len(idx) < 3:
                continue
            medoid = idx[np.argmin(np.linalg.norm(P[idx] - P[idx].mean(0), axis=1))]
            flood_assign(P[medoid], int(lab[medoid]))
        lab[lab >= 0] = [find(l) for l in lab[lab >= 0]]

        # pass 3: find_paths GROUND-TRUTH merge repair. The flood-based passes under-merge when a
        # doorway is narrow relative to the reachable-region size (flood sampling is too sparse right
        # at the bottleneck to place a matching pool point within the 30cm cap) -> spurious component
        # splits that get_path_points would later report as inf (fake structural failures). For the
        # closest cross-component point pair between every pair of components (capped so this stays
        # bounded), ask find_paths directly (the actual authority) and union on a real path.
        uniq0 = np.unique(lab[lab >= 0])
        if 1 < len(uniq0) <= 60:
            from scipy.spatial import cKDTree
            order = np.argsort(-np.array([int((lab == c).sum()) for c in uniq0]))
            uniq0 = uniq0[order]
            big = uniq0[:12]                                    # only worth reconciling components with mass
            calls = 0
            for i, ca in enumerate(big):
                if calls >= 40:
                    break
                for cb in big[i + 1:]:
                    if calls >= 40 or find(int(ca)) == find(int(cb)):
                        continue
                    ia_all, ib_all = np.where(lab == ca)[0], np.where(lab == cb)[0]
                    tb = cKDTree(P[ib_all][:, :2])
                    dist, nn = tb.query(P[ia_all][:, :2], k=1)
                    ia = ia_all[int(np.argmin(dist))]; ib = ib_all[int(nn[np.argmin(dist)])]
                    A = P[ia][None, :].astype(np.float64); B = P[ib][None, :].astype(np.float64)
                    calls += 1
                    try:
                        with self._instance.begin_frame():
                            paths = _guard(lambda: self._game.navigation_service.find_paths(
                                navigation_system=self._nav_sys, navigation_data=self._nav_data,
                                num_paths=1, start_points=A, end_points=B), None)
                        with self._instance.end_frame():
                            pass
                        if (paths and len(paths) > 0 and len(paths[0]) >= 2
                                and np.linalg.norm(np.asarray(paths[0][0]) - A[0]) <= self.OFFNAV_CM
                                and np.linalg.norm(np.asarray(paths[0][-1]) - B[0]) <= self.OFFNAV_CM):
                            union(int(ca), int(cb))
                    except Exception:
                        self._recover_frame()
            lab[lab >= 0] = [find(l) for l in lab[lab >= 0]]

        uniq, counts = (np.unique(lab[lab >= 0], return_counts=True) if (lab >= 0).any()
                        else (np.array([]), np.array([])))
        sizes = sorted(counts.tolist(), reverse=True)[:5]
        spear.log(f"[SimEnv] navmesh components: {len(uniq)} (sizes top5={sizes})")
        return lab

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
    def _nearest_idx(self, pos_ext):               # -> (pool index, distance cm) in UE space
        q = self._ue_cm(pos_ext)
        d = np.linalg.norm(self._nav_pool - q, axis=1)
        i = int(np.argmin(d))
        return i, float(d[i])

    def sample_navigable_point(self):
        p = self._nav_pool
        near = p[np.abs(p[:, 2] - self._floor_z_cm) < 80.0]         # current floor (UE z)
        pool = near if len(near) else p
        return self._ext_m(pool[np.random.randint(len(pool))])

    def snap_point(self, pos):
        i, _ = self._nearest_idx(pos)
        return self._ext_m(self._nav_pool[i])

    def _recover_frame(self):
        for _ in range(3):
            try:
                with self._instance.begin_frame():
                    pass
                with self._instance.end_frame():
                    pass
                return
            except Exception:
                # frame_state=='error' locks begin_frame forever; EngineService.initialize() accepts
                # the 'error' state and resets it to 'idle' (the server already exited its critical
                # section via executeFuncInTryCatch + _end_frame_impl).
                _guard(lambda: self._instance._engine_service.initialize())

    def get_path_points(self, a, b):
        ia, da = self._nearest_idx(a)
        ib, db = self._nearest_idx(b)
        if da > self.OFFNAV_CM or db > self.OFFNAV_CM:
            return []
        if ia == ib:                                       # degenerate pair: find_paths server-asserts
            s = self._ext_m(self._nav_pool[ia]).tolist()   # ('nav_path_points.Num() >= 2') on start==end
            return [s, s]
        if self._comp[ia] != self._comp[ib]:               # different components -> no path (no find_paths)
            return []
        key = (ia, ib) if ia < ib else (ib, ia)
        if key in self._bad_pairs:                         # pair that server-threw before -> don't retry
            return []
        A = self._nav_pool[ia][None, :].astype(np.float64)
        B = self._nav_pool[ib][None, :].astype(np.float64)
        try:
            with self._instance.begin_frame():
                paths = _guard(lambda: self._game.navigation_service.find_paths(   # guard INSIDE frame
                    navigation_system=self._nav_sys, navigation_data=self._nav_data,
                    num_paths=1, start_points=A, end_points=B), None)
            with self._instance.end_frame():
                pass
        except Exception as e:
            spear.log(f"  [find_paths recover] {type(e).__name__}")
            self._bad_pairs.add(key)
            self._recover_frame()
            return []
        if paths and len(paths) > 0 and len(paths[0]) >= 1:
            return [self._ext_m(p).tolist() for p in np.asarray(paths[0], dtype=np.float64)]
        return []

    def geodesic_distance(self, a, b):
        pts = self.get_path_points(a, b)
        if len(pts) >= 2:
            return _seg_len_cm(np.asarray([self._ue_cm(p) / CM for p in pts]) * CM) / CM
        ia, da = self._nearest_idx(a)
        ib, db = self._nearest_idx(b)
        if da <= self.OFFNAV_CM and db <= self.OFFNAV_CM and ia == ib:
            return 0.0
        return float("inf")

    def sample_navigable_point_near(self, pos, min_dist=1.0, max_dist=8.0, max_tries=64):
        origin = self._ue_cm(pos)[None, :]
        with self._instance.begin_frame():
            cand = _guard(lambda: self._game.navigation_service.get_random_reachable_points_in_radius(
                navigation_data=self._nav_data, num_points=int(max_tries),
                origin_points=origin, radius=max_dist * CM), np.zeros((0, 3)))
        with self._instance.end_frame():
            pass
        cand = np.asarray(cand, dtype=np.float64)
        if cand.size:
            np.random.shuffle(cand)
        for c in cand:
            ext = self._ext_m(c)
            g = self.geodesic_distance(pos, ext)
            if min_dist <= g <= max_dist:
                return ext
        return None

    def step_toward(self, pos, angle, wpt, step_len=0.25):
        pts = self.get_path_points(pos, wpt)
        if len(pts) < 2:
            return np.asarray(pos, dtype=np.float64), angle, False
        P = np.asarray(pts, dtype=np.float64)
        remaining, cur = step_len, P[0].copy()
        for nxt in P[1:]:
            seg = nxt - cur
            L = float(np.linalg.norm(seg))
            if L <= 1e-9:
                cur = nxt; continue
            if L >= remaining:
                cur = cur + seg * (remaining / L); remaining = 0.0; break
            remaining -= L; cur = nxt
        new_pos = cur
        d = new_pos - np.asarray(pos, dtype=np.float64)
        new_angle = float(math.atan2(d[2], d[0])) if math.hypot(d[0], d[2]) > 1e-6 else angle  # ext horiz=(x,z)
        reached = bool(np.linalg.norm(new_pos - np.asarray(wpt, dtype=np.float64)) < 0.3)
        return new_pos, new_angle, reached

    # ---------------------------------------------------------------- observation (UE render)
    def _capture(self, pos_ext, angle, pitch_deg=0.0, max_tries=3):
        # Heavy scenes occasionally blow the RPC round-trip budget on a single frame (asset
        # streaming/shader compilation hitch just after level load, or a GPU-heavy view). That's
        # transient, not corruption -> retry with frame recovery instead of killing the whole
        # branch-building run over one slow frame.
        last_exc = None
        for attempt in range(max_tries):
            try:
                return self._capture_once(pos_ext, angle, pitch_deg)
            except Exception as e:
                last_exc = e
                spear.log(f"  [_capture retry {attempt+1}/{max_tries}] {type(e).__name__}: {e}")
                self._recover_frame()
        raise last_exc

    def _capture_once(self, pos_ext, angle, pitch_deg=0.0):
        ue = self._ue_cm(pos_ext)
        x, y, z = float(ue[0]), float(ue[1]), float(ue[2]) + EYE * CM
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
        semantic = seg[:, :, 0].astype(np.int32) if seg.ndim == 3 else seg.astype(np.int32)
        return rgb, depth, semantic, self._cam_pose(pos_ext, angle)

    def _cam_pose(self, pos_ext, angle):
        # external frame (y-up): translation at eye height, yaw about +y; camera forward = +x
        c, s = math.cos(angle), math.sin(angle)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])   # rotation about up(y)
        p = np.asarray(pos_ext, dtype=np.float64)
        T[:3, 3] = [p[0], p[1] + EYE, p[2]]
        return T

    def get_observation(self, pos, angle):
        rgb, depth, semantic, cam_pose = self._capture(pos, angle)
        return {"rgb": rgb, "depth": depth, "semantic": semantic, "cam_pose": cam_pose}

    def get_multiview_observations(self, pos, base_angle, n_views=4, view_angle_deg=90.0):
        step = math.radians(view_angle_deg)
        return [self.get_observation(pos, base_angle + k * step) for k in range(n_views)]

    # ---------------------------------------------------------------- agent state (rollback)
    def get_agent_state(self):
        return {"pos": np.asarray(self._agent[0]).tolist(), "angle": float(self._agent[1])}

    def set_agent_state(self, s):
        self._agent = (np.asarray(s["pos"], dtype=np.float64), float(s["angle"]))

    # ---------------------------------------------------------------- semantic registry
    def get_semantic_objects(self):
        if self._sem_registry is not None:
            return self._sem_registry
        reg = {}
        gp = os.path.join(self._out, f"geom_{self.scene_id}.csv")
        if os.path.exists(gp):
            with open(gp) as f:
                next(f)
                for i, line in enumerate(f):
                    q = line.strip().split(",")
                    if len(q) < 8:
                        continue
                    cls = q[0]
                    cx, cy, cz = float(q[1]), -float(q[2]), float(q[3])   # UE cm (UE_Y=-USD_Y)
                    center = self._ext_m([cx, cy, cz]).tolist()
                    reg[i] = {"category": cls, "name": q[7], "center": center, "n_points": None}
        self._sem_registry = reg
        return reg

    def sample_target_object(self, from_pos, rng=None, min_dist=1.0, max_dist=12.0, max_tries=64):
        reg = self.get_semantic_objects()
        items = [(k, v) for k, v in reg.items() if v["category"] in ("furniture", "decor")]
        if not items:
            return None
        rng = rng or np.random
        order = rng.permutation(len(items))
        for j in order[:max_tries]:
            oid, obj = items[int(j)]
            nav = self.snap_point(obj["center"])            # np.array
            g = self.geodesic_distance(from_pos, nav)
            if min_dist <= g <= max_dist:
                return {"object_id": int(oid), "category": obj["category"],
                        "center": np.asarray(obj["center"], dtype=np.float64),   # array (downstream .tolist())
                        "nav_point": nav, "geo_dist": float(g)}
        return None


# ---------------------------------------------------------------- unit self-test (contract §4)
def _selftest(tag):
    env = SimEnv(scene_id=tag)
    ok = {}
    a = env.sample_navigable_point()
    b = env.sample_navigable_point_near(a, 1.0, 8.0)
    if b is None:
        b = env.sample_navigable_point()
    g = env.geodesic_distance(a, b)
    ok["geodesic_finite_on_path"] = math.isfinite(g) and g > 0
    far = np.array([a[0] + 500.0, a[1], a[2] + 500.0])
    ok["geodesic_inf_when_blocked"] = not math.isfinite(env.geodesic_distance(a, far))
    snapped = env.snap_point([a[0] + 0.3, a[1], a[2] + 0.3])
    ok["snap_on_navmesh"] = np.min(np.linalg.norm(
        np.array([env._ext_m(p) for p in env._nav_pool]) - np.asarray(snapped), axis=1)) < 0.05
    obs = env.get_observation(a, 0.0)
    ok["rgb_nonzero"] = bool(obs["rgb"].max() > 0 and obs["rgb"].std() > 1)
    df = obs["depth"][np.isfinite(obs["depth"])]
    ok["depth_metric"] = bool(df.size > 0 and df.max() > 0.1)
    sem_ids = np.unique(obs["semantic"]).size
    if sem_ids <= 1:                       # a wall can legitimately fill the view; try other yaws
        for yaw in (math.pi / 2, math.pi, -math.pi / 2):
            sem_ids = max(sem_ids, np.unique(env.get_observation(a, yaw)["semantic"]).size)
            if sem_ids > 1:
                break
    ok["semantic_multi_id"] = bool(sem_ids > 1)
    reg = env.get_semantic_objects()
    ok["semantic_registry"] = len(reg) > 0
    np_, na_, reached = env.step_toward(a, 0.0, b, 0.25)
    ok["step_toward_moves"] = np.linalg.norm(np.asarray(np_) - np.asarray(a)) > 0.05
    tgt = env.sample_target_object(a)
    ok["sample_target_object"] = tgt is not None
    spear.log("================ SimEnv SELF-TEST ================")
    spear.log(f"[SCENE] {tag}  floor_height={env.floor_height:.2f}m  geodesic(a,b)={g:.2f}m  |reg|={len(reg)}  "
              f"rgb{obs['rgb'].shape} depth[{df.min():.2f},{df.max():.2f}]m sem_ids={sem_ids}")
    for k, v in ok.items():
        spear.log(f"  [{'PASS' if v else 'FAIL'}] {k}")
    spear.log(f"[VERDICT] {'ALL PASS' if all(ok.values()) else 'SOME FAIL'}  ({sum(ok.values())}/{len(ok)})")
    spear.log("SELFTEST DONE")
    env.close()


if __name__ == "__main__":
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "M1"
    _selftest(tag)
