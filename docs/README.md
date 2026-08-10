# NavForge — Embodied Navigation + Outcome-Predictor Blindspots on Infinigen Scenes (UE5 / SPEAR)

> **⚠ Research direction has moved twice since this README's framing was written.**
> The "outcome-predictor blindspot" story below describes **Phase 0 (v5)**, whose strong form was
> **falsified by EXP-013/014**. The current position is **`logs/idea.md` v7** (2026-07-28): the failure
> being diagnosed is **frontier selection** (efficiency degradation: `path_ratio` / `backtrack_rate` /
> `wasted_steps`), **not** low-level obstacle avoidance — stalls were shown to be an artifact of a
> straw-man executor (EXP-023: same 570 start/goal pairs, blind body 69% stall vs planning body **0%**).
> **Read `logs/idea.md` (v7) before acting on anything here.** The platform/tooling described below is
> all still valid and reused.

End-to-end research platform that turns procedurally-generated **Infinigen** indoor scenes into
navigable **Unreal Engine 5 (SPEAR)** levels, builds **Recast navmeshes**, plans **A\*** paths that
avoid walls **and furniture**, validates them with **embodied ego rollouts**, and — on top of that
platform — runs the **NavForge science loop**: sample decision-point *branches*, ground their
outcomes (utility `U` / dead-end) in the simulator, train an observation-based **outcome predictor
M** (DINOv2 look-ahead views), and measure M's **high-confidence blindspots** on structural traps
(closed doors, dead-end pockets) — across **10 scenes** (M1, Multi, Trap1–9).

> This repo is a self-contained *reproduction package*: NavForge-specific code, the research logs,
> visualization products, per-scene derived configs, and this README. Large upstream dependencies
> (Unreal Engine, SPEAR, Infinigen, DINOv2 weights) are external — installation covered below.

---

## 0. 当前工作：Stage A（v6 · 2026-07-27）

> **本仓库的现行研究方向是 `logs/idea.md` v6。**冷启动 Agent 必读顺序：
> `logs/idea.md` §0 → §2 → §9 → 本节。
>
> | 你要做什么 | 读哪份 |
> |---|---|
> | 在 Ubuntu 上执行 Stage A | **`REPRODUCE_STAGE_A.md`**（逐命令手册） |
> | 写 Stage A 的自生成判据 | **`code/tools/stage_a/agent_protocol.md`**（三条红线 + 流程） |
> | 了解首版 Stage A 为什么作废 | `logs/STAGE_A_AUDIT.md` |
> | 本次改动清单与推送指引 | `HANDOFF_2026-07-27.md` |
>
> 第一条命令：
> ```bash
> source env.sh && conda activate sagenav && cd $REPO/code/tools
> python -m stage_a.run_stage_a --selftest      # 30s，不需要 habitat
> ```
>
> ⚠ 下文 §1 起记录的是 **Phase 0 / Phase 1 的历史结论**（v5 时期）。其中
> 「M 的高置信 blindspot」这一主张**已被本项目自己的 EXP-013/014 证伪**，
> 平台层与工程结论仍然有效，但**科学主张以 `logs/idea.md` v6 为准**。

---

## 1. Results so far (see `logs/research_log_2026-W29.md` for the full record)

**Platform layer** (W26): navmesh NAVIGABLE 1500/1500 on every scene tested; A\* detours around
furniture (M1 1.37×, Multi 3.10×, Trap1 2.9×); embodied rollouts pass all segment checks.

**Science layer** (W29):

| Experiment | Result |
|---|---|
| Gate(i) — is grounded U learnable from a branch-conditioned *look-ahead* observation? | ✅ Spearman **0.61** / R² 0.35 (Multi easy, n=96; geometry oracle 0.82/0.70). Shared start-views are ill-posed (−0.02) — the branch conditioning is essential. |
| Gate(ii) — is the blindspot non-trivial? | ✅ In a closed-door world with *intent* (non-reachability-filtered) waypoints, 4 genuine dead-ends appear and the obs-M scores **all of them max-confidence-success** (failure-classification AUC **0.174** ≪ 0.5). Half the traps are visually invisible in the look-ahead. |
| Cross-scene LOSO (train Multi ↔ test M1, zero-shot) | ⚠️ Does **not** transfer (AUC 0.65 / 0.46, U-regression asymmetric); with only 4 positives per scene this is *inconclusive, not disproof*. In-domain blindspot reproduces independently on both scenes (M1 hard AUC 0.747 vs Multi 0.174 — severity is scene-dependent). |
| Scale-up (in progress) | 8 new multi-room Infinigen scenes (Trap1–9, minus corrupt Trap7) imported; hard-world branch data (48/scene) batching overnight → pooled multi-scene training of a general M, then leave-one-scene-out evaluation. |

Key old-bug corrections that matter for interpreting any older numbers: the first "9 structural
failures / AUC 0.593" on the 48-branch dataset were **labeling artifacts** (see §6.3) and are void.

---

## 2. Architecture / pipeline

### 2.1 Platform: scene → navigable level → validated navigation

```
Infinigen indoor scene (.usdc)
        │
        ▼  (offline, 'infinigen' conda env — pxr/USD, numpy, scipy, matplotlib)
 extract_scene_geometry.py   → geom_<tag>.csv          (classified bboxes, UE cm)
 extract_walls.py            → wall_boxes_<tag>.csv    (thin wall boxes; door gaps preserved)
 extract_furniture.py        → furniture_obst_<tag>.csv (solid floor furniture, rugs excluded)
        │
        ▼  (in Unreal editor via tools/run_editor_script.py — 'spear-env')
 dup_template.py             → duplicate a nav-bootstrapped template Level
 build_level_infinigen.py    → import USD; spawn nav slabs, wall barriers, furniture obstacles,
                               per-room shadow-casting lights (1200lm/5000K); ceiling stays SEALED
        │
        ▼  (SPEAR game mode — 'spear-env')
 navmesh_on_infinigen.py     → build + settle Recast navmesh, sample nav points
 render_topdown.py           → ortho top-down RGB/depth (camera *below* the ceiling)
 embodied_rollout.py         → ego agent walks the A* plan; per-segment Recast cross-check
        │
        ▼  (offline, 'infinigen' env)
 astar_navplan.py            → grid A* over navmesh, carve walls+furniture, produces astar_path_<tag>.csv
```

### 2.2 Science: branches → grounded outcomes → outcome-M → blindspot

```
 find_doorways.py            → detect doorway gaps in the wall rasterization → doorways_<tag>.json
   (+ a tiny transform)      → blockers_<tag>.json   (inflated boxes that close chosen doors)
        │
        ▼  (SPEAR game mode — 'spear-env'; SimEnv = code/sim/ue_bridge.py)
 build_branches.py --tag T --dps N [--wpmode euclid] [--blockers blockers_T.json]
     → decision points, K=4 branches each, probe each branch k steps, grounded labels:
       geo_start/geo_end/is_dead_end/U  →  branches_<tag>.{parquet,csv} (+ untagged copies)
     · --wpmode euclid  = "branch definition v2": waypoints are decision-time INTENTS
       (Euclidean-near, NOT reachability-filtered) — blocked intents stall into genuine
       is_dead_end ground truth. Without it a fully-connected scene can never produce a failure.
     · --blockers       = runtime door-closing: SimEnv spawns opaque BlockAll cubes BEFORE the
       navmesh build (no level rebuild needed; visible in RGB; never transparent).
        │
 capture_lookahead.py --tag T [--blockers ...]
     → per-branch look-ahead RGB at the decision point facing the waypoint
       → results/branches/rgb/<tag>/<branch_id>_lookahead.npy
        │
        ▼  (offline; DINOv2 via local OUTCOME_ENCODER — CPU is fine, ~1-2 min / 96 images)
 predict_outcome.py --tag T --obs lookahead   → U-regression (Gate i) + BS blindspot readouts
 analyze_outcome.py --tag T                   → structural-failure classification (Gate ii)
                                                + harmful-branch (U<0) classification
 loso_outcome.py --a A --b B                  → cross-scene transfer (PCA/ridge fit on train
                                                scene only; no leakage)
 viz_branches.py --tag T                      → spatial/temporal/identity 3-panel figure
```

Frame convention: SimEnv is a Habitat-style drop-in — external positions are **meters, y-up
(`pt[1]` = height)**, angles rad (0 = +x); internal UE is cm z-up. `UE_Y = −USD_Y`.

---

## 3. Environment

| Component | Version | Notes |
|-----------|---------|-------|
| OS | Linux (tested Ubuntu, kernel 6.8) | headless / offscreen |
| GPU | NVIDIA (tested H100) | needs a working Vulkan ICD; torch may still fall back to CPU (fine) |
| Unreal Engine | **5.5.4** | built with SPEAR; provides `Engine/Binaries/Linux/UnrealEditor` |
| SPEAR | `spear-sim` matching UE 5.5.4 | https://github.com/isl-org/spear — `SpearSim.uproject`, `spear` python pkg, `tools/run_editor_script.py`, `BP_CameraSensor` |
| Infinigen | latest | https://github.com/princeton-vl/infinigen — scene generation + USD export + the **pxr** module |
| DINOv2 | `facebook/dinov2-base` | pulled from **ModelScope** (same id) if HuggingFace is unreachable — §4.3 |

**Headless Vulkan is mandatory** or the editor exits immediately:
```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

Two conda environments (each has a pinned requirements file in the repo root):
```bash
# 1) spear-env — SPEAR/UE editor+game scripts AND the analysis stack (torch/transformers/pandas)
conda create -n spear-env python=3.11 -y && conda activate spear-env
pip install -r requirements-spear-env.txt
pip install -e /PATH/TO/spear/python          # the SPEAR python package

# 2) infinigen — offline geometry extraction (needs pxr/USD!), A*, scene generation/export
conda create -n infinigen python=3.11 -y && conda activate infinigen
pip install -r requirements-infinigen-env.txt   # or install infinigen per its own docs (brings bpy+pxr)
```
> ⚠️ `pxr` (USD) lives ONLY in the `infinigen` env. All `extract_*.py` scripts must run there.
> Everything that talks to a live UE (SimEnv, branches, lookahead, navmesh, rollout) runs in `spear-env`.

---

## 4. Data preparation

### 4.1 SPEAR/UE project
A built SPEAR/UE5.5.4 project with a template Level that already registers a
`NavMeshBoundsVolume` + `RecastNavMesh` (a fresh Level never bootstraps nav data; the pipeline
duplicates and repurposes this template — see `build_level_infinigen.py` header).
Edit `code/sim/user_config_editor.yaml` — replace `/PATH/TO/...` placeholders with your real
`UnrealEditor` executable and `SpearSim.uproject` paths (a working example with our absolute paths
is `code/sim/user_config_editor.yaml.example`).

### 4.2 Infinigen scenes → USD
Generate (or reuse) indoor scenes, then export USD. The exact commands we used:
```bash
# single room (M1):
python -m infinigen_examples.generate_indoors --seed 42 --task coarse \
  --output_folder outputs/indoors/coarse/random_room \
  -g fast_solve.gin overhead.gin singleroom.gin \
  -p compose_indoors.terrain_enabled=False restrict_solving.solve_max_rooms=1 \
     compose_indoors.invisible_room_ceilings_enabled=True \
     compose_indoors.restrict_single_supported_roomtype=True

# batch of multi-room houses (Multi + Trap1..9 all came from ONE such batch):
python -m infinigen.datagen.manage_jobs --output_folder outputs/indoors_dataset/10scenes \
  --num_scenes 10 --pipeline_configs local_256GB.gin monocular.gin blender_gt.gin \
  indoor_background_configs.gin --configs fast_solve.gin \
  --pipeline_overrides get_cmd.driver_script='infinigen_examples.generate_indoors' \
  --overrides compose_indoors.terrain_enabled=False

# USD export of any finished scene folder (coarse/ or fine/):
python -m infinigen.tools.export --input_folder outputs/indoors_dataset/10scenes/<hash>/fine \
  --output_folder outputs/<hash>_usd -f usdc -r 1024
# (parallel batch version: code/orchestrators/export_remaining.sh)
```
Gotchas: `terrain_enabled=False` is mandatory for indoor; `fast_solve.gin` trades layout
completeness for speed (fine for us); one scene in our batch (743adc31) exported with corrupt
world transforms (footprint ~1e23 m) — **validate every scene with `extract_scene_geometry.py`
and drop any whose footprint isn't house-sized.**

### 4.3 DINOv2 weights (HF unreachable → ModelScope)
```bash
pip install modelscope
modelscope download --model facebook/dinov2-base --local_dir /YOUR/models/dinov2-base
export OUTCOME_ENCODER=/YOUR/models/dinov2-base
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```
All analysis scripts read `OUTCOME_ENCODER` (default `facebook/dinov2-base` from HF if reachable).

### 4.4 Output root
```bash
export NAVFORGE_OUT=/YOUR/output/dir     # all artifacts land here; branches under $NAVFORGE_OUT/branches
```

---

## 5. Reproduce

### 5.1 Platform demo (one scene end-to-end)
```bash
bash code/orchestrators/run_scene.sh M1 /PATH/TO/export_scene.usdc 245 -1399 11 470
# args: TAG USD CX CY ZF HALT   (top-down camera center/zoom; read them off the wallmask png)
```

### 5.2 Science loop (per scene)
```bash
# offline prep ('infinigen' env):
python code/pipeline/extract_scene_geometry.py $USD $NAVFORGE_OUT/geom_T.csv T
python code/pipeline/extract_walls.py $USD T
python code/pipeline/extract_furniture.py T
# doorways + blockers ('spear-env'):
python code/sim/find_doorways.py --tag T
python - <<'EOF'      # doorways -> inflated blocker boxes
import json, os
O=os.environ["NAVFORGE_OUT"]; T="T"
doors=json.load(open(f"{O}/doorways_{T}.json"))
blk=[{"cx":d["cx"],"cy":d["cy"],"dx":max(d["dx"],60.)+24,"dy":max(d["dy"],60.)+24,"z0":5.,"z1":300.} for d in doors]
json.dump(blk, open(f"{O}/blockers_{T}.json","w"), indent=1)
EOF
# UE import (editor):  dup_template + build_level_infinigen with --walls/--furniture/--lightlm 1200
# then branch data + lookahead (game mode, 'spear-env'):
python code/sim/build_branches.py --tag T --dps 12 --wpmode euclid --blockers $NAVFORGE_OUT/blockers_T.json
python code/sim/capture_lookahead.py --tag T --blockers $NAVFORGE_OUT/blockers_T.json
# analysis (offline, local DINOv2):
python code/sim/predict_outcome.py --tag T --obs lookahead
python code/sim/analyze_outcome.py --tag T
python code/sim/loso_outcome.py --a T --b OTHER_TAG
```
**`code/orchestrators/batch_remaining_scenes.sh` is the exact automated version of the UE-side
steps for 7 scenes in sequence** (dup → build_level → branches → lookahead, with timeouts and
per-scene failure skip; status to `batch_status.log`) — adapt the hash↔tag map and paths at the top.
`trap1_data.sh` is the single-scene version. `overnight_runner.sh` chains one scene then the batch.

Every UE stage is launched detached (`setsid nohup ... &`), polled for a completion marker in its
log, then the editor is `pkill`ed (UE editors hang on exit in headless mode). **Never** run two UE
instances at once — the level slot `/Game/Maps/InfinigenM1` is global mutable state: importing a
new scene replaces it, so branch data for a scene must be built while *that* scene is loaded.

---

## 6. Known bugs & fixes (cumulative, both weeks)

### 6.1 Navmesh ignored furniture (Bug 1, W26)
Convex-decomposition collision preserves the gap under beds → Recast meshed the floor under
furniture. Fix: the A\* planner carves solid floor-contacting footprints (authoritative), plus
solid nav-obstacle boxes at build time. Rugs stay walkable.

### 6.2 Dark / cartoonish rendering, unsealed ceilings (Bug 2, W26)
Ceilings stay sealed (never made transparent/reflective); per-room **shadow-casting** 1200 lm
5000 K lights + Lumen GI; top-down uses an ortho camera *below* the ceiling.

### 6.3 SPEAR frame-protocol corruption family (W29 — the big one)
All symptoms of one underlying rule: **a server-side exception inside `begin_frame`/`end_frame`
poisons the client frame state machine** (`Unexpected frame state: error` forever after).
Root causes found & fixed in `code/sim/ue_bridge.py`:
1. `find_paths` on a **degenerate pair** (both endpoints snapped to the same navmesh pool point)
   → server assert `nav_path_points.Num() >= 2`. Fix: return a zero-length path client-side.
2. `find_paths` on unreachable pairs throws server-side → **pre-computed connected-component
   labels** so cross-component queries return `inf` without ever calling `find_paths`
   (plus a `_bad_pairs` cache for pairs that ever threw).
3. Component labeling itself had two opposite failure modes:
   *over-merge* (an early version bridged wall-separated points → **fake reachability**) and
   *under-merge* (flood sampling too sparse at narrow doorways → one true component splits →
   **fake `inf` → fake "structural failures"** — this invalidated the first 48-branch dataset!).
   Current algorithm: union-find over flood assignments (30 cm cap; navmesh is inset from walls
   by the agent radius so the cap can't bridge a wall) + a second medoid re-flood pass + a final
   **`find_paths` ground-truth merge-repair pass** between the largest components.
4. Frame recovery: `EngineService.initialize()` accepts the `error` state and resets it to `idle`
   — `_recover_frame` uses it, downgrading frame poisoning from fatal to a lost query.
5. Heavy scenes (Trap1+, 135+ furniture meshes) can blow the 60 s RPC budget on a single frame
   (asset streaming hitch after a camera teleport). Fix: `_capture` retries ×3 with frame
   recovery; `build_branches`/`capture_lookahead` tolerate individual branch failures instead of
   losing the whole run. (`CLIENT_INTERNAL_TIMEOUT_SECONDS` was also raised to 180 in the yaml,
   though the effective client timeout stubbornly reads 60 s — the retry path is what matters.)

### 6.4 Sampling design: reachability filters hide every failure (W29, methodological)
The original branch sampler filtered waypoints AND targets by geodesic reachability — so a
fully-connected scene can *never* produce a structural failure, no matter how many doors you
close. **Branch definition v2** (`--wpmode euclid`) samples waypoints as decision-time intents
(Euclidean-near, unfiltered); a blocked intent stalls `step_toward` → genuine `is_dead_end`.

### 6.5 Misc
- `ProjectionType` must be the string `"Orthographic"` (numeric enum crashes SPEAR's JSON layer).
- Nav-obstacle boxes ≥22 cm thick (Recast ~19 cm voxels leak through thinner).
- A single scene in a generated batch can have corrupt transforms — validate footprints (§4.2).
- UE editors hang on exit headless; zombie `[UnrealEditor] <defunct>` entries are harmless.
- torch may report `cuda False` on driver-mismatch machines; DINOv2 on CPU takes ~1-2 min / 96 imgs.

---

## 7. Repo layout

```
code/pipeline/       offline extraction (geometry/walls/furniture), A* planner, QC, visualization
code/sim/            SimEnv (ue_bridge.py) + branch pipeline + lookahead + outcome-M/LOSO analysis
                     + navmesh/render/rollout game-mode scripts + user_config
code/tools/          run_editor_script.py (run a python script inside the UE editor, headless)
code/orchestrators/  run_scene.sh / run_all.sh (platform demo) ·
                     batch_remaining_scenes.sh / trap1_data.sh / overnight_runner.sh (science batch) ·
                     export_remaining.sh (parallel USD export) · extract_batch.sh (offline extraction)
configs/             per-scene derived params: wall_boxes_* furniture_obst_* doorways_* blockers_*
                     camera_* (M1, Multi, Trap1..9) + Infinigen generation notes
results/             platform PNGs/CSVs/reports per scene
results/branches/    branches_<tag>.{parquet,csv}, probe/decision-point json, lookahead angles,
                     outcome/analyze/loso reports (json), analysis figures (png)
logs/                research_log_2026-W26.md, research_log_2026-W29.md (experiment log),
                     idea.md, Discussion.md (research decisions)
```

## 8. Current state & what runs next
As of 2026-07-17 evening: Trap1–9 (minus 7) are imported/importing with hard-world branch data
(48 branches/scene, closed doors + intent waypoints) batching overnight via
`overnight_runner.sh` → `batch_remaining_scenes.sh`. Next: pool all scenes' branches, train a
single multi-scene outcome-M, evaluate with leave-one-scene-out — the question is whether a
*generally-trained* M learns a transferable "what a dead-end looks like" (single-scene probes do
not transfer zero-shot; see `logs/research_log_2026-W29.md` EXP-010/011).
