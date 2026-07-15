# NavForge — Embodied Navigation on Infinigen Scenes (UE5 / SPEAR)

End-to-end pipeline that turns a procedurally-generated **Infinigen** indoor scene into a
navigable **Unreal Engine 5 (SPEAR)** level, builds a **Recast navmesh** on it, plans an
**A\*** path that avoids walls **and furniture**, and validates it with an **embodied ego rollout**
(an agent that physically walks the plan in the simulator).

> This repo is a self-contained *reproduction package*: the NavForge-specific code, the research
> log, all visualization products, derived configs, and a README to reproduce everything on a fresh
> machine. Large upstream dependencies (Unreal Engine, SPEAR, Infinigen) are external — see below.

---

## 1. What it does (results)

| Scene | Top-down RGB (sealed + lit) | A\* over navmesh (avoids furniture) | Embodied ego rollout |
|-------|-----------------------------|-------------------------------------|----------------------|
| **M1** (1 room) | `results/rgb_M1.png` | `results/astar_M1.png` | `results/ego_M1.png` |
| **Multi** (apartment) | `results/rgb_Multi.png` | `results/astar_Multi.png` | `results/ego_Multi.png` |

**A\* path planning** (`results/astar_{M1,Multi}.png`) — three panels: A\* path drawn on the real
top-down RGB · the navmesh occupancy grid with furniture/walls carved out · the embodied rollout
colored by obstacle clearance.

![A* Multi](results/astar_Multi.png)

Key metrics (reproduced):

| | navmesh | A\* detour (geodesic/straight) | ego segments navigable (vs Recast) | Recast-vs-A\* length |
|---|---|---|---|---|
| **M1** | NAVIGABLE 1500/1500, z flat | 1.37× (routes around beds/desk) | 3/3 | within ~4% |
| **Multi** | NAVIGABLE 1500/1500, z flat | **3.10×** (around furniture + through doorways) | 5/5 | within ~4–7% |

Other products in `results/`: depth maps (`depth_*`), navmesh+wall overlays (`navmesh_*_walls`,
`overlay_*`), collision inventory (`collision_*`), wall-occupancy masks (`wallmask_*`),
planned paths (`astar_path_*.csv`), and rollout reports (`rollout_report_*.json`).

---

## 2. Architecture / pipeline

```
Infinigen indoor scene (.usdc)
        │
        ▼  (offline, 'infinigen' conda env — pxr/USD, numpy, scipy, matplotlib)
 extract_scene_geometry.py   → geom_<tag>.csv         (classified bboxes, UE cm)
 extract_walls.py            → wall_boxes_<tag>.csv    (thin wall boxes; door gaps preserved)
 extract_furniture.py        → furniture_obst_<tag>.csv(solid floor furniture, rugs excluded)
        │
        ▼  (in Unreal editor via tools/run_editor_script.py — 'spear-env')
 dup_template.py             → duplicate a nav-bootstrapped template Level
 build_level_infinigen.py    → import USD geometry; spawn per-floor nav slabs, wall barriers,
                               solid furniture obstacles, per-room point lights; keep ceiling SEALED
        │
        ▼  (SPEAR game mode — 'spear-env')
 navmesh_on_infinigen.py     → build + settle Recast navmesh, sample nav points → nav_points_*.csv
 render_topdown.py           → orthographic top-down RGB + depth (camera placed *below* the ceiling)
        │
        ▼  (offline, 'infinigen' env)
 astar_navplan.py            → grid A* over navmesh, carve walls+furniture, string-pull, figures
 qc_navmesh / collision_analysis / viz_navmesh3 / overlay_topdown  → QC + visualizations
        │
        ▼  (SPEAR game mode — 'spear-env')
 embodied_rollout.py         → drive an ego agent along the A* path; capture ego frames;
                               cross-validate each segment against the live Recast navmesh
```

---

## 3. Environment

| Component | Version | Notes |
|-----------|---------|-------|
| OS | Linux (tested Ubuntu, kernel 6.8) | headless / offscreen |
| GPU | NVIDIA (tested H100) | needs a working Vulkan ICD |
| Unreal Engine | **5.5.4** | built with SPEAR; provides `Engine/Binaries/Linux/UnrealEditor` |
| SPEAR | `spear-sim` matching UE 5.5.4 | https://github.com/isl-org/spear — provides the `SpearSim.uproject`, the `spear` python package, `tools/run_editor_script.py`, and `BP_CameraSensor` |
| Infinigen | latest | https://github.com/princeton-vl/infinigen — scene generation only |

**Headless Vulkan is mandatory** or the editor exits immediately:
```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

Two conda environments:
```bash
# 1) spear-env — SPEAR / UE editor-side scripts
conda create -n spear-env python=3.11 -y && conda activate spear-env
pip install -r requirements-spear-env.txt
pip install -e /PATH/TO/spear/python          # the SPEAR python package

# 2) infinigen — offline geometry / A* / visualization (+ optional scene generation)
conda create -n infinigen python=3.11 -y && conda activate infinigen
pip install -r requirements-infinigen-env.txt
```

---

## 4. Data preparation

You need two things from the external deps:

1. **A built SPEAR/UE5.5.4 project** with a template Level that already registers a
   `NavMeshBoundsVolume` + `RecastNavMesh` (a fresh Level never bootstraps nav data; the pipeline
   duplicates and repurposes this template — see `build_level_infinigen.py` header).
2. **An Infinigen indoor USD export** (`export_scene.usdc`). See `configs/README_infinigen.md`.
   Any indoor USD works; just supply a top-down camera center (CX,CY), floor Z, and ortho
   half-width (HALT) — the demo values for M1/Multi are in `code/orchestrators/run_all.sh`.

Edit `code/sim/user_config_editor.yaml` — replace the `/PATH/TO/...` placeholders with your real
`UnrealEditor` executable and `SpearSim.uproject` paths.

---

## 5. Reproduce (execution flow)

```bash
export UE_DIR=/PATH/TO/UE5.5.4
export SPEAR=/PATH/TO/spear
export REPO=/PATH/TO/NavForge_TEST
export INFINIGEN_OUT=/PATH/TO/infinigen/outputs
export NAVFORGE_OUT=$REPO/results                 # where all artifacts land
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

# one scene:  run_scene.sh  TAG  USD  CX  CY  ZF  HALT
bash $REPO/code/orchestrators/run_scene.sh \
     M1 $INFINIGEN_OUT/my_export/export_scene.blend/export_scene.usdc 245 -1399 11 470

# or both demo scenes:
bash $REPO/code/orchestrators/run_all.sh
```

`run_scene.sh` runs the full 6-stage flow (extract → dup → build → navmesh → render → A\* → rollout).
Editor stages are launched detached and polled for a completion marker, then killed (UE editors hang
on exit). Switch conda env as noted in the script comments: **offline** stages (`extract_*`,
`astar_navplan`, `qc_navmesh`, `viz_*`, `overlay_topdown`) use the `infinigen` env; **editor/sim**
stages (`dup_template`, `build_level_infinigen`, `navmesh_on_infinigen`, `render_topdown`,
`embodied_rollout`) use `spear-env`.

Outputs (PNGs, CSVs, JSON, logs) all land in `$NAVFORGE_OUT`.

---

## 6. Known bugs & fixes (this test cycle)

### Bug 1 — navmesh ignored furniture (A\* walked through the bed)
**Cause.** `build_level` gave furniture *convex-decomposition* collision (8 hulls), which preserves
the concave gap **under** beds/desks; Recast lets an agent pass beneath an overhang with floor
clearance, so it meshed the floor under furniture. Verified: **17% (M1) / 26% (Multi)** of nav points
fell under furniture (a Y-flip `UE_Y=-USD_Y` was needed to compare geom vs nav frames).

**Fix (two layers).**
1. **Authoritative — the A\* planner** (`astar_navplan.py`) reads solid furniture from `geom_*.csv`
   (top>20cm & floor-contacting; rugs/mats/blankets/doors excluded by name), Y-flips to UE, and
   **carves footprints out of the navmesh grid** (inflated by the agent radius). Rugs stay walkable.
   Result: paths route **around** furniture (M1 1.37×, Multi 3.10× detour), embodied-traversable.
2. **Source navmesh** (`build_level_infinigen.py §4d` + `extract_furniture.py`) spawns a solid,
   nav-relevant obstacle box per furniture item, floor→above the nav volume (avoids "wall-top" nav
   islands; nav z stays flat).

**Honest limitation.** Solid boxes on the nav slab are only *partially* carved by Recast
(furniture-under points drop from ~17% to ~9%; the definitive UE tool is a `NavModifierVolume` with
`NavArea_Null`). This does **not** affect the deliverable: the A\* planner and the ego rollout (which
follows the A\* path) both avoid furniture — navigation decisions are made in the planner.

### Bug 2 — Multi too dark / ceilings not sealed
**Cause.** Ceilings had been hidden at build time so a top-down camera could see in → ego view showed
open sky; and there was no interior lighting for sealed rooms.

**Fix.**
- Ceilings are **kept sealed** in the Level (`build_level` no longer hides them by default; the
  `--hide-ceiling` flag is opt-in). Ego views now show real closed rooms. The ceiling **mesh and its
  (opaque Infinigen) material are never modified** — no transparent/reflective ceiling trick.
- **Realistic interior lighting** (the project renders with Lumen GI + ray-traced reflections, so
  realism comes from *shadows + GI bounce*, not brute intensity): one **shadow-casting** soft light
  per room (`--lightlm`, default **1200 lm**, warm 5000 K, `source_radius` for soft shadows) plus a
  real-time-capture `SkyLight` for ambient fill. Earlier defects and their cause: *flat/cartoonish* →
  `cast_shadows=False`; *blown-out floor* → excessive lumens (2600, and a first try at 40000 went pure
  white). With shadows on and ~1200 lm the scene reads as a real, naturally-lit room.
- **Top-down still works** without any fragile runtime toggling: the orthographic camera is placed
  **just below the ceiling** (`--camz`, floor+225 < ceiling ~268/290). Anything above a down-looking
  ortho camera is behind it and simply not rendered, so the roof drops out for free — again, no
  material change to the ceiling.

See `logs/research_log_2026-W26.md` (experiments `EXP-2026W26-005i … 005m`) for the full record,
parameters, and troubleshooting.

---

## 7. Repo layout

```
code/pipeline/     offline geometry extraction, A* planner, QC, visualization
code/sim/          SPEAR game-mode scripts (navmesh build, top-down render, embodied rollout) + user_config
code/tools/        run_editor_script.py (launch a python script inside the UE editor, headless)
code/orchestrators/run_scene.sh (one scene, 6 stages) · run_all.sh (both demo scenes)
configs/           wall_boxes_*, furniture_obst_*, camera_* (derived per-scene params) + Infinigen note
results/           RGB / depth / navmesh / A* / collision / wallmask PNGs, astar_path_*.csv, rollout_report_*.json
logs/              research_log_2026-W26.md (experiment log, bug reports, parameters, troubleshooting)
```

## 8. Notes & gotchas
- UE editors **hang on exit** in headless mode — orchestrators poll for a completion marker in the log,
  then `pkill` the editor. Adjust timeouts for slower machines.
- `ProjectionType` must be set with the string `"Orthographic"` (the numeric enum crashes SPEAR's JSON).
- Nav-obstacle boxes must be ≥22 cm thick so Recast's ~19 cm voxels can't leak through thin walls.
- The 1500-point navmesh is sparse for large scenes; the A\* grid applies a morphological *closing*
  (40 cm) **before** carving walls so doorway sampling-gaps reconnect through real openings (never
  through a wall).
