# NavForge macOS reproduction

This keeps the original NavForge pipeline and algorithm scripts unchanged. The
macOS-specific files only select the two Conda environments, configure SPEAR to
use the local Unreal Editor app, and replace Linux-only process orchestration.

## Installed environments

- `navforge-infinigen-mac`: Python 3.11 plus the exact versions in
  `requirements-infinigen-env.txt`.
- `navforge-spear-mac`: Python 3.11 plus the exact versions in
  `requirements-spear-env.txt` and editable `spear-sim` from the local SPEAR
  repository. The local native `spear/python_ext` package is also installed;
  external Python clients require it to connect to the SPEAR RPC server.

## Local paths

```bash
export UE_DIR="/Users/Shared/Epic Games/UE_5.5"
export SPEAR="/Users/zxshen/Documents/Unreal_controller/spear"
export REPO="/Users/zxshen/Documents/Unreal_controller/NavForge_TEST"
export NAVFORGE_OUT="$REPO/results-macos"
```

The SPEAR game-mode scripts use `code/sim/user_config_editor.yaml`, which is
configured for these local UE and SPEAR paths. macOS uses Metal, so the Linux
`VK_ICD_FILENAMES` setting is intentionally absent. The Mac config also keeps
the loaded game world ticking: UE 5.5 Mac otherwise leaves imported mesh build
tasks pending while SPEAR's default paused state is active.

## Run one scene

An exported Infinigen USD is required:

```bash
bash "$REPO/code/orchestrators/run_scene_macos.sh" \
  M1 \
  "/Users/zxshen/Documents/Unreal_controller/infinigen/output/indoors/coarse/export_scene.usdc" \
  825 -1075 14 1150
```

The six stages and their arguments are identical to `run_scene.sh`; only the
platform launcher differs. The script checks the USD, UE, SPEAR, and both Conda
environments before starting Unreal. During the USD bake it enables UE 5.5's
bundled `USDImporter` plugin for that editor process with
`-EnablePlugins=USDImporter`; the SPEAR project file is not modified.

To run those checks without launching Unreal, set `NAVFORGE_PREFLIGHT_ONLY=1`.

## Run the two original demos

```bash
export INFINIGEN_OUT=/absolute/path/to/infinigen/outputs
bash "$REPO/code/orchestrators/run_all_macos.sh"
```

The source USD files are external assets and are not included in this repository.

## Validation on this Mac

- Both Conda environments pass their import checks and `pip check`.
- Original Stage 1 ran in UE 5.5.4/Metal and created
  `/Game/Maps/InfinigenM1` from the original `debug_0000` template.
- The original `navmesh_on_infinigen.py` connected through native SPEAR RPC and
  returned 100/100 navigable and 100/100 reachable points in a template-map
  smoke test (`NAVIGABLE`).
- The supplied 1.2 GB Infinigen USD was parsed offline as 221 meshes. The
  original Stage 2 then imported and sealed the scene in UE, produced 303 UE
  assets (about 464 MB), saved `/Game/Maps/InfinigenM1`, and emitted
  `BUILD LEVEL DONE`.
- The complete one-command Stage 0–6 run exits successfully on this Mac. Recast
  returns 1500/1500 navigable and 1500/1500 reachable samples (`NAVIGABLE`),
  spanning about 16.77 x 20.19 m at floor height.
- The final sampled A* route is 582.8 cm (487.0 cm straight-line distance,
  1.197 detour ratio) with 100% navmesh support. Live Recast validates all 3/3
  route segments and reports a 554.7 cm full route; the embodied rollout saves
  all eight requested ego frames.
- Top-down RGB and depth are both 1024 x 1024; depth has a 100% finite-pixel
  fraction. QC reports 80/1500 (5%) samples outside room-floor footprints and
  one out-of-room furniture bounding box out of 149.
