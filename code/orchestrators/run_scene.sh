#!/bin/bash
# End-to-end NavForge pipeline for ONE Infinigen scene.
# Prereqs (set as env vars, or edit here):
#   UE_DIR   : UnrealEngine 5.5.4 root           (contains Engine/Binaries/Linux/UnrealEditor)
#   SPEAR    : spear repo root                    (with cpp/unreal_projects/SpearSim/SpearSim.uproject)
#   REPO     : this NavForge_TEST repo root
#   NAVFORGE_OUT : output dir for all artifacts   (default $REPO/results)
# Args: TAG USD CX CY ZF HALT   e.g.  run_scene.sh M1 /path/export_scene.usdc 245 -1399 11 470
set +e
: "${UE_DIR:?set UE_DIR}"; : "${SPEAR:?set SPEAR}"; : "${REPO:?set REPO}"
export NAVFORGE_OUT="${NAVFORGE_OUT:-$REPO/results}"; mkdir -p "$NAVFORGE_OUT"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"  # headless Vulkan
TAG="$1"; USD="$2"; CX="$3"; CY="$4"; ZF="$5"; HALT="$6"
PIPE="$REPO/code/pipeline"; SIM="$REPO/code/sim"; RUN="$SPEAR/tools/run_editor_script.py"
LEVEL=/Game/Maps/InfinigenM1; DEST=/Game/Infinigen/M1_level

wk () { local log="$1" mk="$2" mx="$3"; shift 3
  setsid nohup "$@" > "$log" 2>&1 < /dev/null &
  local w=0; while [ $w -lt $mx ]; do grep -q "$mk" "$log" 2>/dev/null && { sleep 5; break; }
    grep -qE "Traceback|Fatal error" "$log" && { echo "ERR: $log"; tail -6 "$log"; break; }; sleep 4; w=$((w+4)); done
  pkill -9 -f "SpearSim.uproject" 2>/dev/null; pkill -9 -f UnrealEditor 2>/dev/null; sleep 4; }

# 0. offline geometry extraction (Infinigen USD -> geom/walls/furniture CSVs) — run in the 'infinigen' env
python "$PIPE/extract_scene_geometry.py" "$USD" "$NAVFORGE_OUT/geom_${TAG}.csv" "$TAG"
python "$PIPE/extract_walls.py"          "$USD" "$TAG"
python "$PIPE/extract_furniture.py"      "$TAG"
# 1. duplicate the nav-bootstrapped template level
wk "$NAVFORGE_OUT/${TAG}_dup.log"   "DUP DONE"        300 python "$RUN" --script "$PIPE/dup_template.py" --unreal-engine-dir "$UE_DIR" --launch-mode full --render-offscreen --level "$LEVEL" --dest "$DEST"
# 2. bake Infinigen geometry + walls + furniture obstacles + interior lights into the level (sealed ceiling)
wk "$NAVFORGE_OUT/${TAG}_build.log" "BUILD LEVEL DONE" 700 python "$RUN" --script "$PIPE/build_level_infinigen.py" --unreal-engine-dir "$UE_DIR" --launch-mode full --render-offscreen --map "$LEVEL" --usd "$USD" --level "$LEVEL" --dest "$DEST" --walls "$NAVFORGE_OUT/wall_boxes_${TAG}.csv" --furniture "$NAVFORGE_OUT/furniture_obst_${TAG}.csv" --lightlm 2600
# 3. build Recast navmesh + sample points (SPEAR game mode; run from SIM dir for its user_config)
( cd "$SIM" && wk "$NAVFORGE_OUT/${TAG}_nav.log" "VERDICT" 500 python navmesh_on_infinigen.py --n 1500 )
cp "$NAVFORGE_OUT/nav_points.csv" "$NAVFORGE_OUT/nav_points_${TAG}_walls.csv" 2>/dev/null
cp "$NAVFORGE_OUT/nav_path.csv"   "$NAVFORGE_OUT/nav_path_${TAG}.csv" 2>/dev/null
# 4. top-down RGB+depth (ortho camera placed BELOW the sealed ceiling)
( cd "$SIM" && wk "$NAVFORGE_OUT/${TAG}_render.log" "RENDER DONE" 400 python render_topdown.py --tag "$TAG" --cx "$CX" --cy "$CY" --zf "$ZF" --halt "$HALT" --camz 225 )
# 5. offline A* over the navmesh (carves furniture footprints) + figures — 'infinigen' env
python "$PIPE/astar_navplan.py" "$TAG"
python "$PIPE/qc_navmesh.py"    "$TAG"
python "$PIPE/collision_analysis.py" "$TAG"
python "$PIPE/viz_navmesh3.py" \
  "$NAVFORGE_OUT/nav_points_${TAG}_walls.csv" \
  "$NAVFORGE_OUT/geom_${TAG}.csv" \
  "$NAVFORGE_OUT/wall_boxes_${TAG}.csv" \
  "$NAVFORGE_OUT/nav_path_${TAG}.csv" \
  "$NAVFORGE_OUT" "$TAG" "$TAG"
python "$PIPE/overlay_topdown.py" "$TAG"
# 6. in-sim embodied rollout of the A* path (ego frames + Recast cross-validation)
( cd "$SIM" && wk "$NAVFORGE_OUT/${TAG}_roll.log" "ROLLOUT DONE" 500 python embodied_rollout.py --tag "$TAG" )
echo "DONE $TAG -> $NAVFORGE_OUT"
