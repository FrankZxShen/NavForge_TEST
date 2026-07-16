#!/bin/bash
# macOS launcher for the original NavForge one-scene pipeline.
#
# This file changes only platform orchestration. Every pipeline/editor/simulator
# script and every argument below matches run_scene.sh.
#
# Required environment variables:
#   UE_DIR       Unreal Engine 5.5 root
#   SPEAR        SPEAR repository root
#   REPO         NavForge_TEST repository root
# Optional:
#   NAVFORGE_OUT Output directory (default: $REPO/results)
#   INFINIGEN_ENV / SPEAR_ENV Conda environment names
#
# Args: TAG USD CX CY ZF HALT
set -e

: "${UE_DIR:?set UE_DIR}"
: "${SPEAR:?set SPEAR}"
: "${REPO:?set REPO}"

export NAVFORGE_OUT="${NAVFORGE_OUT:-$REPO/results}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$NAVFORGE_OUT/.matplotlib}"
unset VK_ICD_FILENAMES
mkdir -p "$NAVFORGE_OUT" "$MPLCONFIGDIR"

INFINIGEN_ENV="${INFINIGEN_ENV:-navforge-infinigen-mac}"
SPEAR_ENV="${SPEAR_ENV:-navforge-spear-mac}"

TAG="$1"
USD="$2"
CX="$3"
CY="$4"
ZF="$5"
HALT="$6"

PIPE="$REPO/code/pipeline"
SIM="$REPO/code/sim"
RUN="$SPEAR/tools/run_editor_script.py"
LEVEL=/Game/Maps/InfinigenM1
DEST=/Game/Infinigen/M1_level

if [ "$(uname -s)" != "Darwin" ]; then
  echo "ERR: run_scene_macos.sh requires macOS"
  exit 2
fi
if [ "$#" -ne 6 ]; then
  echo "usage: $0 TAG USD CX CY ZF HALT"
  exit 2
fi
if [ ! -f "$USD" ]; then
  echo "ERR: USD scene not found: $USD"
  exit 2
fi
if [ ! -x "$UE_DIR/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor" ]; then
  echo "ERR: UnrealEditor not found under UE_DIR: $UE_DIR"
  exit 2
fi
if [ ! -f "$UE_DIR/Engine/Plugins/Importers/USDImporter/Binaries/Mac/UnrealEditor-USDStageImporter.dylib" ]; then
  echo "ERR: the UE 5.5 macOS USD Importer plugin is not installed"
  exit 2
fi
if [ ! -f "$SPEAR/cpp/unreal_projects/SpearSim/SpearSim.uproject" ]; then
  echo "ERR: SpearSim.uproject not found under SPEAR: $SPEAR"
  exit 2
fi
if ! conda run -n "$INFINIGEN_ENV" python -c "from pxr import Usd; import numpy, scipy, matplotlib" >/dev/null 2>&1; then
  echo "ERR: invalid offline Conda environment: $INFINIGEN_ENV"
  exit 2
fi
if ! conda run -n "$SPEAR_ENV" python -c "import spear, spear_ext, numpy, scipy, cv2, yaml; assert spear.__can_import_spear_ext__" >/dev/null 2>&1; then
  echo "ERR: invalid SPEAR Conda environment: $SPEAR_ENV"
  exit 2
fi
if [ "${NAVFORGE_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "macOS preflight OK"
  echo "  USD: $USD"
  echo "  UE: $UE_DIR"
  echo "  SPEAR: $SPEAR"
  echo "  offline env: $INFINIGEN_ENV"
  echo "  simulator env: $SPEAR_ENV"
  exit 0
fi

offline_python() {
  conda run --no-capture-output -n "$INFINIGEN_ENV" python "$@"
}

# Run an editor/simulator command detached, poll its original completion marker,
# then clean up the UE process as in the Linux launcher. macOS has no `setsid`.
wk() {
  local log="$1" mk="$2" mx="$3"
  shift 3
  nohup "$@" >"$log" 2>&1 </dev/null &
  local pid=$!
  local w=0
  local rc=0
  local exited=0
  local completed=0
  while [ "$w" -lt "$mx" ]; do
    if grep -q "$mk" "$log" 2>/dev/null; then
      completed=1
      sleep 5
      break
    fi
    if grep -qE "Traceback|Fatal error|LogPython: Error|AttributeError" "$log" 2>/dev/null; then
      echo "ERR: $log"
      tail -6 "$log"
      rc=1
      break
    fi
    # On macOS the editor can exit cleanly before all Unreal log channels have
    # flushed the marker to redirected stdout. Treat a clean child exit as
    # stage completion instead of waiting for the Linux-oriented timeout.
    if ! kill -0 "$pid" 2>/dev/null; then
      if wait "$pid"; then
        rc=0
      else
        rc=$?
      fi
      exited=1
      if [ "$rc" -ne 0 ]; then
        echo "ERR: command exited $rc; see $log"
      elif grep -q "$mk" "$log" 2>/dev/null; then
        completed=1
      else
        echo "ERR: command exited without completion marker '$mk'; see $log"
        rc=1
      fi
      break
    fi
    sleep 4
    w=$((w + 4))
  done
  if [ "$w" -ge "$mx" ] && [ "$completed" -eq 0 ] && [ "$rc" -eq 0 ]; then
    echo "ERR: timed out waiting for '$mk'; see $log"
    rc=124
  fi
  if [ "$exited" -eq 0 ]; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  pkill -9 -f "SpearSim.uproject" 2>/dev/null || true
  pkill -9 -f "UnrealEditor" 2>/dev/null || true
  sleep 4
  return "$rc"
}

# 0. Offline geometry extraction.
offline_python "$PIPE/extract_scene_geometry.py" "$USD" "$NAVFORGE_OUT/geom_${TAG}.csv" "$TAG"
offline_python "$PIPE/extract_walls.py" "$USD" "$TAG"
offline_python "$PIPE/extract_furniture.py" "$TAG"

# 1. Duplicate the nav-bootstrapped template level.
wk "$NAVFORGE_OUT/${TAG}_dup.log" "DUP DONE" 300 \
  conda run --no-capture-output -n "$SPEAR_ENV" python \
  "$RUN" --script "$PIPE/dup_template.py" --unreal-engine-dir "$UE_DIR" \
  --launch-mode full --render-offscreen --map "-stdout -fullstdoutlogoutput" \
  --level "$LEVEL" --dest "$DEST"

# 2. Bake geometry, obstacles, and lights into the sealed level.
wk "$NAVFORGE_OUT/${TAG}_build.log" "BUILD LEVEL DONE" 700 \
  conda run --no-capture-output -n "$SPEAR_ENV" python \
  "$RUN" --script "$PIPE/build_level_infinigen.py" --unreal-engine-dir "$UE_DIR" \
  --launch-mode full --render-offscreen \
  --map "$LEVEL -EnablePlugins=USDImporter -stdout -fullstdoutlogoutput" \
  --usd "$USD" --level "$LEVEL" \
  --dest "$DEST" --walls "$NAVFORGE_OUT/wall_boxes_${TAG}.csv" \
  --furniture "$NAVFORGE_OUT/furniture_obst_${TAG}.csv" --lightlm 2600

# 3. Build and sample the live Recast navmesh.
(
  cd "$SIM" || exit
  wk "$NAVFORGE_OUT/${TAG}_nav.log" "VERDICT" 500 \
    conda run --no-capture-output -n "$SPEAR_ENV" python navmesh_on_infinigen.py --n 1500
)
cp "$NAVFORGE_OUT/nav_points.csv" "$NAVFORGE_OUT/nav_points_${TAG}_walls.csv" 2>/dev/null
cp "$NAVFORGE_OUT/nav_path.csv" "$NAVFORGE_OUT/nav_path_${TAG}.csv" 2>/dev/null

# 4. Render top-down RGB and depth below the sealed ceiling.
(
  cd "$SIM" || exit
  wk "$NAVFORGE_OUT/${TAG}_render.log" "RENDER DONE" 400 \
    conda run --no-capture-output -n "$SPEAR_ENV" python \
    render_topdown.py --tag "$TAG" --cx "$CX" --cy "$CY" \
    --zf "$ZF" --halt "$HALT" --camz 225
)

# 5. Run the original offline A* and visualizations.
offline_python "$PIPE/astar_navplan.py" "$TAG"
offline_python "$PIPE/qc_navmesh.py" "$TAG"
offline_python "$PIPE/collision_analysis.py" "$TAG"
offline_python "$PIPE/viz_navmesh3.py" \
  "$NAVFORGE_OUT/nav_points_${TAG}_walls.csv" \
  "$NAVFORGE_OUT/geom_${TAG}.csv" \
  "$NAVFORGE_OUT/wall_boxes_${TAG}.csv" \
  "$NAVFORGE_OUT/nav_path_${TAG}.csv" \
  "$NAVFORGE_OUT" "$TAG" "$TAG"
offline_python "$PIPE/overlay_topdown.py" "$TAG"

# 6. Run the original embodied rollout and Recast cross-validation.
(
  cd "$SIM" || exit
  wk "$NAVFORGE_OUT/${TAG}_roll.log" "ROLLOUT DONE" 500 \
    conda run --no-capture-output -n "$SPEAR_ENV" python embodied_rollout.py --tag "$TAG"
)

echo "DONE $TAG -> $NAVFORGE_OUT"
