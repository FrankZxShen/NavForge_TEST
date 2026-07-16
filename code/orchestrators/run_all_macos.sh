#!/bin/bash
# Reproduce both original demo scenes on macOS.
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
: "${INFINIGEN_OUT:?set INFINIGEN_OUT (Infinigen outputs dir)}"

bash "$HERE/run_scene_macos.sh" \
  M1 "$INFINIGEN_OUT/my_export/export_scene.blend/export_scene.usdc" 245 -1399 11 470
bash "$HERE/run_scene_macos.sh" \
  Multi "$INFINIGEN_OUT/6b746232_usd/export_scene.blend/export_scene.usdc" 700 -950 8 1050
