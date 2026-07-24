#!/bin/bash
# Reproduce both demo scenes. Set UE_DIR / SPEAR / REPO / INFINIGEN_OUT first (see README).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${INFINIGEN_OUT:?set INFINIGEN_OUT (Infinigen outputs dir)}"
bash "$HERE/run_scene.sh" M1    "$INFINIGEN_OUT/my_export/export_scene.blend/export_scene.usdc"    245 -1399 11 470
bash "$HERE/run_scene.sh" Multi "$INFINIGEN_OUT/6b746232_usd/export_scene.blend/export_scene.usdc"  700  -950  8 1050
