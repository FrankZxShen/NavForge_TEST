#!/usr/bin/env bash
# Card 24 E: assemble the merged verl overlay into an INDEPENDENT directory.
#   * Idempotent: re-running produces byte-identical build/ (build/ is rebuilt).
#   * Never modifies SAGE, Holodeck, or the installed verl in place.
# Output: <this-repo>/verl_patch/build/verl  (a self-contained `verl` package)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_DIR="$REPO_ROOT/verl_patch"
BUILD_DIR="$PATCH_DIR/build"
OUT_VERL="$BUILD_DIR/verl"

# --- inputs ---------------------------------------------------------------
SAGE_ROOT="${SAGE_ROOT:-/workdir/szx/SAGE}"
SAGE_VERL="$SAGE_ROOT/Evolution/verl"
INSTALLED_VERL="${INSTALLED_VERL:-/home/whj/szx_project/EasyR1/src/verl/verl}"
MODELS_DIR="$INSTALLED_VERL/models"

if [ ! -d "$SAGE_VERL" ]; then
  echo "[setup_overlay] FAIL: SAGE verl not found at $SAGE_VERL" >&2
  exit 2
fi
if [ ! -d "$MODELS_DIR" ]; then
  echo "[setup_overlay] FAIL: verl models not found at $MODELS_DIR" >&2
  exit 2
fi

# --- build (idempotent: wipe then reassemble) ------------------------------
rm -rf "$BUILD_DIR"
mkdir -p "$OUT_VERL"
cp -r "$SAGE_VERL"/. "$OUT_VERL"/
cp -r "$MODELS_DIR" "$OUT_VERL/models"

# apply the 2-field config patch
if ! patch -s -d "$OUT_VERL" -p0 < "$PATCH_DIR/config_fields.diff"; then
  echo "[setup_overlay] FAIL: config patch did not apply cleanly" >&2
  exit 2
fi

# --- verify ----------------------------------------------------------------
# Use the szxnzero env python (has ray/torch/verl deps); override with VERL_PYTHON.
VERL_PYTHON="${VERL_PYTHON:-python}"
if [ "$VERL_PYTHON" = "python" ]; then
  VERL_PYTHON="conda run -n szxnzero python"
fi
check="$(PYTHONPATH="$BUILD_DIR" $VERL_PYTHON "$PATCH_DIR/_verify_overlay.py")"
echo "[setup_overlay] $check"

echo "[setup_overlay] changed files (vs SAGE verl, pycache ignored):"
diff -rq "$SAGE_VERL" "$OUT_VERL" 2>/dev/null \
  | grep -v "Only in $OUT_VERL" | grep -v "__pycache__" || true
echo "[setup_overlay] done -> $OUT_VERL"
