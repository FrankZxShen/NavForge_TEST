#
# Step 1 of the navigable-level build: duplicate a known-good nav scene (debug_0000) to our level
# path WITHOUT loading it (load_level right after duplicate segfaults on GC). The edit pass runs in a
# second editor launch with --map /Game/Maps/InfinigenM1 so the map loads cleanly at startup.
#
import sys
import unreal


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


TEMPLATE = "/Game/SPEAR/Scenes/debug_0000/Maps/debug_0000"
LEVEL_PATH = _arg("--level", "/Game/Maps/InfinigenM1")
DEST = _arg("--dest", "/Game/Infinigen/M1_level")
log = unreal.log

for stale in [LEVEL_PATH, DEST]:
    try:
        if unreal.EditorAssetLibrary.does_directory_exist(stale):
            unreal.EditorAssetLibrary.delete_directory(stale)
            log("deleted stale dir %s" % stale)
        elif unreal.EditorAssetLibrary.does_asset_exist(stale):
            unreal.EditorAssetLibrary.delete_asset(stale)
            log("deleted stale asset %s" % stale)
    except Exception as e:
        unreal.log_warning("delete %s failed: %s" % (stale, e))

dup = unreal.EditorAssetLibrary.duplicate_asset(TEMPLATE, LEVEL_PATH)
log("duplicated %s -> %s : %s" % (TEMPLATE, LEVEL_PATH, dup is not None))
unreal.EditorAssetLibrary.save_asset(LEVEL_PATH)
log("saved %s" % LEVEL_PATH)
log("DUP DONE")
