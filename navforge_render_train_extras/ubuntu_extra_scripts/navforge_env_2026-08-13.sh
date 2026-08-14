# NavForge Ubuntu run · 2026-08-13 · 用法: source 这个文件
export NAVFORGE=/mnt/data/joey_tr/zhixuan/NavForge_TEST
export WORK=/mnt/data/joey_tr/zhixuan/navforge_work
export CORPUS=$WORK/corpus
# 注意：SAGE 不在 $NAVFORGE 里，是独立仓库 SAGE_Pro/SAGE。打补丁时 cd 到 SAGE_ROOT_PARENT。
export SAGE_ROOT=/mnt/data/joey_tr/zhixuan/SAGE_Pro/SAGE
export SAGE_ROOT_PARENT=/mnt/data/joey_tr/zhixuan/SAGE_Pro
export PACK_TAR=/mnt/data/joey_tr/zhixuan/data/Train_DATA/navforge_upload_2026-08-13.tar.gz
mkdir -p "$WORK"
echo "[env] NAVFORGE=$NAVFORGE"
echo "[env] WORK=$WORK"
echo "[env] SAGE_ROOT=$SAGE_ROOT"
echo "[env] PACK_TAR=$PACK_TAR"
