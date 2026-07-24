#!/bin/bash
source /home/joey_tr/anaconda3/etc/profile.d/conda.sh
conda activate infinigen
cd /mnt/data/joey_tr/zhixuan/spear/pipeline
OUT=/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out
declare -A MAP=( [2bcef6dc]=Trap2 [5528dc02]=Trap3 [c67cad4]=Trap4 [2052c843]=Trap5 [22f47ddc]=Trap6 [743adc31]=Trap7 [6401c066]=Trap8 )
for h in "${!MAP[@]}"; do
  tag=${MAP[$h]}
  usd=/mnt/data/joey_tr/zhixuan/infinigen/outputs/${h}_usd/export_scene.blend/export_scene.usdc
  echo "=== $tag ($h) ==="
  python extract_scene_geometry.py "$usd" "$OUT/geom_${tag}.csv" "$tag" 2>&1 | grep -E "meshes=|footprint|GEOM|INTEGRITY"
  python extract_walls.py "$usd" "$tag" 2>&1 | grep -E "wall meshes|merged into|wrote"
  python extract_furniture.py "$tag" 2>&1
done
echo "EXTRACT_BATCH_DONE"
