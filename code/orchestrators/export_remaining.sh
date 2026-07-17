#!/bin/bash
source /home/joey_tr/anaconda3/etc/profile.d/conda.sh
conda activate infinigen
cd /mnt/data/joey_tr/zhixuan/infinigen
SC=/tmp/claude-1007/-mnt-data-joey-tr-zhixuan/dc5a97ac-a58a-423c-962c-56c462dd89ff/scratchpad
HASHES="2bcef6dc d65ecde 5528dc02 c67cad4 2052c843 22f47ddc 743adc31 6401c066"
for h in $HASHES; do
  ( python -m infinigen.tools.export --input_folder outputs/indoors_dataset/10scenes/$h/fine \
      --output_folder outputs/${h}_usd -f usdc -r 1024 > "$SC/export_${h}.log" 2>&1
    echo "EXPORT DONE $h" >> "$SC/export_${h}.log" ) &
done
wait
echo "ALL EXPORTS DONE"
for h in $HASHES; do
  sz=$(du -sh outputs/${h}_usd/export_scene.blend/export_scene.usdc 2>/dev/null | cut -f1)
  echo "$h: ${sz:-MISSING}"
done
