#!/bin/bash
# Run on the LOGIN node (compute nodes have no internet): fetch S2RGB/LULC/NDVI for the first N train shards.
# NB: one `hf download` per modality -- passing several --include patterns silently drops the first one.
cd ~/ai512 && . .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=1
N=${1:-60}
for i in $(seq 1 $N); do
  s=$(printf "ssl4eos12_shard_%06d" $i)
  for m in S2RGB LULC NDVI; do
    hf download embed2scale/SSL4EO-S12-v1.1 --repo-type dataset --local-dir data/ssl4eo \
       --include "train/${m}/${s}.tar" > /dev/null 2>&1
  done
  echo "$(date +%T) shard $i done $(du -sh data/ssl4eo 2>/dev/null | cut -f1)"
done
echo DOWNLOAD_COMPLETE
