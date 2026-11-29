#!/bin/bash
# Stream-process the SSL4EO-S12 v1.1 TRAIN split on the CPU nodes:
#   for each shard: download RGB+LULC+NDVI tars (~2.1 GB) -> filter agri -> write JPEG+QA -> delete tars.
# 477 shards split into an array of 16 tasks (~30 shards each); 2 nodes x 32 cores.
#
#   sbatch hpc/prep_train.slurm          (then: bash hpc/merge.sh)
#
# !! CHECK on Indus: partition name (`sinfo`), whether COMPUTE nodes have internet.
#    If they do NOT, run hpc/download_train.sh on the login/transfer node first and set STREAM=0.
#SBATCH --job-name=agri-prep
#SBATCH --partition=small
#SBATCH --array=0-5               # 6 tasks x 10 shards (60-shard subset)
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prep_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=1 OMP_NUM_THREADS=1
STREAM=${STREAM:-0}   # Indus compute nodes have NO internet -> download on login node first
RAW=${SCRATCH:-$PWD}/raw_${SLURM_ARRAY_TASK_ID}; mkdir -p "$RAW" logs data/agri_train
N=${NSHARDS:-60}; PER=$(( (N + 5) / 6 ))
START=$(( SLURM_ARRAY_TASK_ID * PER + 1 )); END=$(( START + PER - 1 )); (( END > N )) && END=$N

for i in $(seq $START $END); do
  s=$(printf "ssl4eos12_shard_%06d" $i)
  [ -f data/agri_train/manifest_train_${s}.jsonl ] && continue          # resumable
  if [ "$STREAM" = 1 ]; then
    hf download embed2scale/SSL4EO-S12-v1.1 --repo-type dataset --local-dir "$RAW" \
      --include "train/S2RGB/${s}.tar" "train/LULC/${s}.tar" "train/NDVI/${s}.tar" > /dev/null
    ROOT=$RAW
  else
    ROOT=data/ssl4eo
  fi
  python src/prep_ssl4eo.py --root "$ROOT" --split train --captions data/captions/train.parquet \
      --out data/agri_train --shards "$s" --tag "_${s}" --workers 1 --tmp "$RAW"
  [ "$STREAM" = 1 ] && rm -f "$RAW"/train/*/"${s}.tar"
done
