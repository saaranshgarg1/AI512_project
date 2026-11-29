#!/bin/bash
# After the array job: merge per-shard manifests, rewrite image paths relative to the dataset root,
# and pack everything for a Kaggle dataset upload.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python - <<'EOF'
import glob, pandas as pd
fs = sorted(glob.glob("data/agri_train/manifest_train_*.jsonl"))
df = pd.concat([pd.read_json(f, lines=True) for f in fs], ignore_index=True)
for c in ("img", "img_ndvi"):
    df[c] = df[c].str.replace("data/agri_train/", "", regex=False)   # relative to dataset root
df.to_json("data/agri_train/manifest_train.jsonl", orient="records", lines=True)
print(len(fs), "shards", df.task.value_counts().to_dict(), "locations", df["loc"].nunique())
EOF
# Kaggle: pip install kaggle; put ~/.kaggle/kaggle.json; then
#   kaggle datasets init -p data/agri_train   (edit id/title in dataset-metadata.json)
#   kaggle datasets create -p data/agri_train --dir-mode zip
echo "ready: data/agri_train (img/ + manifest_train.jsonl). du:"; du -sh data/agri_train
