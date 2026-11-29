"""Stream SSL4EO-S12 v1.1 train shards from Hugging Face -> agri subset, without keeping raw tars.
Each worker: download S2RGB/LULC/NDVI tar of one shard -> prep_ssl4eo.process_shard -> delete tars.

python src/stream_prep.py --shards 1-60 --out /tmp/agri --raw /tmp/raw --workers 4
"""
import argparse, os, sys, time
from multiprocessing import Pool
import pandas as pd
from huggingface_hub import hf_hub_download
sys.path.insert(0, os.path.dirname(__file__))
import prep_ssl4eo as P

ap = argparse.ArgumentParser()
ap.add_argument("--shards", default="1-60"); ap.add_argument("--split", default="train")
ap.add_argument("--out", default="/tmp/agri"); ap.add_argument("--raw", default="/tmp/raw")
ap.add_argument("--captions", default=None); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--min_agri", type=float, default=0.30)
a = ap.parse_args()
lo, hi = map(int, a.shards.split("-"))
if a.captions is None:
    a.captions = hf_hub_download("ibm-esa-geospatial/Llama3-SSL4EO-S12-v1.1-captions",
                                 f"{'train' if a.split == 'train' else 'val'}.parquet", repo_type="dataset")
a.root, a.tmp = a.raw, a.raw
os.makedirs(a.out, exist_ok=True); os.makedirs(a.raw, exist_ok=True)


def job(i):
    shard = f"ssl4eos12_shard_{i:06d}.tar"
    paths = []
    for m in ("S2RGB", "LULC", "NDVI"):
        for attempt in range(4):
            try:
                paths.append(hf_hub_download("embed2scale/SSL4EO-S12-v1.1", f"{a.split}/{m}/{shard}",
                                             repo_type="dataset", local_dir=a.raw)); break
            except Exception as e:
                print("retry", shard, m, e, flush=True); time.sleep(10 * (attempt + 1))
    rows = P.process_shard((a, shard)) if len(paths) == 3 else []
    for p in paths:
        try: os.remove(p)
        except OSError: pass
    return i, rows


t0 = time.time(); out = []
with Pool(a.workers) as pool:
    for k, (i, rows) in enumerate(pool.imap_unordered(job, range(lo, hi + 1))):
        out += rows
        print(f"[{time.time()-t0:6.0f}s] shard {i} ({k+1}/{hi-lo+1}) rows={len(out)}", flush=True)
df = pd.DataFrame(out)
for c in ("img", "img_ndvi"):
    df[c] = df[c].str.replace(a.out.rstrip("/") + "/", "", regex=False)
path = os.path.join(a.out, f"manifest_{a.split}.jsonl")
df.to_json(path, orient="records", lines=True)
print("wrote", path, df.task.value_counts().to_dict(), "locations", df["loc"].nunique())
v = df[df.task == "vqa"]
print(v.groupby("qtype").agg(n=("answer", "size"), yes=("hard_answer", lambda s: (s == "yes").mean()),
                             amb=("ambiguous", "mean")).round(3).to_string())
