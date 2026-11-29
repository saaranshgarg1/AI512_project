"""Turn SSL4EO-S12 v1.1 webdataset shards + Llama3 captions into an agri/grassland training set.

For every location x season it:
  * filters to agriculture / grassland using ESRI LULC pixels (Crops + Rangeland >= --min_agri)
    OR Overture `classes` tags (farmland, meadow, orchard, ...), and drops cloudy scenes,
  * writes the S2 RGB patch as JPEG (+ an NDVI false-colour JPEG for the input-ablation),
  * emits caption rows (target = Llama3 caption) and GROUNDED VQA rows computed from LULC/NDVI,
    with hedged targets ("probably yes") when the physical measurement is within a margin of the
    decision threshold  <-- the novelty (see README).

Run (HPC, one process per shard):
  python src/prep_ssl4eo.py --root data/ssl4eo --split val --captions data/captions/val.parquet \
      --out data/agri --workers 60
"""
import argparse, os, io, tarfile, tempfile, json, glob, re
from multiprocessing import Pool
import numpy as np, pandas as pd, xarray as xr
from PIL import Image

LULC = dict(nodata=0, water=1, trees=2, flooded=3, crops=4, built=5, bare=6, snow=7, clouds=8, range=9)
AG_CLASSES = {"farmland", "farmyard", "meadow", "orchard", "grassland", "grass", "vineyard",
              "allotments", "plant_nursery", "greenhouse_horticulture", "animal_keeping"}

# (qtype, question, paraphrase, threshold, hedge-margin)
QA = [
    ("crop_major", "is most of this area cropland?", "does farmland cover the majority of the image?", 0.50, 0.10),
    ("grass", "is there grassland or pasture in this image?", "can you see any rangeland or meadow here?", 0.10, 0.05),
    ("water", "is there standing water in this image?", "is any open water visible in the scene?", 0.02, 0.01),
    ("green", "is the vegetation in the fields green and dense?", "do the crops look lush and healthy?", 0.50, 0.07),
    ("bare", "are most of the fields bare soil?", "is most of the farmland bare right now?", 0.50, 0.10),
    ("drydown", "is the vegetation drier than at its peak season?", "has the field vegetation dried down compared with its peak?", 0.30, 0.08)  # 1 - NDVI/peak NDVI,
]


def open_member(tf, name, tmp):
    p = os.path.join(tmp, os.path.basename(os.path.dirname(tf.name)) + "_" + name)
    with open(p, "wb") as f: f.write(tf.extractfile(name).read())
    return xr.open_zarr(p)


def to_rgb8(a):
    """S2RGB is already uint8-ish; robust-stretch anything else."""
    a = np.asarray(a, dtype=np.float32)
    if a.max() > 255 or a.dtype != np.uint8:
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        a = (a - lo) / max(hi - lo, 1e-6) * 255
    return np.clip(a, 0, 255).astype(np.uint8)


def ndvi_false_colour(ndvi, rgb):
    """(NDVI, R, G) pseudo-RGB: keeps spatial texture, injects the NIR signal BLIP never sees."""
    n = np.nan_to_num((ndvi + 0.2) / 1.2, nan=0).clip(0, 1) * 255
    return np.stack([n, rgb[..., 0], rgb[..., 1]], -1).astype(np.uint8)


def answer(val, thr, margin):
    hard = "yes" if val >= thr else "no"
    amb = abs(val - thr) < margin
    return (f"uncertain, probably {hard}" if amb else hard), hard, bool(amb)


_CAPS = {}


def load_captions(path):
    """Loaded once per worker process (the train parquet is ~1M rows)."""
    if path not in _CAPS:
        _CAPS[path] = (pd.read_parquet(path, columns=["sample_id", "time_id", "classes", "caption",
                                                     "question_1", "question_2", "question_3"]
                                      ).drop_duplicates(["sample_id", "time_id"])  # 1 duplicate key in train makes
                                      .set_index(["sample_id", "time_id"]).sort_index())  # .loc return DataFrames!
    return _CAPS[path]


def process_shard(job):
    a, shard = job
    rows = []
    caps = load_captions(a.captions)
    tfs = {m: tarfile.open(os.path.join(a.root, a.split, m, shard)) for m in ("S2RGB", "LULC", "NDVI")}
    names = [n for n in tfs["S2RGB"].getnames() if n.endswith(".zarr.zip")]
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        for name in names:
            try:
                ds = {m: open_member(tf, name, tmp) for m, tf in tfs.items()}
            except KeyError:
                continue
            sid = int(str(ds["S2RGB"]["sample"].values))
            lat, lon = float(ds["S2RGB"].center_lat), float(ds["S2RGB"].center_lon)
            rgb_all = ds["S2RGB"].bands.values  # (T, 3, H, W)
            lulc_all = ds["LULC"].bands.values[:, 0]  # (T, H, W)
            ndvi_all = ds["NDVI"].bands.values[:, 0].astype(np.float32)
            T = rgb_all.shape[0]
            agri_masks = [(l == LULC["crops"]) | (l == LULC["range"]) for l in lulc_all]
            med = [float(np.nanmedian(ndvi_all[t][agri_masks[t]])) if agri_masks[t].sum() > 50 else np.nan
                   for t in range(T)]
            peak = np.nanmax(med) if np.isfinite(med).any() else np.nan
            for t in range(T):
                if (sid, t) not in caps.index: continue
                c = caps.loc[(sid, t)]
                assert isinstance(c, pd.Series), "caption index must be unique"
                l = lulc_all[t]; n = l.size
                f = {k: float((l == v).sum() / n) for k, v in LULC.items()}
                agri_frac = f["crops"] + f["range"]
                tag_ag = any(x.strip() in AG_CLASSES for x in str(c.classes).split(","))
                if f["clouds"] > 0.10 or f["snow"] > 0.20 or f["built"] > 0.35: continue
                if not (agri_frac >= a.min_agri or (tag_ag and agri_frac >= a.min_agri / 3)): continue

                rgb = to_rgb8(np.moveaxis(rgb_all[t], 0, -1))
                stem = f"{sid:07d}_{t}"
                d = os.path.join(a.out, "img", stem[:3]); os.makedirs(d, exist_ok=True)
                img = os.path.join(d, stem + ".jpg"); Image.fromarray(rgb).save(img, quality=92)
                img_n = os.path.join(d, stem + "_ndvi.jpg")
                Image.fromarray(ndvi_false_colour(ndvi_all[t], rgb)).save(img_n, quality=92)

                base = dict(img=img, img_ndvi=img_n, loc=sid, time=t, lat=lat, lon=lon,
                            crop_frac=f["crops"], range_frac=f["range"], water_frac=f["water"],
                            ndvi_med=med[t], ndvi_peak=peak, overture=str(c.classes))
                rows.append(dict(base, task="cap", question="", answer=str(c.caption), hard_answer="",
                                 ambiguous=False, qtype="caption", question_para=""))
                for i in (1, 2, 3):  # LLaVA free-form QA, kept for completeness (noisy, not used for acc)
                    q = str(c[f"question_{i}"]); qq, _, aa = q.partition("?")
                    rows.append(dict(base, task="llava_qa", question=qq.strip() + "?", answer=aa.strip(),
                                     hard_answer="", ambiguous=False, qtype=f"llava{i}", question_para=""))
                vals = dict(crop_major=f["crops"], grass=f["range"], water=f["water"] + f["flooded"],
                            green=med[t],
                            bare=(float((ndvi_all[t][agri_masks[t]] < 0.25).mean()) if agri_masks[t].sum() > 50 else np.nan),
                            drydown=(1 - med[t] / peak if np.isfinite(med[t]) and peak > 0.2 else np.nan))
                for qt, q, qp, thr, m in QA:
                    v = vals[qt]
                    if not np.isfinite(v): continue
                    ans, hard, amb = answer(v, thr, m)
                    rows.append(dict(base, task="vqa", question=q, question_para=qp, answer=ans,
                                     hard_answer=hard, ambiguous=amb, qtype=qt, measure=float(v)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ssl4eo"); ap.add_argument("--split", default="val")
    ap.add_argument("--captions", required=True); ap.add_argument("--out", default="data/agri")
    ap.add_argument("--min_agri", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tmp", default=None)
    ap.add_argument("--tag", default="", help="suffix for the manifest file (array jobs)")
    ap.add_argument("--shards", default="*", help="glob, e.g. 'ssl4eos12_shard_0000[0-4]*' to do a slice")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, a.split, "S2RGB", a.shards + ".tar")))
    print(len(shards), "shards")
    out = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process_shard, [(a, s) for s in shards])):
            out += r; print(f"shard {i+1}/{len(shards)}: total rows {len(out)}", flush=True)
    df = pd.DataFrame(out)
    if df.empty: print("no rows"); raise SystemExit
    path = os.path.join(a.out, f"manifest_{a.split}{a.tag}.jsonl")
    df.to_json(path, orient="records", lines=True)
    print("wrote", path, df.task.value_counts().to_dict())
    if (df.task == "vqa").any():
        v = df[df.task == "vqa"]
        print(v.groupby("qtype").agg(n=("answer", "size"), yes=("hard_answer", lambda s: (s == "yes").mean()),
                                     amb=("ambiguous", "mean")).round(3))
