"""Shared helpers: manifest IO, spatial-block cross-validation, answer normalisation."""
import json, os, re, random
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

IMG_ROOT = os.environ.get("IMG_ROOT", "")      # Kaggle: /kaggle/input/<dataset>
IMG_COL = os.environ.get("IMG_COL", "img")     # "img_ndvi" = (NDVI,R,G) false-colour input ablation


def img_path(r):
    return os.path.join(IMG_ROOT, r[IMG_COL])


CAP_MODEL = "Salesforce/blip-image-captioning-base"
VQA_MODEL = "Salesforce/blip-vqa-base"
DEC_BOS = 30522  # BLIP text_config.bos_token_id ([DEC])

# LoRA targets. BLIP vision encoder uses a fused `qkv` + `projection`;
# BLIP text (BERT-style) uses query/key/value in both self- and cross-attention.
LORA_TARGETS = {
    "text": r".*text_(decoder|encoder).*\.(query|value)$",
    "text+vision": r".*(text_(decoder|encoder).*\.(query|value)|vision_model.*\.qkv)$",
}


def read_manifest(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_json(path, lines=True)


def spatial_folds(df, k=5, seed=0, block_deg=1.0):
    """Dynamic grouped K-fold: all 4 seasons of a location AND all locations in the
    same ~1deg x 1deg block share a fold -> no seasonal or neighbourhood leakage.
    Re-drawn from `seed` every run (the brief forbids reusing a static split)."""
    blk = (np.floor(df.lat / block_deg).astype(int).astype(str) + "_" +
           np.floor(df.lon / block_deg).astype(int).astype(str))
    blocks = blk.unique().tolist()
    random.Random(seed).shuffle(blocks)
    fold_of = {b: i % k for i, b in enumerate(blocks)}
    return blk.map(fold_of).values


YES = {"yes", "yeah", "true", "definitely", "certainly"}
NO = {"no", "none", "false", "not"}
HEDGE = re.compile(r"\b(probably|likely|possibly|maybe|uncertain|unclear|perhaps|partly|some)\b")


def norm_answer(a: str) -> str:
    """Map free text to {yes, no, hedge-yes, hedge-no, hedge, other}."""
    a = a.lower().strip()
    hedged = bool(HEDGE.search(a))
    toks = set(re.findall(r"[a-z]+", a))
    pol = "yes" if toks & YES else "no" if toks & NO else None
    if hedged:
        return f"hedge-{pol}" if pol else "hedge"
    return pol or "other"


class ManifestDS(Dataset):
    def __init__(self, df, processor, task, max_len=96, train=False):  # Llama3 captions ~50 words ≈ 70 tokens
        self.df, self.p, self.task, self.max_len, self.train = df.reset_index(drop=True), processor, task, max_len, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(img_path(r)).convert("RGB")
        if self.train:
            if random.random() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5: img = img.transpose(Image.FLIP_TOP_BOTTOM)
        if self.task == "cap":
            enc = self.p(images=img, text=r.answer, padding="max_length", truncation=True,
                         max_length=self.max_len, return_tensors="pt")
            ids = enc.input_ids[0].clone()
            ids[0] = DEC_BOS  # generate() starts from [DEC]; train the same way (as original BLIP)
            lab = ids.clone(); lab[enc.attention_mask[0] == 0] = -100
            return dict(pixel_values=enc.pixel_values[0], input_ids=ids,
                        attention_mask=enc.attention_mask[0], labels=lab)
        enc = self.p(images=img, text=r.question, padding="max_length", truncation=True,
                     max_length=32, return_tensors="pt")
        dec = self.p.tokenizer(r.answer, padding="max_length", truncation=True, max_length=8,
                               return_tensors="pt").input_ids[0]
        dec[0] = DEC_BOS  # generate() starts from [DEC] (30522), not [CLS]; original BLIP does the same
        lab = dec.clone(); lab[dec == self.p.tokenizer.pad_token_id] = -100
        # BlipForQuestionAnswering feeds `labels` as decoder inputs when decoder_input_ids is
        # absent, so -100 would crash the embedding: pass both explicitly.
        return dict(pixel_values=enc.pixel_values[0], input_ids=enc.input_ids[0],
                    attention_mask=enc.attention_mask[0], decoder_input_ids=dec, labels=lab)


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
