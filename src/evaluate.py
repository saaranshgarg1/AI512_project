"""Evaluate zero-shot or LoRA BLIP on the held-out spatial fold.

python src/evaluate.py --task cap --manifest data/manifest.jsonl --fold 0            # zero-shot
python src/evaluate.py --task vqa --manifest ... --adapter runs/vqa_f0               # fine-tuned
  --perturb noise|blur|jpeg   robustness (images)      --paraphrase  robustness (questions)
"""
import argparse, os, sys, json, random
import numpy as np, torch
from PIL import Image, ImageFilter
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
sys.path.insert(0, os.path.dirname(__file__))
from common import CAP_MODEL, VQA_MODEL, read_manifest, spatial_folds, norm_answer, img_path

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["cap", "vqa"], required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--adapter", default=None)
ap.add_argument("--n", type=int, default=0, help="subsample test rows (0 = all)")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--perturb", default=None, choices=[None, "noise", "blur", "jpeg"])
ap.add_argument("--paraphrase", action="store_true")
ap.add_argument("--prompt", default="", help="caption text prefix, e.g. 'a satellite image of'")
ap.add_argument("--score", action="store_true", help="VQA: also record first-token P(yes/no/uncertain)")
ap.add_argument("--out", default="results")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
df = read_manifest(a.manifest); df = df[df.task == a.task]
df["fold"] = spatial_folds(df, a.k, a.seed)
te = df[df.fold == a.fold]
if a.n: te = te.sample(min(a.n, len(te)), random_state=0)

name = CAP_MODEL if a.task == "cap" else VQA_MODEL
proc = BlipProcessor.from_pretrained(name)
model = (BlipForConditionalGeneration if a.task == "cap" else BlipForQuestionAnswering).from_pretrained(name)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model = model.to(dev).eval()
if dev == "cuda": model.half()


def load(p):
    im = Image.open(p).convert("RGB")
    if a.perturb == "noise":
        x = np.asarray(im).astype(np.float32) + np.random.normal(0, 20, (*im.size[::-1], 3))
        im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    elif a.perturb == "blur":
        im = im.filter(ImageFilter.GaussianBlur(2))
    elif a.perturb == "jpeg":
        import io; buf = io.BytesIO(); im.save(buf, "JPEG", quality=10); im = Image.open(buf).convert("RGB")
    return im


YES_ID, NO_ID, UNC_ID, DEC_BOS = 2748, 2053, 9662, 30522


@torch.no_grad()
def first_token_probs(enc):
    """P(first answer token) over {yes, no, uncertain}, mirroring BlipForQuestionAnswering.generate."""
    img = model.vision_model(pixel_values=enc["pixel_values"])[0]
    ones = lambda t: torch.ones(t.shape[:-1], dtype=torch.long, device=t.device)
    q = model.text_encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                           encoder_hidden_states=img, encoder_attention_mask=ones(img), return_dict=False)[0]
    bos = torch.full((q.shape[0], 1), DEC_BOS, device=q.device)
    lg = model.text_decoder(input_ids=bos, encoder_hidden_states=q, encoder_attention_mask=ones(q),
                            return_dict=True).logits[:, -1].float().softmax(-1)
    return lg[:, [YES_ID, NO_ID, UNC_ID]].cpu().numpy()


preds, probs = [], []
rows = te.to_dict("records")
for i in range(0, len(rows), a.bs):
    chunk = rows[i:i + a.bs]
    ims = [load(img_path(r)) for r in chunk]
    with torch.no_grad():
        if a.task == "cap":
            kw = dict(text=[a.prompt] * len(ims)) if a.prompt else {}
            enc = proc(images=ims, return_tensors="pt", padding=True, **kw).to(dev)
            if dev == "cuda": enc["pixel_values"] = enc.pixel_values.half()
            out = model.generate(**enc, max_new_tokens=70, num_beams=3, repetition_penalty=1.3)
        else:
            qs = [r.get("question_para") if a.paraphrase and r.get("question_para") else r["question"] for r in chunk]
            # pad to 32 exactly as in training (common.ManifestDS): HF generate() lets the decoder attend to every
            # question position, so batch-dependent padding changes the input and garbles multi-token answers
            enc = proc(images=ims, text=qs, return_tensors="pt", padding="max_length", truncation=True, max_length=32).to(dev)
            if dev == "cuda": enc["pixel_values"] = enc.pixel_values.half()
            out = model.generate(**enc, max_new_tokens=8)
            if a.score: probs.append(first_token_probs(enc))
    preds += proc.batch_decode(out, skip_special_tokens=True)
    if i % (a.bs * 10) == 0: print(f"{i}/{len(rows)}", flush=True)

te = te.assign(pred=preds)
res = dict(task=a.task, fold=a.fold, n=len(te), adapter=a.adapter, perturb=a.perturb, paraphrase=a.paraphrase)

if a.task == "cap":
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    from pycocoevalcap.cider.cider import Cider
    refs = [[r.lower().split()] for r in te.answer]; hyps = [p.lower().split() for p in te.pred]
    res["BLEU4"] = corpus_bleu(refs, hyps, smoothing_function=SmoothingFunction().method1)
    rs = rouge_scorer.RougeScorer(["rougeL"])
    res["ROUGE_L"] = float(np.mean([rs.score(r, p)["rougeL"].fmeasure for r, p in zip(te.answer, te.pred)]))
    gts = {i: [r.lower()] for i, r in enumerate(te.answer)}; hs = {i: [p.lower()] for i, p in enumerate(te.pred)}
    res["CIDEr"] = Cider().compute_score(gts, hs)[0]
    res["mean_len"] = float(np.mean([len(h) for h in hyps]))
    # physical-consistency audit of greenness claims (same rule for teacher refs and model outputs)
    import re as _re
    G = _re.compile(r"\b(green|lush|verdant|dense vegetation|healthy)\b", _re.I)
    D = _re.compile(r"\b(brown|dry|arid|barren|bare|harvested|fallow)\b", _re.I)
    for who, txt in (("teacher", te.answer), ("model", te.pred)):
        g = txt.str.contains(G); d = txt.str.contains(D); n = te.ndvi_med
        res[f"{who}_green_claims"] = float(g.mean())
        res[f"{who}_green_contradicted"] = float((n[g] < 0.35).mean()) if g.any() else None
        res[f"{who}_dry_claims"] = float(d.mean())
        res[f"{who}_dry_contradicted"] = float((n[d] > 0.6).mean()) if d.any() else None
else:
    te = te.assign(pn=te.pred.map(norm_answer))
    if a.score:
        P_ = np.concatenate(probs)
        te = te.assign(p_yes=P_[:, 0], p_no=P_[:, 1], p_unc=P_[:, 2])
    pol = lambda s: "yes" if s.endswith("yes") else "no" if s.endswith("no") else None
    clear, amb = te[~te.ambiguous], te[te.ambiguous]
    res["acc_clear"] = float((clear.pn.map(pol) == clear.hard_answer).mean())          # right polarity
    res["acc_all_hard"] = float((te.pn.map(pol) == te.hard_answer).mean())
    res["hedge_rate_amb"] = float(amb.pn.str.startswith("hedge").mean()) if len(amb) else None
    res["hedge_rate_clear"] = float(clear.pn.str.startswith("hedge").mean())          # over-hedging
    # overclaim: confident (un-hedged) AND wrong polarity
    conf = te[~te.pn.str.startswith("hedge")]
    res["overclaim_rate"] = float((conf.pn.map(pol) != conf.hard_answer).mean()) if len(conf) else None
    res["per_qtype_acc"] = te.assign(ok=te.pn.map(pol) == te.hard_answer).groupby("qtype").ok.mean().round(3).to_dict()
    res["acc_amb"] = float((amb.pn.map(pol) == amb.hard_answer).mean()) if len(amb) else None
    # hedge as an ambiguity detector: precision/recall/F1 of "model hedged" vs "measurement within margin"
    h = te.pn.str.startswith("hedge")
    tp = float((h & te.ambiguous).sum())
    res["hedge_precision"] = tp / max(h.sum(), 1)
    res["hedge_recall"] = tp / max(te.ambiguous.sum(), 1)
    res["hedge_f1"] = 2 * tp / max(h.sum() + te.ambiguous.sum(), 1)
    # selective accuracy: accuracy on the answers the model chose NOT to hedge, and coverage
    res["coverage"] = float((~h).mean())
    res["selective_acc"] = float((conf.pn.map(pol) == conf.hard_answer).mean()) if len(conf) else None
    # how far from the threshold are confident errors? (margin-normalised distance, |v-thr|/margin)
    if "measure" in te:
        import re as _re
        from prep_ssl4eo import QA
        thr = {q[0]: (q[3], q[4]) for q in QA}
        dist = te.apply(lambda r: abs(r.measure - thr[r.qtype][0]) / thr[r.qtype][1], axis=1)
        wrong_conf = (~h) & (te.pn.map(pol) != te.hard_answer)
        res["confident_error_rate_by_margin"] = {
            k: float(wrong_conf[m].mean()) for k, m in
            {"<1": dist < 1, "1-2": (dist >= 1) & (dist < 2), "2-4": (dist >= 2) & (dist < 4), ">=4": dist >= 4}.items()
            if m.any()}

if a.task == "vqa" and a.score:
    def auroc(y, s):  # threshold-free: does score rank ambiguous above clear?
        r = pd.Series(s).rank().values; y = np.asarray(y, bool)
        return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))
    import pandas as pd
    rel = te.p_yes / (te.p_yes + te.p_no + 1e-9)
    s_posthoc = 1 - (2 * rel - 1).abs()                  # near 0.5 -> ambiguous (baseline)
    res["auroc_amb_posthoc_margin"] = auroc(te.ambiguous, s_posthoc)
    res["auroc_amb_p_uncertain"] = auroc(te.ambiguous, te.p_unc)   # learned hedge token
    # post-hoc hedging at the SAME hedge rate as the training prior (label-free quantile)
    rate = float(df[df.fold != a.fold].ambiguous.mean())
    hp = s_posthoc >= np.quantile(s_posthoc, 1 - rate)
    tp = float((hp & te.ambiguous).sum())
    res["posthoc_rate"] = rate
    res["posthoc_hedge_f1"] = 2 * tp / max(hp.sum() + te.ambiguous.sum(), 1)
    pol_ph = np.where(rel >= 0.5, "yes", "no")
    res["posthoc_selective_acc"] = float((pol_ph[~hp.values] == te.hard_answer.values[~hp.values]).mean())
    # equal-coverage comparison: drop the same number of answers the model itself hedged
    k = int(te.pn.str.startswith("hedge").sum())
    if k:
        keep = s_posthoc.rank(method="first") <= len(te) - k
        res["posthoc_selective_acc_at_model_coverage"] = float((pol_ph[keep.values] == te.hard_answer.values[keep.values]).mean())

print(json.dumps(res, indent=1))
os.makedirs(a.out, exist_ok=True)
tag = f"{a.task}_f{a.fold}_{'lora' if a.adapter else 'zs'}{'_'+a.perturb if a.perturb else ''}{'_para' if a.paraphrase else ''}"
json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1)
te.to_json(f"{a.out}/{tag}_preds.jsonl", orient="records", lines=True)
