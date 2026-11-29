"""LoRA fine-tuning of BLIP (captioning or VQA) on the agri subset.

Single GPU :  python src/train_lora.py --task vqa --manifest data/qa.jsonl --fold 0
Kaggle 2xT4:  accelerate launch --multi_gpu --num_processes 2 --mixed_precision fp16 \
                  src/train_lora.py --task cap --manifest data/cap.jsonl --fold 0
"""
import argparse, math, os, sys, time, json
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from transformers import (BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering,
                          get_cosine_schedule_with_warmup)
sys.path.insert(0, os.path.dirname(__file__))
from common import CAP_MODEL, VQA_MODEL, LORA_TARGETS, read_manifest, spatial_folds, ManifestDS

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["cap", "vqa"], required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--targets", default="text+vision", choices=list(LORA_TARGETS))
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--max_steps", type=int, default=0, help="cap steps (smoke tests)")
ap.add_argument("--hedge_mode", default="keep", choices=["keep", "collapse"],
                help="collapse = replace hedged targets by the hard label (ablation for the novelty)")
ap.add_argument("--amb_weight", type=int, default=1,
                help="repeat ambiguous (hedge-target) rows k times; ~10%% of rows are ambiguous so k=4 balances them")
ap.add_argument("--out", default="runs/lora")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--grad_ckpt", action="store_true")
ap.add_argument("--half_base", action="store_true", help="frozen base weights in fp16, LoRA in fp32")
ap.add_argument("--mp", default="fp16", choices=["no", "fp16"], help="mixed precision (T4: fp16, no bf16)")
ap.add_argument("--max_train", type=int, default=0, help="subsample training rows (0 = all)")
a = ap.parse_args()

acc = Accelerator(gradient_accumulation_steps=a.accum, mixed_precision=a.mp)
torch.manual_seed(a.seed)
df = read_manifest(a.manifest)
df = df[df.task == a.task]
df["fold"] = spatial_folds(df, a.k, a.seed)
tr = df[df.fold != a.fold]
if a.max_train and len(tr) > a.max_train:
    tr = tr.sample(a.max_train, random_state=a.seed)
if a.task == "vqa" and a.hedge_mode == "collapse":
    tr = tr.assign(answer=tr.hard_answer)
if a.task == "vqa" and a.amb_weight > 1:  # same oversampling for both arms -> fair ablation
    import pandas as pd
    tr = pd.concat([tr] + [tr[tr.ambiguous]] * (a.amb_weight - 1), ignore_index=True)

name = CAP_MODEL if a.task == "cap" else VQA_MODEL
proc = BlipProcessor.from_pretrained(name)
Model = BlipForConditionalGeneration if a.task == "cap" else BlipForQuestionAnswering
model = Model.from_pretrained(name, torch_dtype=torch.float16 if a.half_base else torch.float32)
if a.grad_ckpt:  # needed only on small GPUs (<8 GB); T4 16 GB runs bs 16-32 without it
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, target_modules=LORA_TARGETS[a.targets])
model = get_peft_model(model, cfg)
for p_ in model.parameters():
    if p_.requires_grad: p_.data = p_.data.float()  # LoRA params stay fp32 for stable AdamW
if acc.is_main_process: model.print_trainable_parameters()

dl = DataLoader(ManifestDS(tr, proc, a.task, train=True), batch_size=a.bs, shuffle=True,
                num_workers=a.workers, drop_last=True, pin_memory=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
steps = a.max_steps or math.ceil(len(dl) * a.epochs / a.accum / acc.num_processes)
sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
model, opt, dl, sch = acc.prepare(model, opt, dl, sch)

os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "train_log.jsonl"), "a") if acc.is_main_process else None
step, t0, model_ = 0, time.time(), model
model.train()
while step < steps:
    for b in dl:
        with acc.accumulate(model):
            loss = model(**b).loss
            acc.backward(loss)
            if acc.sync_gradients: acc.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        if acc.sync_gradients:
            step += 1
            if acc.is_main_process and step % 20 == 0:
                rec = dict(step=step, loss=round(loss.item(), 4), lr=sch.get_last_lr()[0],
                           sec=round(time.time() - t0, 1))
                print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if step >= steps: break

acc.wait_for_everyone()
if acc.is_main_process:
    acc.unwrap_model(model).save_pretrained(a.out)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    print("saved", a.out)
