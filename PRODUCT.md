# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Python stdlib `http.server` backend (no new dependencies; the project venv already has torch/transformers/peft) serving one static HTML page. Chosen because the demo must run locally on a 4 GB RTX 2050 with no install step.

## Users

The project author and their evaluators (AI512 course staff, demo audience). They are in a live or recorded demo setting, looking at a single agricultural satellite image at a time, and need to see what the fine-tuned model answers versus what the ground truth says. They are not training anything during the demo.

## Product Purpose

A local demo surface for the LoRA-BLIP agricultural VQA model. It shows one random image from the held-out validation split, lets the viewer ask a free-form question or pick one of the six grounded question types, and displays the model's answer next to the measurement-derived ground truth. Success means a viewer can see, in one screen and without explanation, that the model answers correctly and that it hedges when the underlying measurement is ambiguous.

## Positioning

The demo's claim is not "a VQA model works". It is that every training target is derived from a co-registered physical measurement (ESRI LULC fractions, NDVI), so each answer can be shown next to the number and threshold that produced it, including the hedge margin. A generic VQA demo cannot show that provenance.

## Operating Context

Runs locally from the project venv. Images come from `data/agri/` (5,252 val-split JPEGs, 264x264 Sentinel-2). The VQA adapter is `results_kaggle/adapters/runs/vqa_keep_f0` (LoRA r16, on `Salesforce/blip-vqa-base`, 4000 steps). Questions and ground truth come from `data/agri/manifest_val.jsonl`.

## Capabilities and Constraints

- Six grounded question types: `crop_major`, `grass`, `water`, `green`, `bare`, `drydown`. Thresholds and hedge margins are defined in `src/prep_ssl4eo.py:QA`.
- Ground truth per item: `answer` (may be hedged), `hard_answer` (yes/no), `ambiguous` (inside hedge margin), `measure` (the physical value), `qtype`.
- `crop_major`, `grass`, `water` are grounded in ESRI LULC fractions. `green`, `bare`, `drydown` are grounded in NDVI.
- Captioning: the LoRA captioner `cap_f0` (r16, text+vision, 3000 steps) is served from `results_kaggle/adapters/runs/cap_f0`, recovered from the Kaggle kernel output. BLEU-4 0.164, ROUGE-L 0.343, CIDEr 0.053 on fold 0 (n=600).
- Inference is CPU-or-GPU on a 4 GB RTX 2050; BLIP-base fits.
- The val manifest also carries 15,756 `llava_qa` free-form rows and 5,252 `cap` rows with the Llama3 teacher caption. These are ground-truth display material, not model outputs.

## Evidence on Hand

- `data/agri/manifest_val.jsonl` — 30,863 VQA rows over 5,252 images, 9.9% ambiguous.
- `data/agri/img/` — all 5,252 images present on disk.
- `results_kaggle/merged/results/` — measured metrics for every arm (accuracy, AUROC, hedge F1, selective accuracy).
- `report/main.pdf`, `slides/main.pdf` — the written claims the demo should be consistent with.
- Caption adapter weights: `results_kaggle/adapters/runs/cap_f0/adapter_model.safetensors` (6.8 MB), recovered from `kaggle kernels output saaranshgarg/agri-ssl4eo-cap`. The earlier claim that they were lost was wrong: Kaggle keeps kernel output files, only `/kaggle/working` at runtime is ephemeral.

## Product Principles

1. Show the measurement, not just the label. Every answer is accompanied by the number and threshold behind it.
2. Never overstate the model. If a component is zero-shot, say so on the surface.
3. One screen, no explanation needed. A viewer who has never seen the project should understand the result in seconds.
4. The hedge is the point. Ambiguity must be visible, not hidden behind a confident yes/no.

## Accessibility & Inclusion

Keyboard-operable controls, visible focus, and text contrast at WCAG AA. The demo is projected in a room, so type must hold at distance.
