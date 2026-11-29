# AI512 Project 3: LoRA-BLIP captioning & VQA for farmland/grassland, with measurement-grounded hedging

**Dataset (changed from the brief's Agriculture-Vision):** `ibm-esa-geospatial/Llama3-SSL4EO-S12-v1.1-captions`
(Llama3-LLaVA-Next-8B captions + 3 Q&A per location×season), aligned with `embed2scale/SSL4EO-S12-v1.1` imagery
(Sentinel-2, 10 m, 264×264 px, 4 seasons). Only agriculture/grassland scenes are used.

**Novelty: measurement-grounded hedge supervision.** Each yes/no question is answered from a co-registered
measurement `v` (ESRI LULC fractions, NDVI). If `|v − τ| < m` (inside the hedge margin), the training target is
`"uncertain, probably yes/no"` instead of the hard label. The comparison arm trains on the same data with hard labels only.
The baseline for hedging is post-hoc thresholding of the hard-label model's own P(yes).

## Pipeline (what runs where)
| step | where | code |
|---|---|---|
| stream 60/477 train shards from HF (S2RGB, LULC, NDVI) → filter → JPEG + grounded QA → delete raw | **Kaggle CPU job** (no GPU), `saaranshgarg/agri-ssl4eo-prep` | `src/stream_prep.py`, `src/prep_ssl4eo.py` |
| caption-fixed manifest (see bug note) | private Kaggle dataset `saaranshgarg/agri-ssl4eo-manifest` | `kaggle/ds_manifest/` |
| all training + evaluation | **Kaggle T4×2**, two independent single-GPU lanes, priority queue, hard deadline | `src/gpu_runner.py`, `src/train_lora.py`, `src/evaluate.py` |
| tables / figures / report / slides | local CPU | `src/make_tables.py`, `report/`, `slides/` |
| (optional) bulk preprocessing | Indus HPC: `hpc/*.slurm`. Compute nodes have **no internet**, so download on the login node | `hpc/` |

Build and push the Kaggle jobs: `python kaggle/build.py && kaggle kernels push -p kaggle/k_prep` (then `k_gpu`, `k_cap`).
`build.py` embeds `src/*.py` into a self-contained script kernel. `kaggle/k_*/run.py` is generated — edit `src/` and rebuild, never the kernel.

## Repo layout
```
src/            the only source of truth; kaggle/build.py embeds these files into the kernels
  common.py       manifest IO, spatial folds, ManifestDS (dataset + collator), LoRA target regexes
  train_lora.py   THE training loop: LoRA on BLIP, cap or vqa
  evaluate.py     zero-shot / adapter eval, robustness, hedging metrics
  gpu_runner.py   experiment queue that launches train_lora.py + evaluate.py on Kaggle T4x2
  prep_ssl4eo.py  shard -> agri JPEGs + grounded QA (the hedge labels)
  stream_prep.py  HF streaming wrapper around prep_ssl4eo.py
  make_tables.py  results_kaggle/merged -> LaTeX + figures in report/gen
kaggle/         build.py + generated kernels (k_prep, k_gpu, k_cap, k_eval) + manifest dataset
hpc/            optional bulk preprocessing (SLURM)
results_kaggle/merged/   the results the report is built from (only kept results dir)
report/, slides/         LaTeX
```
Local `runs/` and `results/` are gitignored scratch output.

## Data
* Filter: Crops+Rangeland ≥ 30 % of pixels (or ≥ 10 % with an Overture farm/meadow/orchard tag; 1.6 % of scenes),
  clouds ≤ 10 %, snow ≤ 20 %, built ≤ 35 %.
* Result: **71,746 scenes, 20,394 locations, 418,420 grounded VQA items (9.5 % ambiguous), 71,746 captions.**
* Question types: `crop_major`, `grass`, `water`, `green`, `bare`, `drydown` (thresholds/margins in `src/prep_ssl4eo.py:QA`).
* Splits: dynamic **spatial-block 5-fold CV** (1°×1° cells shuffled by seed; all seasons of a location share a fold).

## LoRA config (justified by ablation in `ablate` phase)
BLIP-base (`blip-vqa-base`, `blip-image-captioning-base`); r=16, α=32, dropout 0.05 on text query/value (self + cross attention)
and vision `qkv`, 0.8 % of params trainable. Frozen base in fp16, adapters in fp32, fp16 autocast (T4 has no bf16), AdamW, LR 2e-4,
cosine schedule, 4k steps × batch 16. Ambiguous items are oversampled ×4 in **both** arms. The first decoder token is set to `[DEC]`,
matching `generate()` as in original BLIP.

## Results (all from Kaggle; `results_kaggle/merged`, tables in `report/gen`)
| | zero-shot | LoRA hard targets | LoRA hedge targets (ours) |
|---|---|---|---|
| VQA accuracy, 5-fold spatial CV | 64.9 (fold 0; = per-type majority 65.0) | 92.2 ± 0.2 | **92.6 ± 0.2** |
| AUROC, ambiguous vs clear | 0.53 | 0.854 (yes/no margin) | **0.895 ± 0.002** (P(uncertain)) |
| confident errors (% of items) | 35 | 7.8 | **2.5** |
| hedge F1 at matched coverage | n/a | 0.401 (post-hoc) | **0.461** |
| selective acc at matched coverage (80.5 %) | n/a | 97.6 (post-hoc) | 97.5 verbal hedge / **97.9** own margin |
| paraphrased questions (fold 0) | 62.0 | **87.8** | 84.8 (hedge rate on ambiguous 72 → 49 %) |

* **Novelty verdict.** It works for what it is trained on: it flags measurement-ambiguous items better on every fold, with no
  accuracy cost. It is *not* a better error-avoidance rule than thresholding the same model's margin, and it is brittle to paraphrase.
* **Ablations (fold 0):**
  * text-only LoRA 89.8 (the vision encoder matters);
  * r4 91.8, r16 92.4, r64 93.1;
  * LR 5e-5 91.4;
  * without ×4 oversampling the model hedges on only 26 % of ambiguous items;
  * the (NDVI,R,G) false-colour input is best: 93.5, AUROC 0.918.
* **Captions:** BLEU-4 0.002 → 0.164, ROUGE-L 0.170 → 0.343. The LoRA captioner amplifies the teacher's NDVI-contradicting
  "green" claims (57 % vs 40 %).
* Report: `report/main.pdf` (5 pages). Slides: `slides/main.pdf` (13 slides).

## Bugs found and fixed (worth knowing)
* **Caption join:** `train.parquet` has exactly one duplicated (sample_id, time_id) key. That makes the MultiIndex non-unique, so
  `.loc` returns DataFrames and every caption became a pandas repr. Fixed with `drop_duplicates` plus an assert; captions were re-joined
  into the manifest without re-running prep. VQA targets were never affected (they come from LULC/NDVI).
* **BLIP-VQA labels:** HF uses `labels` as decoder inputs, so -100 padding crashed. We pass `decoder_input_ids` explicitly.
* **VQA eval padding:** HF `BlipForQuestionAnswering.generate()` builds an all-ones question mask, so the decoder attends
  to every padded question position. Training pads questions to 32 tokens; the first evaluation padded only to the batch's
  longest question. Single-token answers mostly survived, but after `uncertain` the decoder produced garbage
  ("uncertain flashing no yes"). `evaluate.py` now pads to 32, and every VQA eval was re-run from the trained adapters
  (`reeval` phase, Kaggle job `agri-ssl4eo-eval`). No retraining was needed.
* **Kaggle image:** ships torchao 0.10, which peft ≥ 0.18 rejects. The job uninstalls torchao.
* `hf download` with several `--include` patterns silently dropped the first one, so we download one modality per call.

## Local quick start
```bash
uv venv .venv --python 3.12 && . .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install "transformers==4.57.6" "peft==0.21.2" accelerate "zarr<3" "xarray<2024.11" numcodecs pandas pyarrow rouge_score nltk pycocoevalcap pillow matplotlib kaggle
python src/stream_prep.py --split val --shards 1-5 --out data/agri --raw /tmp/raw     # val split, CPU only
SMOKE=1 CUDA_VISIBLE_DEVICES= IMG_ROOT=data/agri python src/gpu_runner.py --manifest data/agri/manifest_val.jsonl --out /tmp/smoke
python src/make_tables.py --res results_kaggle/merged --out report/gen && (cd report && tectonic main.tex)
```
